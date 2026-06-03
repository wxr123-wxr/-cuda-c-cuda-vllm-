# Qwen2.5-0.5B 第五阶段 B 设计说明：Device-Backed Decode Metadata

> 日期：2026-04-24  
> 范围：`mytrue_vllm/`  
> 主题：让 decode 执行路径真正依赖已下发的 device metadata，而不再直接读取 `BatchExecutionContext` 的 host-side decode buffer

## 1. 背景

到 Phase 5A 为止，项目已经完成了以下关键演进：

- `BatchExecutionContext`：把 iteration 级 decode/prefill 执行输入整理为稳定快照
- `ExecutionMetadataArena`：把 decode/prefill metadata 以 SoA 形式批量下发到 device
- `GPUWorker`：建立 `metadata_stream / compute_stream / metadata_ready_event` 的 worker 边界
- `LLMEngine`：batch 主链路已经迁移到 `BuildBatchExecutionContext -> GPUWorker::ExecuteIteration`
- iteration trace：已经暴露 `metadata_bytes / metadata_copy_count / device_buffer_resized / decode_request_count / prefill_chunk_count`

但是当前仍然存在一个结构性断点：

- metadata 虽然已经完成 H2D batching，并且可以被稳定观测
- decode 真正执行时仍然直接读取 `execution_context.decode_host.block_tables`
- `GPUWorker` 当前只是“metadata staging + readiness fence”，而不是“device metadata 的真实消费者”

也就是说，Phase 5A 解决的是“metadata 可以被批量下发”，但还没有解决“已下发的 metadata 真正进入 decode 执行数据链路”。

## 2. 本阶段目标

Phase 5B 的目标是：

1. 让 decode 执行路径不再直接依赖 `BatchExecutionContext` 的 host-side decode metadata
2. 让 `GPUWorker` 在 staging 完成后，从已下发的 device metadata 中恢复本轮 decode 所需 metadata
3. 在不重写 `paged_attention.cu` 和不全面改造 `ModelRunner` 为 stream-aware 的前提下，闭合“device-backed metadata -> decode execute”这一条链路
4. 保持 Phase 4B 和 Phase 5A 已有的 correctness、trace 和 mixed workload 回归不退化

本阶段的定位是“补上 execution source-of-truth 的关键一环”，不是一次完整的 runtime 重构。

## 3. 本阶段明确不做的内容

Phase 5B 不包含以下范围：

- 不把 [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu) 改造成真正消费 device pointer 的 CUDA kernel
- 不把 `ModelRunner` 全面改成显式 stream-aware API
- 不把 prefill 路径做同等级的 device-backed metadata 改造
- 不引入 token packing、fused multi-request kernel、多 worker 或多 GPU
- 不修改 batch scheduler 语义
- 不扩展新的 batch trace 字段

因此，Phase 5B 的成功标准不是“paged decode kernel 已经直接吃 device metadata”，而是：

`GPUWorker` 不再从 `execution_context.decode_host` 直接取执行 metadata，而是从“已经 staged 到 device 的 metadata”恢复 decode 执行所需信息。

## 4. 方案比较与选型

### 4.1 方案 1：保守版，device-backed materialization

保留当前 `ModelRunner / QwenModel / DecoderLayer / LaunchPagedAttentionDecode` 的大部分接口，在 `GPUWorker` 内新增一个很窄的 metadata materialization 步骤：

- 先把 decode metadata staging 到 device
- 再从 device SoA 中恢复本轮 decode 需要的 host-owned metadata
- 用这个恢复后的 metadata 调用现有 `ModelRunner::RunDecodeStep(...)`

优点：

- 改动面最小
- 不强行提前重写 `paged_attention.cu`
- 能真实切断 decode 对 `context.decode_host` 的直接依赖
- 最适合当前 correctness-first 的项目阶段

缺点：

- 还不是最终形态
- `compute_stream` 仍然只是半成品边界
- device metadata 还没有被 kernel 直接消费

### 4.2 方案 2：中间版，stream-aware `ModelRunner`

在方案 1 的基础上，继续把 `ModelRunner` 及其下游接口改造成显式 stream-aware，让 `GPUWorker` 的双流模型更真实。

优点：

- 更接近最终 runtime 结构
- 以后继续做异步执行时阻力更小

缺点：

- 会把 Phase 5B 扩展成一次较大的 runtime 改造
- 调试面明显增加
- 风险与收益不成比例

### 4.3 方案 3：激进版，直接 device-native decode path

直接改造 `paged_attention.cu`、launchers、model path，让 decode 真正消费 device metadata pointer。

优点：

- 长期形态最接近最终目标

缺点：

- 已经超出本阶段“保守推进”的范围
- 会把 kernel correctness、runtime ownership 和 execution ordering 一起卷入
- 对当前项目阶段来说风险过高

### 4.4 选型结论

本阶段采用方案 1。

原因：

- 方案 1 能精确解决当前最关键的结构性断点
- 方案 2 和方案 3 都会把后续阶段应承担的复杂度提前引入
- 方案 1 与当前 `correctness-first + 分阶段推进` 的策略完全一致

## 5. 约束与现实边界

当前代码里有两个现实约束必须正视：

1. [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu) 仍然要求：
   - `TensorView.device == CPU`
   - `DecodeAttentionMetadata.block_table` 指向 host memory
2. `ModelRunner` 当前没有 stream-aware API，`GPUWorker` 的 `compute_stream` 仍然只承担 readiness fence 角色

因此，本阶段不能把“device metadata 真正被下游 kernel 直接消费”作为目标，而应把目标定义为：

- device metadata 成为 decode 执行的 source of truth
- `GPUWorker` 必须先从 device metadata 恢复 metadata，再进入现有 decode 执行路径

这是一个有意的中间态，不是设计缺陷。

## 6. 总体架构

Phase 5B 之后，decode 路径的推荐数据流如下：

1. `LLMEngine` 生成 `BatchExecutionContext`
2. `GPUWorker` 调用 `ExecutionMetadataArena::Stage(context, metadata_stream_)`
3. `GPUWorker` 等待 metadata staging 完成
4. `GPUWorker` 从 `ExecutionMetadataArena::decode_view()` 指向的 device SoA 中恢复 decode metadata
5. `GPUWorker` 用恢复后的 metadata 调用 `ModelRunner::RunDecodeStep(...)`
6. `ModelRunner / QwenModel / DecoderLayer / LaunchPagedAttentionDecode` 继续走现有稳定路径

这意味着：

- `BatchExecutionContext` 仍然负责构建 host snapshot 和 trace 真值
- `ExecutionMetadataArena` 仍然负责批量 H2D
- `GPUWorker` 从“metadata 下发者”升级为“staged metadata 的真实执行入口”

## 7. 核心设计

### 7.1 新增窄 helper：`StagedDecodeMetadata`

建议新增一个聚焦 decode metadata 恢复的小型 helper，职责非常单一：

- 输入：`DecodeDeviceMetadataView` 与 decode entry 数量
- 处理：
  - 读取 device 上的 `block_table_indptr`
  - 读取 device 上的扁平 `block_tables`
  - 读取 device 上的 `query_positions / kv_seq_lens / sequence_ids / request_slots`
  - 组装为每个 decode entry 对应的 host-owned metadata
- 输出：
  - 可直接供 `GPUWorker` decode 循环使用的 host-side恢复结果

推荐数据结构：

```cpp
struct StagedDecodeExecutionMetadataEntry {
  std::vector<std::int32_t> block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t sequence_id = -1;
  std::int32_t request_slot = -1;
};

struct StagedDecodeExecutionMetadataBatch {
  std::vector<StagedDecodeExecutionMetadataEntry> entries;
};
```

推荐接口：

```cpp
StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count);
```

之所以单独拆文件，而不是把逻辑直接塞进 `gpu_worker.cpp`，原因是：

- 逻辑独立、可单测
- 有明确输入输出边界
- 可以防止 `gpu_worker.cpp` 继续膨胀

### 7.2 `GPUWorker` 的变化

`GPUWorker::ExecuteIteration(...)` 中 decode 路径要发生一个关键变化：

当前逻辑：

- `Stage()`
- readiness fence
- decode 循环里直接从 `context.decode_host.block_tables` 构造 `DecodeAttentionMetadata`

Phase 5B 后：

- `Stage()`
- readiness fence
- 调用 `MaterializeStagedDecodeMetadata(...)`
- decode 循环中从 materialized batch 读取 `block_table / query_position / kv_seq_len`
- 禁止再直接从 `context.decode_host.block_tables` 取执行 metadata

允许继续使用 `context.decode_entries[decode_idx]` 的字段：

- `request_id`
- `reservation_added_block`
- 其他纯 trace / 对齐用途的 host-side字段

不允许继续作为 decode 执行 metadata source of truth 的字段：

- `context.decode_host.block_tables`
- `context.decode_host.block_table_indptr`
- `context.decode_host.query_positions`
- `context.decode_host.kv_seq_lens`

### 7.3 `ExecutionMetadataArena` 的变化

`ExecutionMetadataArena` 本阶段不做职责扩张，继续负责：

- device buffer 的长期复用
- `Reserve / CopyFromHostAsync`
- `DecodeDeviceMetadataView` 与 `PrefillDeviceMetadataView` 的发布
- `MetadataTransferStats`

本阶段不建议把 materialization 逻辑塞进 arena，原因是：

- arena 的职责是 staging，不是执行前恢复
- 把恢复逻辑塞进去会模糊“传输层”和“执行层”的边界

### 7.4 `ModelRunner / QwenModel / DecoderLayer`

本阶段这些模块只做最小必要适配，目标是：

- 尽量不修改 `ModelRunner::RunDecodeStep(...)` 对外语义
- 不修改 `QwenModel::ForwardDecodeArgmax(...)` 的 correctness 行为
- 不修改 `DecoderLayer::ForwardDecodePaged(...)` 的核心计算行为

换句话说，本阶段重点不在这些模块里，而在 `GPUWorker` decode metadata 的入口切换。

## 8. 文件级改动边界

### 8.1 Create

- `mytrue_vllm/include/runtime/staged_decode_metadata.h`
  - 定义 materialized decode metadata 数据结构与恢复接口
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
  - 实现从 `DecodeDeviceMetadataView` 恢复 host-owned decode metadata
- `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`
  - 验证 materialization 的准确性、边界处理与 source-of-truth 切换

### 8.2 Modify

- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 只增加最小必要的 helper 声明或 scratch 成员
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 去掉 decode 循环对 `context.decode_host.*` 的直接依赖
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 增加“decode metadata 来自 staged device metadata”的契约验证
- `mytrue_vllm/CMakeLists.txt`
  - 注册新 helper 与新测试 target
- `mytrue_vllm/README.md`
  - 简短补充 Phase 5B 的边界变化

### 8.3 不建议改动

- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/include/kernels/launchers.h`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/runtime/model_runner.cpp`

除非实现过程中发现必须做最小签名修补，否则这些文件不应成为本阶段主战场。

## 9. 测试策略

### 9.1 新增核心回归测试

`test_staged_decode_metadata.cpp` 应验证：

1. 正常 mixed / decode-only context 下，materialized 结果与原始 serialized metadata 一致
2. `block_table_indptr` 能正确切分每个 decode entry 的 block table span
3. 空 decode batch 时，materializer 返回空结果而不是崩溃
4. device view 中的计数与 indptr 不一致时，明确抛错

### 9.2 关键 source-of-truth 切换测试

这是本阶段最重要的一条测试契约：

- 构造有效 `BatchExecutionContext`
- 调用 `ExecutionMetadataArena::Stage(...)`
- 在 stage 完成后故意破坏原始 host-side `context.decode_host.block_tables`
- 然后验证 materializer 仍能从 staged device metadata 恢复出正确 block table

这条测试用于证明：

- decode metadata 的 source of truth 已经从 `context.decode_host` 切走
- `GPUWorker` 不再依赖 host snapshot 的执行期可变状态

### 9.3 扩展现有 `test_gpu_worker.cpp`

现有 worker 测试继续保留：

- prefill-only
- decode-only
- mixed

新增一类断言：

- `GPUWorker` 执行 decode 前后的 metadata 路径仍然给出正确输出
- 预测 metadata 与 actual metadata 的校验继续成立

### 9.4 回归矩阵

本阶段完成后，以下验证必须继续通过：

- `test_batch_execution_context`
- `test_execution_metadata_arena`
- `test_gpu_worker`
- `test_predicted_decode_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_request_block_reuse_integration.py`
- `test_paged_block_boundary_integration.py`

## 10. 验收标准

Phase 5B 的验收标准如下：

1. `GPUWorker` decode 执行时不再直接从 `execution_context.decode_host` 取 `block_table / query_position / kv_seq_len`
2. decode 执行 metadata 来自 `ExecutionMetadataArena` 已经发布的 device metadata 视图
3. 现有 predicted-vs-actual decode metadata 校验继续成立
4. 现有 batch trace 字段继续准确
5. Phase 5A 的 worker / engine / integration 回归不退化

满足以上五条，即可视为 Phase 5B 完成。

## 11. 风险与缓解

### 风险 1：materialization 逻辑把 arena 与 worker 边界重新揉乱

缓解：

- 坚持把恢复逻辑放在独立 helper 中
- arena 只管 staging，worker 只管执行前消费

### 风险 2：错误地把本阶段做成 stream-aware 全面重构

缓解：

- 不主动扩展 `ModelRunner` 公共 API
- 不碰 `paged_attention.cu` 的 device-native 消费

### 风险 3：测试只验证字段存在，不验证 source-of-truth 已切换

缓解：

- 必须加入“stage 后破坏原 host metadata 仍可正确恢复”的测试

## 12. 后续阶段衔接

Phase 5B 完成后，后续更自然的演进顺序是：

1. 让 `ModelRunner` 显式 stream-aware
2. 让 `paged_attention` 真正消费 device metadata
3. 再考虑 prefill 路径的同等级 metadata device 化
4. 最后再做 token packing / fused descriptor / 更深的 runtime 合并

因此，Phase 5B 的价值不是“终态完成”，而是把最关键的 execution ownership 问题先做对。

## 13. 设计自检

### 13.1 Placeholder scan

- 本文档不包含 `TODO / TBD / implement later`
- 每个目标、非目标、边界和测试契约都已明确写出

### 13.2 Internal consistency

- 目标限定为 decode metadata source-of-truth 切换
- 非目标明确排除了 kernel 直接消费 device metadata 与全面 stream-aware 改造
- 文件边界、测试策略和验收标准与目标保持一致

### 13.3 Scope check

- 本阶段范围足够聚焦，可以被一个实现计划覆盖
- 不需要继续拆成多个子阶段

### 13.4 Ambiguity check

- “device-backed” 在本文中被明确定义为：
  - metadata 的执行期 source of truth 位于 staged device metadata
  - 但当前 decode kernel 仍可能通过 `GPUWorker` materialization 回到 host-owned metadata 再执行
- 该定义刻意避免把本阶段误解为“kernel 直接消费 device pointer”
