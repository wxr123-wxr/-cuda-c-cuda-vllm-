# Phase 5D 设计说明：Paged Chunked-Prefill Internal Stream-Aware

> 日期：2026-04-27  
> 范围：`mytrue_vllm/`  
> 主题：在保持 `LLMEngine` 外部语义不变的前提下，把 `paged chunked-prefill` 路径演进为内部真正具备 `stream-aware` 语义的执行链

## 1. 背景

截至 Phase 5C，项目已经完成了 decode-only 路径的 internal stream-aware 演进：

- `GPUWorker` 已拥有清晰的 `metadata_stream_ -> metadata_ready_event_ -> compute_stream_` decode 交接链
- staged decode metadata 已经成为 decode 执行期的 source of truth
- `ModelRunner -> QwenModel -> DecoderLayer -> GemmRunner` 已经打通 decode-only 的内部 stream-aware 重载
- decode 路径中的 staged metadata D2H materialization 与 CUDA-backed linear/GEMM 子链路都已显式归属 `compute_stream_`

但当前 prefill 仍明显落后于 decode：

- [gpu_worker.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/runtime/gpu_worker.cpp) 的 prefill 迭代仍调用普通 `RunPrefillChunk(...)`
- prefill metadata 虽然也已经由 [execution_metadata_arena.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/runtime/execution_metadata_arena.cpp) stage 到 device，但执行期还没有像 decode 那样形成明确的 staged-metadata source-of-truth
- `ModelRunner` / `QwenModel` 还没有 prefill-only internal stream-aware 重载

更关键的是，当前项目里的 “chunked prefill” 不是独立的 batched prefill kernel 路径，而是 [qwen_model.cpp](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/model/qwen_model.cpp) 中：

- `ForwardPrefillChunkArgmax(...)`
- 在 `[start, end)` 范围内逐 token 调 `ForwardDecodeArgmax(...)`

这意味着下一阶段最稳妥的演进方向，不是直接重写 full prefill，而是先把 **当前真实在调度器和 mixed workload 中使用的 `paged chunked-prefill` 主路径** 做成 internal stream-aware，并最大化复用 Phase 5C 已经打通的 decode stream-aware 叶子链路。

## 2. 本阶段目标

Phase 5D 的目标是：

1. 仅针对 `paged chunked-prefill` 路径，建立内部真正具备 `stream-aware` 语义的执行链
2. 保持 `LLMEngine` 外部接口与外部调用语义不变
3. 让 prefill iteration 执行期真正消费 staged prefill metadata，而不是只把 staging 当统计信息
4. 让 `paged chunked-prefill` 内部复用的 decode token-step 执行显式归属 `compute_stream_`
5. 保持 Phase 5C 的 decode-only internal stream-aware 行为不退化

## 3. 本阶段明确不做的内容

Phase 5D 不包含以下范围：

- 不覆盖 `ForwardPrefillArgmax(...)` 的 full prefill batched 主路径
- 不覆盖 `DecoderLayer::ForwardPrefill(...)`
- 不覆盖 `DecoderLayer::ForwardPrefillPaged(...)`
- 不把 `ContinuousKVCache` 的 prefill 路径一起做成 stream-aware
- 不修改 `LLMEngine` 的外部调用接口
- 不把 `embedding.cu`、`rmsnorm.cu`、`rope.cu` 改成 device-tensor 语义
- 不把 `PagedKVCache::WriteToken(...)` 改成 device-side write path
- 不把 prefill 做成 full device-native 执行链
- 不引入 CUDA Graph、token packing、fused multi-request kernel

因此，本阶段成功的定义是：

- `paged chunked-prefill` 的执行期 ownership 做对
- 不是把整个 prefill 全链条一次性重写

## 4. 方案比较

### 4.1 方案一：只做 `paged chunked-prefill internal stream-aware`

做法：

- 新增 staged prefill metadata materializer
- `GPUWorker` 的 prefill 路径改为先 materialize staged prefill metadata，再调用新的 stream-aware `RunPrefillChunk(...)`
- `RunPrefillChunk(...)` / `ForwardPrefillChunkArgmax(...)` 内部逐 token 复用 Phase 5C 已有的 stream-aware decode 路径

优点：

- 范围聚焦
- 最大化复用已验证的 decode stream-aware 叶子链路
- 能直接覆盖当前调度器和 mixed workload 真实使用的主路径
- 风险最低，最适合继续走 TDD

缺点：

- `ForwardPrefillArgmax(...)` 仍不在本阶段覆盖范围内
- full prefill 的内部 ownership 还要留到后续阶段

### 4.2 方案二：把所有 paged prefill 一起做成 internal stream-aware

做法：

- 除了 chunked prefill，还一起覆盖 `ForwardPrefillArgmax(...)`、`ForwardPrefillPaged(...)`
- 把 multi-row prefill 的 CUDA-backed linear/GEMM 路径也统一下传 `compute_stream_`

优点：

- 阶段语义更完整
- paged prefill 内部 ownership 一次性做齐

缺点：

- 范围会立刻扩张到 multi-row prefill
- 测试与回归面更大
- 容易把当前阶段从“补齐真实主路径”膨胀成“大规模重写 prefill”

### 4.3 方案三：直接抽象成统一 Prefill/Decode 执行上下文

做法：

- 引入统一 execution context，封装 stream、metadata materialization、scratch ownership
- 同时规划 prefill / decode 两条路径

优点：

- 长期结构更统一
- 未来接 CUDA Graph 或 fused runtime 更自然

缺点：

- 当前阶段过重
- 很容易把范围带离“先把 paged chunked-prefill 做对”

### 4.4 选型结论

本阶段采用方案一。

原因：

- 它正好命中当前项目里真实运行的 chunked prefill 主路径
- 与 Phase 5C 的 decode stream-aware 成果天然衔接
- 改动边界清晰，最适合继续稳步推进

## 5. 设计结论

### 5.1 本阶段对 “paged chunked-prefill internal stream-aware” 的准确定义

在 Phase 5D 中，这个概念被限定为：

- `metadata_stream_` 继续负责 prefill metadata staging
- `metadata_ready_event_` 继续作为 metadata-ready 边界
- `compute_stream_` 负责：
  - staged prefill metadata 的 D2H materialization
  - chunked prefill 内部逐 token 调用的 decode-side CUDA-backed linear/GEMM 子链路
- `GPUWorker` prefill 执行期消费 materialized staged prefill metadata，而不是直接把 `BatchExecutionContext.prefill_host.*` 当最终 source of truth
- `prompt_token_ids` 继续来自 `PrefillExecutionEntry`，因为当前 `ExecutionMetadataArena` 里并没有 device-backed prompt-token staging 视图

这意味着本阶段完成后：

- prefill iteration 的执行期 ownership 与 decode 会更加一致
- 但这仍不是 “full device-native prefill”

### 5.2 核心执行流

Phase 5D 之后，推荐的 `paged chunked-prefill` 执行流如下：

1. `GPUWorker` 调用 `ExecutionMetadataArena::Stage(context, metadata_stream_)`
2. `metadata_stream_` 记录 `metadata_ready_event_`
3. `compute_stream_` 等待 `metadata_ready_event_`
4. `GPUWorker` 调用新的 `MaterializeStagedPrefillMetadata(...)`，在 `compute_stream_` 上恢复：
   - `sequence_id`
   - `chunk_start`
   - `chunk_end`
   - `request_slot`
5. `GPUWorker` 验证 materialized staged prefill metadata 与 `PrefillExecutionEntry` 的身份字段一致
6. `GPUWorker` 调用新的 internal stream-aware `RunPrefillChunk(..., compute_stream_, sequence_id)`
7. `ModelRunner -> QwenModel` 逐层显式传递 `compute_stream_`
8. `QwenModel::ForwardPrefillChunkArgmax(...)` 继续采用当前逐 token 推进语义，但每一步改为调用 stream-aware `ForwardDecodeArgmax(..., compute_stream, ...)`
9. 由于 chunked prefill 复用了 Phase 5C decode 叶子链路，所以单 token 内部的 CUDA-backed linear/GEMM work 仍统一归属 `compute_stream_`

## 6. staged prefill metadata 的边界

### 6.1 为什么需要新的 `staged_prefill_metadata`

当前项目中：

- `ExecutionMetadataArena` 已经能 stage `prefill_view().sequence_ids / chunk_starts / chunk_ends / request_slots`
- 但 `GPUWorker` 执行 prefill 时仍直接信任 `PrefillExecutionEntry`

这导致 prefill metadata staging 目前更像“统计信息与未来准备”，而不是实际执行期 source of truth。

引入新的 `staged_prefill_metadata` helper 的目标是：

- 让 staged prefill metadata 真正进入执行期
- 与 Phase 5B/5C 的 decode staged metadata 设计保持对齐

### 6.2 本阶段 staged prefill metadata 覆盖哪些字段

本阶段只 materialize 并执行期消费：

- `sequence_id`
- `chunk_start`
- `chunk_end`
- `request_slot`

明确不覆盖：

- `prompt_token_ids`

原因：

- 当前 `prompt_token_ids` 仍以 host-owned `PrefillExecutionEntry` 的完整 prompt 存在
- `ExecutionMetadataArena` 并没有对应的 device-backed prompt token buffer 视图
- 当前阶段没必要为了“把所有 prefill 输入都放进 staged metadata”而把范围做大

### 6.3 source-of-truth 的精确定义

在 Phase 5D 中：

- `prompt_token_ids` 的 source of truth 仍然是 `PrefillExecutionEntry`
- `sequence_id / chunk_start / chunk_end / request_slot` 的执行期真值来自 staged prefill metadata materialization

这与 Phase 5C 的 decode 语义完全一致：

- 先让 staged metadata 接管真正属于执行元数据的那部分 ownership
- 不急着一口气把所有 host 数据都 device 化

## 7. 模型内部设计

### 7.1 `ModelRunner`

`ModelRunner` 在本阶段的职责是：

- 保持现有 public `RunPrefillChunk(...)` 不变
- 新增 internal stream-aware `RunPrefillChunk(...)` 重载

推荐接口方向：

- 保留：
  - `RunPrefillChunk(prompt_token_ids, start, end, sequence_id)`
- 新增：
  - `RunPrefillChunk(prompt_token_ids, start, end, cudaStream_t compute_stream, sequence_id)`

这样可以保证：

- `LLMEngine` 等外部调用方不受影响
- `GPUWorker` 能显式切到 prefill internal stream-aware 路径

### 7.2 `QwenModel`

`QwenModel` 的目标不是重写 prefill，而是：

- 保留现有 `ForwardPrefillChunkArgmax(...)` 语义
- 新增 internal stream-aware 重载
- 在这个重载内部继续按当前 token-step 语义推进，但每一步调：
  - `ForwardDecodeArgmax(..., compute_stream, ...)`

这一步的价值非常大：

- 不需要在本阶段重新定义 chunked prefill 的数学语义
- 不需要额外引入新的 prefill CUDA 子路径
- 可以直接复用 Phase 5C 已经验证过的 paged decode stream-aware 叶子链

### 7.3 `DecoderLayer`

本阶段明确 **不新增** `ForwardPrefillPaged(...)` 的 stream-aware 重载。

原因：

- 当前 chunked prefill 主路径不直接走 `ForwardPrefillPaged(...)`
- 它本质上是“多次 decode step”
- 因此在本阶段继续沿用 Phase 5C 已经打通的 `ForwardDecodePaged(..., compute_stream)` 更符合 YAGNI

## 8. `GPUWorker` 的变更

`GPUWorker` 是本阶段最关键的执行边界收口点。

当前 prefill 路径的问题是：

- metadata 已 stage
- 但 prefill 执行期还没有真正消费 staged prefill metadata
- `RunPrefillChunk(...)` 也没有 internal stream-aware 入口

Phase 5D 中推荐改造：

- 保留现有的：
  - `cudaEventRecord(metadata_ready_event_, metadata_stream_)`
  - `cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0)`
- 新增 prefill staged metadata materialization
- 在 prefill 执行期校验 staged metadata 身份字段不漂移
- `GPUWorker` prefill 路径切换到：
  - `model_runner_.RunPrefillChunk(..., compute_stream_, staged.sequence_id)`

这样 `GPUWorker` 的多流 ownership 会更加对齐：

- `metadata_stream_`：decode + prefill metadata staging
- `compute_stream_`：decode + paged chunked-prefill 的内部 CUDA-backed execution ownership

## 9. 文件边界

### 9.1 推荐新增

- `mytrue_vllm/include/runtime/staged_prefill_metadata.h`
- `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
- `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

### 9.2 推荐修改

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/README.md`

### 9.3 明确不动

- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `ContinuousKVCache` 路径

## 10. 测试策略

### 10.1 叶子层测试

新增 `test_staged_prefill_metadata.cpp`，验证：

- staged prefill metadata 能从 `ExecutionMetadataArena::prefill_view()` 正确恢复
- 第二次 materialize 不依赖原始 host-side prefill buffer
- 边界条件（负 entry 数、空数据、非法 chunk span）能正确报错

### 10.2 `ModelRunner` 聚焦测试

新增 `test_model_runner_prefill_chunk_stream.cpp`，验证：

- stream-aware `RunPrefillChunk(...)` 可以在 paged backend 下正常执行
- chunked prefill 的输出语义与当前实现一致
- 它不会破坏后续 decode 的 metadata 与序列状态

### 10.3 `GPUWorker` 黑盒回归

补强 `test_gpu_worker.cpp`，验证：

- prefill-only iteration 行为不退化
- mixed iteration 中 prefill 结果身份信息不漂移
- prefill 路径也真正消费 staged metadata，而不是只依赖原始 host-side prefill entry

### 10.4 Python integration 回归

至少保留并执行：

- `test_chunked_prefill_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_paged_block_boundary_integration.py`

目标：

- 确保 chunked prefill 的最终输出不退化
- mixed workload 与 block growth 行为不退化
- metadata trace 统计字段依旧成立

## 11. 验收标准

Phase 5D 的验收标准如下：

1. `GPUWorker` prefill 路径在执行期消费 staged prefill metadata
2. `ModelRunner -> QwenModel` 具备 prefill-chunk internal stream-aware 重载
3. `paged chunked-prefill` 内部逐 token 复用的 decode-side CUDA-backed linear/GEMM 子链路显式归属 `compute_stream_`
4. `LLMEngine` 外部接口不变
5. `ForwardPrefillArgmax(...)` 与 full prefill 主路径语义不变
6. `ContinuousKVCache` backend 语义不变
7. Phase 5C 的 decode-only internal stream-aware 不退化
8. C++ 全量测试与关键 Python integration 通过
9. README 明确记录：
   - Phase 5D 只覆盖 paged chunked-prefill
   - 不是 full prefill device-native

## 12. 风险与缓解

### 风险 1：看起来做了 prefill stream-aware，实际只是“从 prefill 入口调用了旧逻辑”

缓解：

- 明确要求 `GPUWorker` prefill 执行期消费 staged prefill metadata
- 新增 `RunPrefillChunk(..., compute_stream, ...)` 与 `ForwardPrefillChunkArgmax(..., compute_stream, ...)`

### 风险 2：把 full prefill 一起卷进来

缓解：

- 设计与文件边界中明确不碰 `ForwardPrefillArgmax(...)` 与 `ForwardPrefillPaged(...)`
- 只盯住当前调度器真实使用的 paged chunked-prefill 主路径

### 风险 3：误以为要把 prompt token 也一起 staged 到 device

缓解：

- 本阶段明确只让 staged metadata 接管执行元数据 ownership
- `prompt_token_ids` 继续保持 host-owned

### 风险 4：破坏 Phase 5C decode 路径

缓解：

- chunked prefill 直接复用 Phase 5C decode stream-aware 叶子链
- C++ 与 Python 回归必须覆盖 mixed workload 和 block boundary

## 13. 后续衔接

Phase 5D 完成后，后续更自然的顺序是：

1. 把 `ForwardPrefillArgmax(...)` / `ForwardPrefillPaged(...)` 做成等价的 paged full-prefill internal stream-aware
2. 再考虑是否把 `ContinuousKVCache` 的 prefill / decode 内部 ownership 对齐
3. 再考虑让 `paged_attention` 直接消费 device metadata pointer
4. 再向 token packing、CUDA Graph、fused multi-request kernel 继续推进

因此，Phase 5D 的价值是：

- 先把当前真实使用的 paged chunked-prefill 主路径 ownership 做对
- 继续沿着 “先主路径、后全量路径；先 internal stream-aware、后 device-native” 的节奏推进

## 14. 设计自检

### 14.1 Placeholder scan

- 本文档不包含 `TODO / TBD / implement later`
- 各目标、非目标、文件边界、验收标准与后续衔接均已明确写出

### 14.2 Internal consistency

- 目标明确限定为 `paged chunked-prefill internal stream-aware`
- 非目标明确排除了 full prefill、continuous backend 与 device-native prefill
- 核心执行流、文件边界、测试策略与验收标准保持一致

### 14.3 Scope check

- 本阶段范围聚焦，可以由一份 implementation plan 覆盖
- 不需要继续拆成更小设计子阶段

### 14.4 Ambiguity check

- “prefill internal stream-aware” 在本文中被明确限定为：
  - staged prefill metadata 的执行期消费
  - paged chunked-prefill 内部逐 token decode-side CUDA-backed 子链路归属 `compute_stream_`
  - 不是 full prefill device-native
