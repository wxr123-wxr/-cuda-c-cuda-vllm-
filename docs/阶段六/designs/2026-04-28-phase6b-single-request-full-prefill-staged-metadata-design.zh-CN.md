# Phase 6B 设计说明：Single-Request Full-Prefill Staged Metadata

> 日期：2026-04-28
> 范围：`mytrue_vllm/`
> 主题：在不提前引入多请求调度重构的前提下，把 single-request paged full prefill 接入现有 staged metadata 执行语义

## 1. 背景

截至 Phase 6A，项目已经补齐了 paged full prefill 的 internal stream-aware 主链：

- `ModelRunner` 默认持有内部 `compute_stream_`
- `ModelRunner -> QwenModel -> DecoderLayer::ForwardPrefillPaged(...)` 已支持 full prefill 的 stream-aware 透传
- full prefill 保持 batched multi-token prefill 语义，没有退化为 token-step decode 复用路径

但从控制面结构看，single-request full prefill 仍然和前几阶段的 staged metadata 体系脱节：

- chunked prefill / decode 已经具备 `host metadata -> device staging -> compute stream materialization -> execute` 的统一语义
- single-request full prefill 仍然是 `prompt_token_ids -> positions -> token_locations` 直接在 host 侧构造后下钻到模型层
- 因此 full prefill 仍是一条“功能上正确，但控制面 ownership 不统一”的特殊路径

Phase 6B 的目标不是宣称 full prefill 已经 device-native，而是先把它纳入现有 metadata staging 语义，为后续性能阶段继续压缩 CPU 参与度打基础。

## 2. 当前问题

当前 single-request full prefill 存在以下结构性问题：

1. 它没有复用 `ExecutionMetadataArena`，因此 metadata transfer stats 无法覆盖 full prefill 这条链
2. 它没有 `metadata_stream -> metadata_ready_event -> compute_stream` 这类 staged ownership 语义
3. 它和 chunked prefill 在“控制面如何进入执行层”上是两套不同机制
4. 后续如果要把 full prefill 接入更完整的 batch 执行框架，当前路径会成为额外的兼容成本

更关键的是，这个问题不能靠“再加一个 stream 参数”解决。Phase 6A 已经补齐了 full prefill 的 compute stream 归属，但它还没有补齐 metadata plane 的统一性。

## 3. 本阶段目标

Phase 6B 的目标是：

1. 让 single-request paged full prefill 复用现有 staged prefill metadata 语义
2. 让 full prefill 的执行入口具备可观测的 metadata transfer stats
3. 保持 Phase 6A 的 full prefill 数学语义与外部接口不变
4. 为后续 Phase 6C 的更完整 multi-request full prefill 接入打好控制面边界

## 4. 本阶段明确不做的内容

Phase 6B 明确不包含以下范围：

- 不把 single-request full prefill 直接并入 `GPUWorker::ExecuteIteration(...)`
- 不修改 `Scheduler / BatchMetadata / PredictedDecodeBatchMetadata`
- 不引入 multi-request full prefill batching
- 不把 `prompt_token_ids` 改成 device-resident token buffer
- 不修改 `LaunchEmbeddingGather(...) / LaunchRmsNorm(...) / LaunchDenseAttentionPrefill(...)`
- 不修改 `PagedKVCache::WriteToken(...)`
- 不宣称 full prefill 已经成为真正的 full device-native prefill

因此，本阶段成功的定义是“控制面接入 staged metadata 体系”，而不是“full prefill 已经完全去 host 化”。

## 5. 方案比较

### 5.1 方案一：只在 `ModelRunner` 内部新增一套 full-prefill 本地 metadata 结构

做法：

- 为 single-request full prefill 额外定义一套简化 metadata 结构
- 不接入 `ExecutionMetadataArena`
- 仅在 `ModelRunner` 内部自行组织 metadata 并执行

优点：

- 改动范围最小
- 上手最快

缺点：

- 会长出与 staged metadata 平行的第二套控制面
- 后续接 Phase 6C 时难以复用
- 不利于统一 metadata transfer stats 口径

### 5.2 方案二：复用现有 staged metadata 体系，但范围只限 single-request full prefill

做法：

- 为 single-request full prefill 新增一条窄执行链
- 复用 `ExecutionMetadataArena`、`PrefillDeviceMetadataView`、`MaterializeStagedPrefillMetadata(...)`
- 只描述单请求所需的最小 prefill 控制面，不提前引入多请求调度抽象

优点：

- 与 Phase 5/6A 的 metadata ownership 演进方向一致
- full prefill 能纳入统一 transfer stats 与 staged 语义
- 为后续 multi-request 接入保留自然升级路径

缺点：

- 需要补一层 single-request execution context 胶水代码
- 相比方案一，初期改动稍多

### 5.3 方案三：直接把 full prefill 并入 `GPUWorker` 主批处理路径

做法：

- 让 single-request full prefill 也通过 `BatchExecutionContext + GPUWorker::ExecuteIteration(...)`
- 尝试和 chunked prefill / decode 统一为一个完整批处理入口

优点：

- 长期看最统一

缺点：

- 会提前把 Phase 6B 膨胀成半个 Phase 6C
- 会引入不必要的 scheduler / batch 路径耦合
- 风险和回归面都明显扩大

### 5.4 选型结论

本阶段采用方案二。

原因：

- 它准确命中当前缺口：single-request full prefill 还没有 staged metadata ownership
- 它复用已有机制，而不是额外发明一套平行控制面
- 它能把阶段范围稳定控制在“单请求 full prefill”内，不提前扩张到多请求调度层

## 6. 设计结论

### 6.1 核心思路

Phase 6B 将为 single-request full prefill 新增一条独立但窄边界的执行链：

1. 构建 single-request full-prefill execution context
2. 通过 `ExecutionMetadataArena` 把 prefill metadata staged 到 device
3. 在 compute stream 上 materialize 成 host-owned staged prefill metadata
4. 用 materialized span 驱动现有 full prefill 主链执行

这里的关键是：

- staged metadata 只承载控制面
- 现有 full prefill 的数学执行主链仍然由 `ModelRunner -> QwenModel -> DecoderLayer::ForwardPrefillPaged(...)` 负责
- `prompt_token_ids` 暂时仍保留 host-owned 传递方式

### 6.2 数据结构设计

本阶段新增一个 single-request full-prefill execution context，建议包含：

- `sequence_id`
- `request_slot`
- `chunk_start`
- `chunk_end`
- `prompt_token_ids`

其中：

- `chunk_start` 固定为 `0`
- `chunk_end` 固定为 `prompt_token_ids.size()`
- `request_slot` 作为单请求场景下的稳定标识，固定为 `0`

配套新增一个结果结构，用于把 full prefill 这条 staged 执行链的 metadata transfer stats 与模型输出一起返回给 `ModelRunner` 内部消费或测试验证。

本阶段不新增新的 device metadata view 类型，直接复用现有：

- `PrefillDeviceMetadataView`
- `StagedPrefillExecutionMetadataEntry`
- `StagedPrefillExecutionMetadataBatch`

### 6.3 执行流设计

single-request paged full prefill 的执行流将变为：

`ModelRunner::RunPrefill(prompt_token_ids, sequence_id)`
-> 构建 single-request full-prefill context
-> `ExecutionMetadataArena::Stage(context, metadata_stream_)`
-> `cudaEventRecord(metadata_ready_event_, metadata_stream_)`
-> `cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0)`
-> `MaterializeStagedPrefillMetadata(prefill_view, 1, compute_stream_)`
-> 校验 `sequence_id / request_slot / chunk span`
-> 调用现有 full-prefill 内部执行体
-> 返回 `ModelStepOutput`

注意：

- 这里不会复用 `GPUWorker::ExecuteIteration(...)`
- 这里也不会让 full prefill 伪装成 chunked prefill 多步执行
- 这里 materialize 出来的 chunk span 只是 `[0, prompt_token_ids.size())` 这一整段 full prefill 边界

### 6.4 `ModelRunner` 设计

`ModelRunner` 在本阶段承担主要 orchestration 职责：

- 保持现有 public `RunPrefill(...)` 调用接口不变
- 内部持有 full-prefill staging 所需的 `ExecutionMetadataArena`
- 新增与 full-prefill staging 配套的 `metadata_stream_` 和 `metadata_ready_event_`
- 新增一个“internal full-prefill execute body”，负责消费 materialized staged metadata 后调用模型层

推荐做法是：

- 让 `RunPrefill(prompt_token_ids, sequence_id)` 走完整的 staged metadata 流
- 让一个更窄的内部 helper 专门负责“在 metadata 已准备好后执行 full prefill 主体”

这样可以避免把 `QwenModel` 变成 metadata orchestration 层。

### 6.5 `QwenModel` 设计

`QwenModel` 在本阶段不承担 staged metadata 组织职责，只负责保留 full prefill 的模型执行语义。

也就是说：

- `ForwardPrefillArgmax(...)` 的主体数学路径保持不变
- 它继续接收完整 `prompt_token_ids`
- `positions` 和 `token_locations` 仍在当前 full-prefill 主链内生成

这样做的目的是把 6B 的改动严格限制在 runtime 控制面，而不是把模型层和 metadata plane 耦合起来。

### 6.6 `ExecutionMetadataArena` 与 staged metadata 设计

本阶段不改 `PrefillDeviceMetadataView` 字段形态，也不改 `MaterializeStagedPrefillMetadata(...)` 的语义。

single-request full prefill 只需满足：

- staged prefill entry count 为 `1`
- `sequence_id` 正确
- `chunk_start == 0`
- `chunk_end == prompt_token_ids.size()`
- `request_slot == 0`

因此 6B 的重点不是扩展 metadata 结构，而是把 existing prefill staged path 复用到 full prefill。

## 7. 文件边界

### 7.1 预计修改

- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/runtime/execution_metadata_arena.h`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/README.md`

### 7.2 预计新增

- 一个 single-request full-prefill execution context 头文件
- 一个 single-request full-prefill execution context 源文件
- 至少一个 C++ 聚焦回归测试文件
- 必要时补一个 Python 集成测试

### 7.3 明确不动

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- `mytrue_vllm/src/runtime/batch_metadata.cpp`
- `mytrue_vllm/src/runtime/predicted_decode_metadata.cpp`
- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`

## 8. 测试策略

### 8.1 C++ 聚焦测试

本阶段至少补以下验证：

1. single-request paged full prefill 会走 staged prefill metadata 语义，而不是直接裸调用
2. full prefill 的 metadata transfer stats 可观测，且 entry count / span 正确
3. full prefill 输出与 Phase 6A 基线保持一致
4. full prefill 后续 decode 承接不回退

### 8.2 Python 集成测试

建议保留并复跑以下验证：

- `test_default_paged_backend.py`
- `test_chunked_prefill_integration.py`
- `test_paged_decode_step.py`
- `test_full_prefill_matches_chunked_prefill.py`

如果 6B 新增了对外可观测的 trace 或 result 字段，再补一个只覆盖 single-request full prefill staged 行为的 Python 集成测试。

## 9. 验收标准

Phase 6B 完成的验收标准是：

- single-request full prefill 已纳入 staged prefill metadata 语义
- full prefill 具备可观测的 metadata transfer stats
- 现有 paged full prefill 正确性与 Phase 6A 保持一致
- full prefill 后续 decode handoff 不回退
- 文档明确说明：这仍然不是 full device-native prefill

## 10. 风险与后续衔接

本阶段的主要风险是“把控制面接入 staged metadata”误做成“把 full prefill 整体改造成 batch worker 路径”。

为避免这个风险，本设计明确限制：

- 只做 single-request
- 不动 scheduler / batch iteration 主路径
- 不重写 full prefill 数学执行逻辑

Phase 6B 完成后，后续最自然的承接顺序是：

1. 继续把 full prefill 的 host-side control plane 压缩得更薄
2. 再评估哪些 full-prefill 子算子值得真正 device-native 化
3. 最后再进入 Phase 6C，把 full prefill 更完整地接入多请求调度路径
