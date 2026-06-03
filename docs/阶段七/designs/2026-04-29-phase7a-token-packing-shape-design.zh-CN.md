# Qwen2.5-0.5B 第七阶段 A 设计说明

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Token Packing Shape & Batch Utilization`

## 1. 背景

到 Phase 6C 为止，工程已经具备：

- `PagedKVCache`
- `chunked prefill + paged decode`
- mixed-request continuous batching
- batched full-prefill main path
- batch trace / JSON 可观测性

但当前 prefill 主链还有一个很明确的结构性限制：虽然 scheduler 已经能把多个 prefill span 塞进同一个 iteration，`GPUWorker` 仍然是按 `prefill_entries` 逐条执行 `RunPrefill(...)` 或 `RunPrefillChunk(...)`。这意味着我们还没有真正形成“packed prefill”的执行形状，后续也就无法诚实地推进“消除 batch 内 padding 浪费”的优化。

换句话说，当前工程离目标项目里的“Token Packing”只差一层非常关键的中间态：先把 packed prefill 作为一等公民的计划/元数据/trace 契约立起来，再谈更激进的 fused multi-request prefill kernel。

## 2. 问题定义

本阶段要解决的不是最终性能数字，而是下面这个工程问题：

- 让 batch iteration 对“多个 prefill span 被打包成一个 packed prefill group”这件事有稳定、可测试、可落盘的表示。
- 在不改 `QwenModel` 数学语义、不重写 kernel 的前提下，把 packed shape 贯穿到 `Scheduler -> BatchMetadata -> BatchExecutionContext -> LLMEngine trace -> JSON`。
- 保留当前 correctness-first 路径，让 `GPUWorker` 继续按现有逐条 prefill 执行；也就是说，本阶段先建立 packed 形状与 observability，不在这一阶段强行引入 fused multi-request prefill 计算。

## 3. 方案比较

### 方案 A：只在 scheduler 层做“记账式 token packing”

做法：

- 只在 `IterationPlan` 上新增几个统计数字
- 不增加 packed group / segment 结构
- 继续完全依赖现有 `prefill_chunks`

优点：

- 改动最小
- 风险最低

缺点：

- 本质上只是“统计学上的 packing”，不是执行形状
- 后续想接入真实 packed prefill 时，接口还要重做
- 很容易写出看起来像优化、实际上没有新契约的伪进展

结论：

- 不推荐。它太轻了，无法作为后续真实性能阶段的稳固前置。

### 方案 B：引入 packed-prefill group 契约，但执行仍走串行 fallback

做法：

- 在 `IterationPlan` 中引入 `PackedPrefillGroup`
- 保留原有 `prefill_chunks` 作为 flattened legacy view
- 在 `BatchMetadata` / `BatchExecutionContext` 中补 packed group 边界信息
- 在 `LLMEngine` trace 与 JSON 中新增 `packed_prefill_groups`
- `GPUWorker` 当前阶段仍按 flat `prefill_entries` 逐条执行，packed group 主要用于 trace、验证和下一阶段接口稳定

优点：

- 工程边界清楚，后续 fused kernel 可直接接入
- correctness 风险可控，不需要立即改数学路径
- 能把“packed 形状”变成真实、可测试的系统契约

缺点：

- 这一阶段不会直接带来显著吞吐提升
- 需要同时维护 `prefill_chunks` 与 `packed_prefill_groups` 两层视图

结论：

- 推荐。它是当前工程状态下最合理的下一步。

### 方案 C：直接跳到 fused multi-request prefill kernel

做法：

- 直接设计 packed token buffer
- 重写多请求 prefill 的模型前向主链
- 一次性吃下 scheduler、metadata、kernel、trace、benchmark

优点：

- 最接近最终高性能目标

缺点：

- 范围过大
- 当前工程还没有稳定的 packed shape 契约，直接上 fused kernel 风险很高
- 很容易在 correctness、可观测性和接口稳定性上同时失控

结论：

- 当前不推荐，应该留到 Phase 7B 或更后面。

## 4. 采用方案

本阶段采用 **方案 B：packed-prefill group 契约 + 串行 fallback 执行**。

核心设计如下：

### 4.1 Scheduler 层

- `IterationPlan` 新增 `packed_prefill_groups`
- 每个 `PackedPrefillGroup` 包含多个 `PackedPrefillSegment`
- 每个 segment 明确记录：
  - `request_id`
  - `sequence_id`
  - `chunk_start`
  - `chunk_end`
  - `packed_token_begin`
  - `packed_token_end`

Phase 7A 的分组策略保持克制：

- 一个 iteration 内所有已经 admitted 的 `prefill_chunks` 按现有 arrival order 顺序，打包进一个 group
- `packed_token_count = 各 segment token 数之和`
- 先不引入多 group bin-packing、长度分桶、best-fit 等更复杂 admission 逻辑

### 4.2 Metadata / ExecutionContext 层

- `BatchMetadata` 新增 packed group 边界数组，例如：
  - `prefill_group_indptr`
  - `prefill_packed_token_indptr`
- `BatchExecutionContext` 新增 host-side packed group 视图
- 当前阶段不把 packed group 信息推进到 staged device schema；仍然只把它作为 host-side orchestration 契约

### 4.3 GPUWorker / Engine / JSON 层

- `GPUWorker` 本阶段仍按 `prefill_entries` 逐条执行 prefill，不改动 `ModelRunner` / `QwenModel` 数学路径
- `LLMEngine` 新增 packed-prefill trace：
  - `packed_prefill_group_count`
  - `packed_prefill_segment_count`
  - `packed_prefill_groups`
- `main.cpp` 把这些字段落进 batch `dump-steps-json`

这保证：

- 我们没有伪装成“已经完成真实性能优化”
- 但系统已经具备了 packed-prefill 的稳定外部契约

## 5. 非目标

Phase 7A 明确不做：

- fused multi-request prefill kernel
- token packing 后的真正 CUDA 侧并行执行
- `Scheduler` 的复杂 bin-packing admission 重写
- `BatchMetadata` staged schema 扩展到 device-native packed prefill
- `QwenModel` / `DecoderLayer` 数学路径重写
- benchmark 数字对外承诺
- Llama 支持

## 6. 验证策略

本阶段的验证重点是“packed 形状是否真实存在并稳定贯穿”，而不是吞吐数字：

- C++：
  - `test_scheduler` 验证 packed group 形成逻辑
  - `test_batch_metadata` 验证 packed group 边界数组
  - `test_batch_execution_context` 验证 execution context packed view
- Python：
  - 新增 `test_packed_prefill_trace_integration.py`
  - 强化 `test_gpuworker_metadata_trace_integration.py`
  - 保持 `test_continuous_batching_mixed_requests.py`、`test_batched_full_prefill_path_integration.py` 继续通过

## 7. 通过标准

当下面几件事同时成立时，Phase 7A 可视为完成：

- mixed prefill iteration 的 JSON 中能稳定看到 `packed_prefill_groups`
- `packed_prefill_group_count` / `packed_prefill_segment_count` 与 `prefill_chunks` 保持一致关系
- packed segment 的 token offset 连续无重叠
- 现有 full-prefill / chunked-prefill / mixed workload correctness 回归不倒退
- 文档中明确声明“这是 token packing 形状与契约阶段，不是 fused kernel 性能阶段”
