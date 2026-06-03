# Phase 8A 设计：真实的 Paged Chunked-Prefill 数学路径

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Paged Chunked-Prefill Math Path / Phase 8A`

## 1. 这一阶段为什么现在做

第七阶段已经完成了 `packed-prefill` 从 control-plane shape 到 runtime execution 主链的推进，但它完成的是“执行接线”而不是“真实的 multi-token prefill 数学路径”。

当前仍存在两个关键事实：

- `QwenModel::ForwardPrefillChunkArgmax(...)` 仍然通过逐 token 调 `ForwardDecodeArgmax(...)` 实现 chunked prefill。
- `ModelRunner::RunPackedPrefillGroup(...)` 仍然逐 token 预测 append slot、构造 decode metadata，然后调 `RunDecodeStep(...)`。

因此，当前的 chunked / packed prefill 虽然已经进入 paged runtime 主链，但执行语义仍更接近 “decode loop replay”，而不是“真实的 prefill math path”。

这使得我们在阶段七之后，不应该立刻跳到最终版 fused multi-request kernel；更合理的下一步，是先把单序列 / 单 segment 的真实 multi-token prefill 数学路径补齐，再让 packed group 复用这条路径。

## 2. 当前缺口的精确定义

Phase 8A 要解决的不是“所有 prefill 都变成最终版 fused kernel”，而是下面这个更窄但更关键的问题：

- 当一个 paged sequence 已经有 prefix KV 时，后续 chunked prefill 应该能以“一个 chunk”为单位完成 Q/K/V 计算、paged KV 写入和 causal attention，而不是逐 token 回退到 decode。
- 当 packed-prefill group 中的某个 segment 代表一个连续 chunk span 时，这个 segment 应优先复用真实的 chunked-prefill 数学路径，而不是继续逐 token decode replay。

换句话说，Phase 8A 的目标是把：

- `single-request chunked prefill`
- `packed-prefill segment execution`

都从 “decode-step loop” 推进为 “real multi-token prefill math path”。

## 3. 方案对比

### 方案 A：直接跳到 fused multi-request packed prefill kernel

优点：

- 最接近最终高吞吐目标。
- 从简历叙事上最有冲击力。

缺点：

- 需要同时改动 `kernel / decoder layer / model runner / packed scheduler contract / trace / correctness baseline`。
- 当前代码里甚至单序列 chunked prefill 都还没有真实 multi-token math path，直接做 multi-request fusion 风险过高。
- 一旦 correctness 出问题，很难定位到底是 chunk semantics、paged metadata 还是 fusion descriptor 出错。

### 方案 B：先补齐真实的 paged chunked-prefill 数学路径，再让 packed segment 复用

优点：

- 直接命中当前最核心的执行语义缺口。
- 单序列 chunk path 和 packed segment path 可以共享同一条数学主链。
- 后续如果继续做 fused multi-request kernel，这一层会成为稳定而清晰的基线。

缺点：

- 这一阶段仍不是最终版 fused multi-request kernel。
- 性能收益会受限于“segment 之间仍然串行”这一事实。

### 方案 C：先做 profiling / benchmark / closeout harness，再回头改 chunk math path

优点：

- 风险最低，结果最容易稳定输出。
- 可以更早形成阶段性 benchmark 文档。

缺点：

- 没有继续推进核心执行路径。
- 会把“chunk / packed 仍然是 decode loop”的根本问题继续往后拖。

## 4. 推荐方案

推荐采用 **方案 B**。

原因很明确：

- 它把阶段七留下的“runtime 接通但数学路径仍旧保守”的缺口补上。
- 它不会过早把复杂度推到 fused multi-request kernel。
- 它为后续真正的 packed prefill fusion 提供了更可信的单 segment correctness baseline。

本轮根据当前会话里“继续推进、按推荐方案直接做”的授权，Phase 8A 默认采用方案 B 进入设计与实现。

## 5. Phase 8A 的完成边界

Phase 8A 完成时，应该满足：

- `QwenModel::ForwardPrefillChunkArgmax(...)` 在 paged backend 下不再逐 token 调 decode path。
- `DecoderLayer` 新增真实的 paged chunked-prefill 执行入口，能够处理“已有 prefix KV + 当前 chunk tokens”的 causal attention。
- `ModelRunner::RunPackedPrefillGroup(...)` 不再对 packed segment 做逐 token decode replay，而是按 segment 复用真实 chunked-prefill 路径。
- `GPUWorker` 的 packed-prefill execution 在 segment 级别真正进入 multi-token prefill math path。
- 回归测试和 integration 能证明：
  - chunked prefill 与原 decode-loop baseline 在输出上一致；
  - packed-prefill segment 输出与原 baseline 一致；
  - 执行语义已经不再是旧的 decode-loop contract。

## 6. 非目标

本阶段明确不做：

- brand-new fused multi-request prefill kernel
- 多 request 共享一个 attention kernel launch 的真正 fusion
- CUDA Graph
- multi-GPU
- quantization
- 更激进的 service / serving packaging

同时，本阶段也不要求把 full-prefill 路径重写成新的 paged prefill kernel。Phase 8A 只聚焦：

- paged chunked prefill
- packed-prefill segment reuse

## 7. 设计总览

### 7.1 新的 attention kernel 边界

新增一个新的 launcher，例如：

```cpp
void LaunchPagedAttentionPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const std::int32_t* block_table,
    std::int32_t num_blocks,
    std::int32_t chunk_start,
    std::int32_t chunk_token_count,
    TensorView output);
```

它的职责是：

- 读取 paged KV cache 中已经存在的 prefix key/value；
- 同时读取本 chunk 已经写入 paged cache 的 token；
- 对 chunk 中每个 query token 按 absolute position 做 causal attention；
- 输出整个 chunk 的 attention context。

这意味着 attention 的 source of truth 将变成：

- paged KV cache pool
- sequence block table
- absolute chunk positions

而不再是 “每个 token 单独预测 append slot 后跑 decode”。

### 7.2 `DecoderLayer` 的 chunk prefill 入口

`DecoderLayer` 需要新增一个面向 paged chunk 的执行入口，职责与当前 `ForwardPrefillPaged(...)` 不同：

- `ForwardPrefillPaged(...)` 面向空序列 full-prefill
- 新入口面向“已有 prefix + 当前 chunk”

它的核心步骤是：

1. 对 chunk hidden states 做 RMSNorm、Q/K/V 线性映射与 RoPE。
2. 为 chunk 中每个 token 预留 / 使用已经分配好的 `TokenBlockLocation`。
3. 先把 chunk 的 K/V 写入 paged cache。
4. 调用新的 `LaunchPagedAttentionPrefill(...)` 对整段 chunk 做 causal attention。
5. 继续走 `o_proj + residual + MLP`。

### 7.3 `QwenModel` 的 chunk prefill 语义

`QwenModel::ForwardPrefillChunkArgmax(...)` 在 paged backend 下需要真正变成：

- 读取 chunk token slice
- 按 absolute position 构造 `positions`
- 为 chunk 分配 paged token slots
- 每层走新的 `ForwardPrefillPagedChunk(...)`
- 返回整个 chunk 的最终 token 输出

它不再逐 token 委托给 `ForwardDecodeArgmax(...)`。

为了复用 packed segment 路径，本阶段建议新增一个更窄的 helper 入口，例如：

```cpp
ModelStepOutput ForwardPrefillChunkTokensArgmax(
    const std::vector<std::int32_t>& chunk_token_ids,
    std::int32_t chunk_start,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id);
```

这样：

- 普通 chunked prefill 可以从完整 prompt slice 后复用这个 helper；
- packed segment 也可以直接传入 segment 自己的连续 token slice；
- 避免 `packed group` 为了复用 chunk path 被迫伪造完整 prompt buffer。

### 7.4 `ModelRunner` 与 packed group 的复用方式

`ModelRunner::RunPrefillChunk(...)` 变成普通 chunk path 的入口。

`ModelRunner::RunPackedPrefillGroup(...)` 则保持 group contract 不变，但 segment 执行方式从：

- `PredictAppendTokenSlot + BuildOwnedDecodeAttentionMetadata + RunDecodeStep`

改为：

- 切出 segment token slice
- 调用新的 chunk-token prefill helper

这样做的结果是：

- packed group 仍然是“多个 segment 串行执行”
- 但每个 segment 已经升级成“真实 multi-token prefill math path”

这正是 Phase 8A 想完成的边界。

### 7.5 观测与外部语义

为了让测试能够区分：

- `paged decode`
- `paged chunked-prefill`
- `dense/full-prefill`

本阶段建议让新的真实 chunk/prefill math path 返回：

```cpp
output.attention_backend = "paged_prefill";
```

保留：

- decode path：`"paged"`
- full-prefill dense path：`"dense"`

这样 integration 就能直接识别：

- chunked prefill 不再只是 decode-loop replay
- packed segment 也已经切换到真正的 prefill math path

## 8. 数据流

Phase 8A 的 paged chunk path 数据流应为：

1. `Scheduler / LLMEngine` 继续产生 chunk span 或 packed group。
2. `GPUWorker` 继续 materialize staged metadata。
3. 对普通 chunk：
   - `GPUWorker -> ModelRunner::RunPrefillChunk(...)`
   - `ModelRunner -> QwenModel::ForwardPrefillChunkTokensArgmax(...)`
4. 对 packed group：
   - `GPUWorker -> ModelRunner::RunPackedPrefillGroup(...)`
   - group 内每个 segment 切出 token slice
   - segment 复用 `ForwardPrefillChunkTokensArgmax(...)`
5. `DecoderLayer::ForwardPrefillPagedChunk(...)` 写入 paged KV 并执行 paged chunk attention。
6. 输出回到 `PrefillExecutionOutput / BatchIterationTrace / JSON`。

## 9. 风险与防护

### 9.1 风险：chunk causal 边界写错

最危险的问题是：

- query token 看到了本不该看到的 future token
- 或者没有看到应该看到的 prefix token

防护方式：

- 为 paged chunk attention 写独立的手工基准测试；
- 用 decode-loop baseline 做逐 chunk 对照；
- 用 full-prefill vs chunked-prefill integration 保证端到端一致。

### 9.2 风险：先写 KV 再读 KV 的时序出错

本阶段的 paged chunk prefill 依赖：

- 先把 chunk K/V 写入 paged cache
- 再对 chunk queries 做 causal attention

防护方式：

- 在 layer 级单测中验证 chunk 内最后一个 token 能看到此前 chunk token；
- 在 integration 中验证 chunked 与 full-prefill 的输出一致。

### 9.3 风险：packed group 虽然换了 API，但仍偷偷回到 decode loop

防护方式：

- packed group 的 C++ 回归需要验证每个 segment 的 `attention_backend == "paged_prefill"`；
- Python integration 需要验证 packed-prefill 的 request prefill steps 也显式体现新的 backend。

## 10. 验证策略

至少需要覆盖：

- kernel / launcher 级：
  - `LaunchPagedAttentionPrefill(...)` 对 prefix + chunk causal mask 正确
- model runner 级：
  - `RunPrefillChunk(...)` 与 decode-loop baseline 输出一致
  - `RunPackedPrefillGroup(...)` 与旧 baseline 输出一致，但 backend 变为 `paged_prefill`
- worker / engine 级：
  - packed group、mixed prefill、full+chunk mixed batch 继续正确
- Python integration：
  - chunked vs full prefill 一致
  - packed trace integration 继续正确
  - batch full/chunked mixed trace 继续正确

## 11. Phase 8A 完成后的阶段关系

Phase 8A 完成后，项目状态将从：

- packed-prefill 已进入 runtime
- 但 chunk / packed 仍主要依赖 decode-loop 语义

推进为：

- chunked prefill 已进入真实 multi-token paged prefill 数学路径
- packed segment 已复用真实 chunk prefill path
- 但多 request fusion 仍未发生

这会为后续更有价值的阶段铺路：

1. `Phase 8B / 9A`：把多个 segment 真正融合到单次 multi-request packed prefill kernel
2. 更进一步的 profiling / benchmark / throughput 优化

## 12. 结论

Phase 8A 的正确定位不是“终极 fused kernel”，而是：

- 让 chunked prefill 摆脱 decode-step loop
- 让 packed-prefill segment 真正进入 prefill 数学主链

如果这一步不先做，后续直接冲 multi-request fusion，会缺少一个稳定、可验证、可回归的 single-segment packed-prefill baseline。
