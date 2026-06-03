# Phase 8 完整收尾设计：Packed Group Math Path + Benchmark Closeout

> 日期：2026-05-07
> 范围：`mytrue_vllm/`
> 主题：`Phase 8 Full Closeout`

## 1. 当前状态与缺口

Phase 8A 已经完成了两件关键工作：

- 单请求 `paged chunked-prefill` 不再逐 token 回退到 decode replay，而是进入真实的 multi-token prefill 数学路径。
- `packed-prefill` 的每个 segment 已经能复用真实的 chunk prefill path。

但这还不是“完整的第 8 阶段”。

当前仍然存在两个决定性缺口：

1. `ModelRunner::RunPackedPrefillGroup(...)` 仍然按 `segment` 逐段串行调用 chunk prefill helper。
2. 工程还没有形成面向 `Phase 8` 的 A/B benchmark / profiling harness，因此还不能稳定输出“旧 packed 串行路径 vs 新 packed group 数学路径”的可复现实验结果。

换句话说，`8A` 解决的是“真实 chunk path 是否成立”，而不是“packed group 是否真正共享一条 group-level 数学主链”。

## 2. 第 8 阶段完整收尾的目标

为了把整个第 8 阶段诚实地收尾，我建议把剩余工作定义为两个子阶段：

- `Phase 8B`
  - 把 packed-prefill 从“按 segment 串行复用 chunk path”推进为“按 group 统一执行 layer 数学主链”。
- `Phase 8C`
  - 补齐 A/B benchmark、profiling harness、阶段 closeout 文档和验证矩阵。

完整的 Phase 8 完成标准是：

- `packed_prefill_group` 不再只是“多个 segment 串行调用已有 chunk helper”。
- packed tokens 能共享一次 group-level `QKV / attention / o_proj / MLP` 主链。
- 运行时提供可切换的 `serial` / `group` packed prefill execution mode，用于 A/B 回归与 benchmark。
- trace / JSON / benchmark / docs 都能证明：
  - 新路径在语义上与旧 baseline 一致；
  - 新路径在工程上已经不再是旧的 segment-serial contract。

## 3. 方案对比

### 方案 A：直接把第 8 阶段定义成“最终 CUDA fused multi-request kernel”

优点：

- 最接近简历里的高性能叙事。
- 从名字上最有冲击力。

缺点：

- 当前工程里的 `paged_attention` 仍是 correctness-first CPU path，`embedding / rmsnorm / rope / dense attention` 也没有完成更深层 device-native 化。
- 如果现在把第 8 阶段直接定义成“最终 fused kernel”，实现风险和表述风险都很高。
- 一旦 correctness 出错，很难区分是 packed metadata、group math path 还是最终 fused kernel 细节导致。

### 方案 B：按 repo-native 路线完成第 8 阶段

优点：

- 与当前工程的 correctness-first 现实状态一致。
- 先让 packed-prefill 真正共享一条 group-level 数学主链，再用 benchmark / profiling harness 形成闭环。
- 为未来更激进的 CUDA fused kernel 留下稳定接口，而不会把阶段定义夸大。

缺点：

- 它不是“终局性能阶段”。
- benchmark 结果更偏工程基线与方向性验证，而不是最终极限吞吐数字。

### 方案 C：先做 benchmark / profiling，再回头改 packed group 主链

优点：

- 结果更快可见。
- 对文档和项目叙事有帮助。

缺点：

- 仍然回避了当前最关键的执行形态缺口。
- 会让 benchmark 继续建立在旧的 `segment-serial` packed path 之上，价值有限。

## 4. 推荐方案

推荐采用 **方案 B**。

这也是本设计默认采用的路线：

- `8B` 解决 packed-prefill 的 group-level 数学主链问题。
- `8C` 解决 benchmark / profiling / closeout 闭环。

这样做的好处是：

- 第 8 阶段的技术边界清楚。
- 工程实现与文档表述一致。
- 后续如果继续做更激进的 CUDA fused kernel，它会自然成为“下一阶段性能深化”，而不是继续挤在第 8 阶段里。

## 5. Phase 8B 设计

### 5.1 目标

`8B` 的目标不是改变 `Scheduler / BatchMetadata / GPUWorker` 的外部 packed group contract，而是把内部执行形态从：

- `packed group`
  - `segment 1 -> ForwardPrefillChunkTokensArgmax(...)`
  - `segment 2 -> ForwardPrefillChunkTokensArgmax(...)`
  - ...

推进为：

- `packed group`
  - `one packed embedding gather`
  - `one packed per-layer math path`
  - `one packed attention primitive per layer`
  - `split outputs back to segment-level ModelStepOutput`

### 5.2 新的数据形状

为了让 attention 和 layer path 能理解 packed group，我建议在 `runtime/attention_metadata.h` 中新增：

```cpp
struct PackedPrefillAttentionMetadata {
  const std::int32_t* query_segment_ids = nullptr;
  const std::int32_t* query_positions = nullptr;
  const std::int32_t* segment_block_tables = nullptr;
  const std::int32_t* segment_block_table_indptr = nullptr;
  std::int32_t packed_token_count = 0;
  std::int32_t num_segments = 0;
};

struct OwnedPackedPrefillAttentionMetadata {
  std::vector<std::int32_t> query_segment_ids;
  std::vector<std::int32_t> query_positions;
  std::vector<std::int32_t> segment_block_tables;
  std::vector<std::int32_t> segment_block_table_indptr;

  PackedPrefillAttentionMetadata view() const;
};
```

这里的语义是：

- `query_segment_ids[i]`
  - packed token `i` 属于哪个 segment
- `query_positions[i]`
  - packed token `i` 在其所属序列中的 absolute position
- `segment_block_tables`
  - 每个 segment 在“当前 chunk token slots 已分配之后”的最终 block table 串接存储
- `segment_block_table_indptr`
  - 标识每个 segment 对应 block table 的切片边界

这样就能在不改外层 packed group contract 的前提下，把 packed query token 和 sequence/block-table 关系显式传入 layer / attention。

### 5.3 新的 attention primitive

在 `include/kernels/launchers.h` 与 `src/kernels/paged_attention.cu` 中新增：

```cpp
void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output);
```

它与 `LaunchPagedAttentionPrefill(...)` 的区别是：

- 旧接口假设一整个 `q` 来自同一个 sequence + 一个 `block_table`
- 新接口允许 `q` 中的每个 packed token 属于不同 segment / sequence

新 primitive 的 correctness-first 语义：

- 对 packed token `i`：
  - 先定位它的 `segment_id`
  - 读出对应的 `block_table`
  - 只累计 `0..query_position[i]` 的 prefix + 当前 chunk K/V
- 不要求这一阶段就做最终版 warp-level / block-level fused CUDA kernel
- 但要求 packed tokens 在同一次 primitive 调用里完成 attention，而不是回退到 segment for-loop

### 5.4 `DecoderLayer` 与 `QwenModel` 的 group path

在 `DecoderLayer` 中新增 packed group 入口，例如：

```cpp
void ForwardPrefillPagedPackedGroup(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const;
```

它做的事情是：

- 对整段 packed tokens 一次性做 `RMSNorm -> QKV -> RoPE`
- 一次性把所有 packed token 的 K/V 写进 paged cache
- 调用 `LaunchPagedAttentionPackedPrefill(...)`
- 一次性做 `o_proj + residual + MLP`

在 `QwenModel` 中新增 group-level helper，例如：

```cpp
std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
    const std::vector<PackedPrefillSegmentExecutionInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream);
```

这个 helper 的职责是：

- 为整个 group 分配所有 token locations
- 生成 `OwnedPackedPrefillAttentionMetadata`
- 一次性执行 packed hidden states 的整条层主链
- 最后按 segment 抽取最后 token hidden，生成每个 segment 对应的 `ModelStepOutput`

### 5.5 `RunPackedPrefillGroup(...)` 的新语义

`ModelRunner::RunPackedPrefillGroup(...)` 将从：

- 逐 segment 调 `ForwardPrefillChunkTokensArgmax(...)`

改成：

- 直接把整个 `group_input` 交给新的 `ForwardPackedPrefillGroupArgmax(...)`

对外 contract 保持不变：

- 仍返回 `PackedPrefillGroupExecutionOutput`
- `segment_outputs` 的顺序和 identity 不变
- `executed_token_count` 统计语义不变

但内部执行语义已经升级为：

- `group-level packed prefill math path`

### 5.6 可观测性与 A/B 切换

为了让 `8C` 的 benchmark / profiling 成立，`8B` 需要补一个 execution-mode 开关。

建议新增：

```cpp
enum class PackedPrefillExecutionMode : std::int32_t {
  kSerialChunkReuse = 0,
  kGroupPrefillMath = 1,
};
```

默认值：

- batch path 默认使用 `kGroupPrefillMath`

同时保留：

- `kSerialChunkReuse`

用途：

- A/B regression
- benchmark 对比
- 问题回退与定位

在 trace / JSON 中新增字段，例如：

- `packed_prefill_execution_backend`
  - `"serial_chunk_reuse"` 或 `"group_prefill_math"`

这样既不会污染现有 `attention_backend` 的含义，又能让测试和 benchmark 直接判断 packed group 实际走了哪条主链。

## 6. Phase 8C 设计

### 6.1 Benchmark harness

新增一个轻量 benchmark 脚本，例如：

- `mytrue_vllm/scripts/benchmark_packed_prefill.py`

它做两组运行：

1. `--packed-prefill-execution-mode serial`
2. `--packed-prefill-execution-mode group`

输入：

- 一组 short/long mixed requests
- 可配置 `max_running_requests`
- 可配置 `max_batch_tokens`
- 可配置 `prefill_chunk_tokens`

输出：

- wall-clock elapsed time
- total generated tokens
- tokens/s
- iteration count
- packed prefill iterations
- packed token count
- execution backend

目标不是承诺简历级最终数字，而是形成 repo 内稳定可复现的 A/B 基线。

### 6.2 Profiling harness

新增一个 profiling 脚本，例如：

- `mytrue_vllm/scripts/profile_phase8_packed_prefill.ps1`

职责：

- 统一 `qwen_infer.exe` 参数
- 提供 `serial` / `group` 两组 mode 的 `nsys profile` 命令模板
- 把输出目录、trace 名称、请求 JSON 固化下来

这一步不要求当前环境必须完成 Nsight 实跑，但要求脚本与 README 指南完整可用。

### 6.3 Closeout 文档

Phase 8 完整收尾后，README / docs / 阶段总结需要明确记录：

- `8A`
  - 真实 chunk path 已成立
- `8B`
  - 真实 packed group math path 已成立
- `8C`
  - benchmark / profiling harness 已补齐

同时准确声明：

- Phase 8 完成并不等于“所有 CUDA kernel 都已经是最终高性能实现”
- 但它已经把 packed prefill 从：
  - control-plane shape
  - runtime group execution
  - real chunk math path
  - real packed group math path
  - A/B benchmark observability

完整串成了一条闭环

## 7. 非目标

完整第 8 阶段明确不做：

- 最终版 warp-specialized / block-specialized CUDA fused kernel 优化
- CUDA Graph
- multi-GPU
- quantization
- Llama 全量支持
- 直接对外承诺简历级极限吞吐数字

这些内容如果后续继续做，应该被定义为新的性能深化阶段，而不是继续塞在第 8 阶段里。

## 8. 验收标准

完整第 8 阶段完成时，应满足：

- `packed group` 不再按 segment 串行跑完整 chunk helper
- `RunPackedPrefillGroup(...)` 默认进入 `group_prefill_math`
- C++ / Python 回归能证明 `serial` 与 `group` 语义一致
- trace / JSON 能显式区分 packed execution backend
- benchmark 脚本能输出 `serial vs group` 的对比结果
- profiling 脚本与 README 指南齐备

## 9. 推荐的实现顺序

推荐按下面顺序推进：

1. 新增 packed prefill metadata / attention primitive
2. 新增 `DecoderLayer / QwenModel` group-level packed path
3. 切换 `RunPackedPrefillGroup(...)` 默认实现
4. 补 execution mode 开关与 trace / JSON
5. 补 benchmark / profiling harness
6. 跑 closeout matrix，写最终 Phase 8 总结

## 10. 结论

第 8 阶段最合理、最诚实的完整收尾方式，不是仓促宣称“最终 fused CUDA kernel 已完成”，而是：

- 先把 packed-prefill 的 group-level 数学主链补齐
- 再把 benchmark / profiling / 文档闭环补齐

这条路线既能真正推进工程，也能让后续更激进的性能阶段建立在稳定、可验证、可回归的基线之上。
