# Phase 10A 设计：Packed Paged Attention Specialized Kernel

> 日期：2026-05-07
> 范围：`mytrue_vllm/`
> 主题：`Phase 10A`

## 1. 当前状态与阶段缺口

截至 `Phase 9A`，`mytrue_vllm` 已经完成了 packed-prefill 的三条可回归执行路径：

- `serial_chunk_reuse`
- `group_prefill_math`
- `group_cuda_baseline`

其中，`group_cuda_baseline` 已经把以下关键能力串起来：

- `PagedKVCache` 可以暴露 device mirror，供 CUDA packed-prefill 路径读取 paged KV
- `embedding`、`rmsnorm`、`rope`、`packed paged attention` 已具备 CUDA baseline path
- runtime / CLI / trace / benchmark 已经能够显式区分 `serial|group|cuda` 三条 packed-prefill 路径
- `device_bytes_h2d`、`device_bytes_d2h`、`device_transfer_bytes_are_lower_bounds` 已经进入 trace 和 benchmark 语义

这意味着当前工程已经具备了一个真实可运行、可回归、可观测的 device-backed packed-prefill baseline。

但 `Phase 9A` 仍然只是 baseline deepening，而不是最终的高性能 kernel 阶段。当前最清晰的主缺口是：

- `LaunchPagedAttentionPackedPrefill(...)` 的 CUDA 路径仍然是 correctness-first baseline
- baseline kernel 对每个 `(packed_token, attention_head)` 基本采用单线程串行扫完整个 KV prefix 的方式执行
- 同一个 query head 会重复执行两遍完整前缀遍历，一遍求 `max_score`，一遍做 `softmax + V accumulate`
- packed-prefill 已经进入了 device-backed 阶段，但最热的 attention kernel 仍未进入真正的 performance-specialized 阶段

因此，`Phase 10A` 的本质不是扩展更多功能面，而是把 packed-prefill 的最热热点，从“已经上 GPU 的 baseline 内核”继续推进到“专门为当前 packed paged attention 场景设计的优化内核”。

## 2. 阶段目标

`Phase 10A` 的目标是：

- 在不改变顶层 packed-prefill 三路径语义的前提下
- 仅针对 `group_cuda_baseline` 内部的 `packed paged attention` 热路径
- 引入一版可切换、可回归、可观测的 specialized CUDA kernel

完成后，我们可以诚实地描述当前工程已进入：

- `device-backed baseline` 之后的
- `packed attention kernel specialization` 阶段

而不能把它描述成：

- 最终版整层 fused kernel 已完成
- 全链路极限性能优化已完成
- 简历中的最终吞吐数字已经复现

## 3. 方案对比

### 方案 A：只聚焦 packed paged attention specialized kernel

优点：

- 直接命中当前最热、最值得优化的热点
- 与 `Phase 9A` 已有 `group_cuda_baseline` 自然衔接
- 风险边界清晰，正确性问题可局限在单一 kernel 范围内
- 现有 runtime / CLI / trace / benchmark 可以最大程度复用

缺点：

- 不是整层 fused 方案
- 不能一次性解决 `RMSNorm / RoPE / QKV / OProj / MLP` 的 launch 和 memory traffic 问题

### 方案 B：把 `RoPE + QKV launch coordination + packed attention` 一起纳入首阶段

优点：

- 能比单 kernel 更进一步减少中间 launch 和部分中间张量开销
- 更接近“半融合”的性能叙事

缺点：

- 风险明显升高
- 一旦输出不对，问题来源会横跨 layout、RoPE、linear 链路与 attention kernel
- 会把 `Phase 10A` 从“热点专攻”拉成“子链路重构”

### 方案 C：直接做整层 fused 设计

优点：

- 最接近最终高性能叙事
- 理论性能上限最高

缺点：

- 与当前 repo 的真实成熟度不匹配
- 当前工程尚未完成全链路 FP16、CUDA Graph、multi-GPU、Llama 扩展等配套基础
- correctness、可回归性、调试成本与阶段风险都过高

## 4. 推荐方案

推荐采用 **方案 A**。

原因很明确：当前工程和最初项目描述之间，最大的技术缺口已经不再是“是否有 packed-prefill 语义”或“是否有 device-backed 路径”，而是：

**最热的 packed paged attention CUDA kernel 仍停留在 baseline 阶段。**

先把这个热点做深，有三个直接收益：

- 性能风险集中在单一热点，便于定位与回退
- 现有 `group_cuda_baseline` 路径仍可作为稳定外层 contract，不必重做 runtime
- 后续如要继续进入更激进的 `Phase 10B/11`，可以把整层融合建立在已经被验证过的 specialized attention kernel 之上

## 5. 阶段边界

### 5.1 Phase 10A 明确包含

- `LaunchPagedAttentionPackedPrefill(...)` 的 specialized CUDA kernel 设计与实现
- 在 `group_cuda_baseline` 内部新增 baseline / specialized 的 kernel 选择机制
- packed attention specialized kernel 的 trace、benchmark、integration 回归可观测性
- 形状约束、fallback 语义与强制启用语义

### 5.2 Phase 10A 明确不包含

- 新增第四条顶层 packed-prefill execution backend
- 整层 fused kernel
- `RMSNorm + RoPE + QKV + attention + OProj` 一体融合
- 全链路 FP16 深化
- CUDA Graph
- Llama 兼容扩展
- quantization
- multi-GPU
- 简历中最终吞吐数字复现

## 6. 架构设计

### 6.1 顶层 execution mode 保持不变

顶层 packed-prefill execution mode 继续保持：

- `serial_chunk_reuse`
- `group_prefill_math`
- `group_cuda_baseline`

`Phase 10A` 不引入新的顶层 execution backend。这样做的原因是：

- 现有 CLI 参数、trace 字段、integration 测试和 benchmark harness 已经围绕这三条路径建立
- `Phase 10A` 的变化本质上是 `group_cuda_baseline` 内部的 kernel specialization，而不是新的 runtime orchestration

### 6.2 在 CUDA 路径内部新增 kernel mode

建议为 `group_cuda_baseline` 增加更细粒度的 kernel mode，例如：

```cpp
enum class PackedPrefillCudaKernelMode : std::int32_t {
  kBaseline = 0,
  kAuto = 1,
  kSpecialized = 2,
};
```

语义如下：

- `kBaseline`
  - 强制使用当前 `Phase 9A` 的 packed attention CUDA baseline kernel
- `kAuto`
  - 满足 specialized kernel 约束时走 specialized，否则显式回退到 baseline
- `kSpecialized`
  - 强制要求命中 specialized kernel；不满足条件时直接报错，不允许静默回退

这样可以同时满足三类需求：

- correctness regression
- 性能 profiling
- 失败可解释、行为可重现的性能实验

### 6.3 调度与 dispatch 边界

`ModelRunner`、`GPUWorker`、`LLMEngine` 继续只感知：

- `group_cuda_baseline` 这条外部 device-backed 路径

不把 specialized kernel 的细节扩散到 runtime 上层。具体 dispatch 建议封装在：

- `LaunchPagedAttentionPackedPrefill(...)`
- 或其内部新增的 helper / dispatcher

这样可以保持阶段边界清晰：

- runtime 负责“是否走 cuda packed-prefill”
- kernel dispatcher 负责“在 cuda packed-prefill 中走 baseline 还是 specialized”

## 7. Specialized Kernel 设计

### 7.1 当前 baseline 的问题

当前 packed-prefill baseline kernel 的主要问题是：

- 每个 `(packed_token, attention_head)` 基本只使用单线程
- 单线程同时负责完整 `QK` 点积、求最大值、softmax 累加与 `V` 加权累加
- 同一个 prefix 需要被遍历两次
- 并行度不足，且 memory reuse 很弱

这类实现适合作为 correctness-first baseline，但已经不适合作为下一阶段性能主路径。

### 7.2 Specialized Kernel 的首版目标

首版 specialized kernel 目标不是一步做到最终 warp-specialized 极限实现，而是做到以下几点：

- 每个 `(packed_token, attention_head)` 由一个协作线程块共同完成
- 线程在 `head_dim` 与 `KV token traversal` 两个维度上分工
- `q` 向量尽量只加载一次，并进入寄存器或共享内存
- 尽量按 paged physical block 顺序读取 `k/v`
- 使用 online softmax 形式，避免 baseline 中两次完整扫 KV prefix

### 7.3 推荐执行形态

推荐首版 specialized kernel 采用：

- grid 维度覆盖 `packed_token_idx` 与 `attention_head`
- block 内线程协作完成：
  - `QK` 点积
  - block / warp reduction
  - online max / sum 更新
  - 对 `V` 的加权累加

换句话说，首版设计重点是：

- 从“单线程串行 attention”
- 推进到“块级协作 attention”

而不是在 `Phase 10A` 就同时吃掉：

- 跨层融合
- 跨算子融合
- 复杂 pipeline 化

### 7.4 形状约束

为了让 specialized kernel 保持可控，首版必须明确约束适用范围。建议至少包括：

- 当前 `group_cuda_baseline` 路径
- 当前已支持的 CUDA dtype 路径
- 当前 paged KV device mirror 已启用
- `num_attention_heads % num_key_value_heads == 0`
- `head_dim` 满足首版向量化或块级 reduction 的实现约束

这些约束不应藏在代码里，而应成为显式的 dispatch 条件与 trace 结果。

## 8. 数据与接口设计

### 8.1 保持外部 API 稳定

`LaunchPagedAttentionPackedPrefill(...)` 的外部函数签名建议尽量保持不变：

```cpp
void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output);
```

这样可以保证：

- `DecoderLayer`
- `QwenModel`
- `ModelRunner`

不需要因为 `Phase 10A` 改动太多外层接口。

真正的新增控制项更适合放在：

- runtime config
- kernel dispatch config
- 或 thread-local / context-like launch option

而不是直接污染当前已有的 attention launch API。

### 8.2 Packed metadata 继续复用现有结构

`Phase 10A` 不重新设计 packed attention metadata。继续复用已有：

- `query_segment_ids`
- `query_positions`
- `segment_block_tables`
- `segment_block_table_indptr`

原因是：

- 当前 metadata 结构已经足以表达 packed token 到 segment/block-table 的映射
- `Phase 10A` 的目标是优化计算热点，而不是再次变更控制面 contract

如果 specialized kernel 需要 device-side staging 或更紧凑布局，也应尽量作为：

- 内部 staged / transformed view

而不是对外 contract 改写。

## 9. 可观测性与回退设计

### 9.1 新增观测字段

建议在 batch trace / benchmark summary 中新增：

- `packed_prefill_cuda_kernel_variant`
  - `baseline`
  - `specialized`
  - `baseline_fallback`
- `packed_prefill_cuda_kernel_fallback_reason`
  - 例如 `unsupported_head_dim`
  - `dtype_not_supported`
  - `device_mirror_disabled`
  - `metadata_not_device_ready`

这样我们后续看 benchmark 时，就能区分：

- 只是走了 `group_cuda_baseline`
- 还是确实命中了 `specialized kernel`

### 9.2 Fallback 原则

fallback 语义必须清晰：

- `kBaseline`
  - 永远不尝试 specialized
- `kAuto`
  - 允许回退，但必须留下明确的 fallback reason
- `kSpecialized`
  - 不满足条件就报错，不能静默回退

这样做的原因是：

- 性能实验不能是黑箱
- benchmark / profiling 阶段最怕“看起来在测优化路径，实际上默默退回 baseline”

## 10. 错误处理

`Phase 10A` 需要显式化以下错误，而不是静默吞掉：

- 请求 `specialized`，但当前 build / device / metadata 条件不满足
- 请求 `specialized`，但 `head_dim` 不在当前实现支持范围内
- 请求 `specialized`，但 paged KV device mirror 未启用
- `q / key_cache / value_cache / output` 的 dtype、shape、device 不匹配
- packed metadata 不合法，导致 specialized kernel 无法可靠遍历 block table

错误处理原则是：

- correctness 错误立即报错
- auto 模式下的 capability 不满足可回退
- specialized 强制模式下的 capability 不满足必须失败

## 11. 测试与验收

### 11.1 单元回归

至少覆盖以下场景：

- 单 segment packed-prefill
- 多 segment packed-prefill
- block boundary 跨越
- 不同 query_position 分布
- 不同 block table 长度
- baseline 与 specialized 的输出一致性

### 11.2 集成回归

继续复用现有 `group_cuda_baseline` integration harness，仅新增 kernel mode 维度验证：

- `cuda + baseline`
- `cuda + auto`
- `cuda + specialized`

重点验证：

- trace 是否正确记录 kernel variant
- auto 模式下 fallback 是否可解释
- specialized 模式是否真的命中优化 kernel

### 11.3 性能验收

`Phase 10A` 的性能验收不追求最终简历数字，而追求：

- 在相同 workload 下，`specialized` 相比 `cuda baseline` 出现稳定热点耗时下降
- benchmark / profile 能稳定区分新旧 kernel 的执行形态
- 当前 packed-prefill 热点从 baseline attention 进入 specialized attention 阶段

换句话说，验收口径是：

- 证明“热点 kernel 被成功替换且收益可观测”
- 而不是现在就证明“整个项目最终吞吐目标已经完成”

## 12. 推荐实现顺序

建议按以下顺序推进：

1. 为 `group_cuda_baseline` 新增 `packed_prefill_cuda_kernel_mode`
2. 为 trace / benchmark 增补 `packed_prefill_cuda_kernel_variant` 与 `fallback_reason`
3. 在 `LaunchPagedAttentionPackedPrefill(...)` 内保留 baseline dispatcher
4. 实现首版 specialized packed attention kernel
5. 建立 baseline / auto / specialized 的单元对齐回归
6. 建立 integration 与 benchmark 的模式对比
7. 根据 profiler 结果决定是否进入下一阶段更深性能优化

## 13. 结论

`Phase 10A` 最合理的定义，不是“直接宣称最终 fused kernel 完成”，而是：

- 保持现有 packed-prefill 顶层三路径稳定
- 在 `group_cuda_baseline` 内部，把 packed paged attention 热点从 baseline 推进到 specialized kernel
- 让下一阶段性能工作建立在一个真实可回归、可观测、可强制启用的 attention specialization 基础上

如果 `Phase 10A` 做扎实，后续无论继续推进：

- 更深的 kernel specialization
- 半融合链路
- 整层 fused
- 全链路 FP16

都会比现在直接激进扩面更稳，也更接近你最初项目描述里的“高性能 CUDA 推理框架”。
