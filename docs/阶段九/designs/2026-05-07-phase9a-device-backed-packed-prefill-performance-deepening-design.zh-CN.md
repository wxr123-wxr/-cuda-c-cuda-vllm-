# Phase 9A 设计：Device-Backed Packed Prefill Performance Deepening

> 日期：2026-05-07
> 范围：`mytrue_vllm/`
> 主题：`Phase 9A`

## 1. 当前状态与核心差距

截至 Phase 8，`mytrue_vllm` 已经完成了以下几件关键工作：

- `PagedKVCache`、`continuous batching`、`chunked prefill`、`token packing`、`packed-prefill group execution` 已经贯通。
- `packed-prefill` 已经具备 `serial_chunk_reuse` 与 `group_prefill_math` 两条可回归执行路径。
- 调度、trace、JSON、benchmark harness、profiling harness 与阶段文档已经形成闭环。

但当前实现距离“高性能 CUDA 推理框架”的目标仍有一条非常清晰的主缺口：**packed-prefill 的主计算链路仍然是 host-side correctness-first 形态，而不是 device-backed CUDA baseline 形态。**

具体表现为：

- `LaunchPagedAttentionPackedPrefill(...)` 目前只支持 `float32 + CPU tensor`。
- `LaunchEmbeddingGather(...)`、`LaunchRmsNorm(...)`、`LaunchRoPE(...)`、`LaunchDenseAttention*` 仍然只支持 `CPU tensor`。
- `DecoderLayer::ForwardPrefillPagedPackedGroup(...)` 虽然已经按 group 执行数学主链，但中间张量仍以 `std::vector<float>` 驱动。
- `RunLinearHost(...)` 虽然调用了 cuBLAS GEMM，但每次仍然执行显式 `Host -> Device -> GEMM -> Device -> Host` 往返。
- `PagedKVCache` 的 K/V pool 仍然是 host resident pool，attention 读取与写入还没有真正进入 device 常驻路径。

这意味着当前工程已经解决了“控制面”和“执行语义”的问题，但还没有真正解决“计算热路径留在 GPU 上”的问题。

## 2. 本阶段目标

Phase 9A 的目标不是一步到位做出最终版 fused kernel，而是把当前 `packed-prefill group` 主路径推进到一个**可验证、可回归、可继续深化**的 device-backed 性能基线：

- 为 packed-prefill 引入一条新的 `group_cuda_baseline` 执行后端。
- 让 packed-prefill 的主中间张量尽量停留在 device，而不是层层往返 host。
- 为 `Embedding / RMSNorm / RoPE / Packed Paged Attention` 提供最小可用 CUDA 路径。
- 为 `PagedKVCache` 引入 device mirror 或等价的 device-visible K/V pool。
- 保留现有 host 路径作为回归基线，确保所有新路径都可以 A/B 对照。

这一阶段的完成标准是：我们可以诚实地说“packed-prefill 已经进入 device-backed CUDA baseline 阶段”，但不能把它描述成“最终版高性能 fused kernel 已完成”。

## 3. 方案对比

### 方案 A：直接做最终 fused kernel

优点：

- 最接近简历叙事中的“高性能 CUDA 内核”表达。
- 如果一次成功，性能提升空间最大。

缺点：

- 当前 repo 的 kernel、tensor、KV cache、metadata 还没有准备好直接承接终态 fused 设计。
- 一旦 correctness 出错，难以区分问题来自 packed metadata、device KV、kernel 边界还是调度交互。
- 风险过高，会把当前工程从“可控推进”变成“高耦合重写”。

### 方案 B：先做 device-backed baseline，再进入更深性能阶段

优点：

- 与当前 repo 的真实状态连续。
- 可以逐步吃掉 `host/device` 往返成本，同时保留可验证性。
- 为后续 fused kernel、FP16 深化、CUDA Graph 留下稳定落脚点。

缺点：

- 不是终局性能方案。
- 会出现一段“同时维护 host baseline 与 cuda baseline”的过渡期。

### 方案 C：先做 Llama 兼容，再回头做性能

优点：

- 更接近“兼容 Llama 与 Qwen”的项目叙事。
- 业务面表述更完整。

缺点：

- 无法缩小当前与“高性能 CUDA 推理框架”之间的最大技术差距。
- 会把有限精力先投入模型适配，而不是热路径性能。

## 4. 推荐方案

推荐采用 **方案 B**。

原因很明确：当前工程最远离目标描述的部分，不是调度，也不是 token packing，而是**热路径仍然没有形成 device-backed CUDA baseline**。如果不先解决这个问题，后续无论补 Llama 兼容还是扩 benchmark 结果，都会建立在“主计算仍然大量回到 CPU”的基础上，技术叙事会发虚。

因此，Phase 9A 应当聚焦一个单一主问题：

**把 packed-prefill 从 host-side group math path 推进到 device-backed group cuda baseline path。**

## 5. 阶段边界

Phase 9A 明确包含：

- `packed-prefill` 新执行模式：`group_cuda_baseline`
- device tensor/view 辅助能力
- device-backed `EmbeddingGather`
- device-backed `RMSNorm`
- device-backed `RoPE`
- device-backed `Packed Paged Attention`
- device-visible `PagedKVCache` 访问能力
- packed-prefill group 的 device 常驻中间张量主链
- A/B/C 三路径回归与 benchmark 扩展

Phase 9A 明确不包含：

- 最终版 warp-specialized / block-specialized fused attention kernel
- 全链路 FP16 kernel 化
- CUDA Graph
- multi-GPU
- quantization
- 服务化封装
- Llama 全量兼容
- 简历中的最终吞吐数字复现

## 6. 架构设计

### 6.1 执行模式扩展

现有执行模式：

- `serial_chunk_reuse`
- `group_prefill_math`

新增执行模式：

- `group_cuda_baseline`

语义如下：

- `serial_chunk_reuse`
  - 旧基线。按 segment 复用已有 chunk path。
- `group_prefill_math`
  - 现有基线。按 group 走统一数学主链，但核心张量仍然是 host resident。
- `group_cuda_baseline`
  - 新路径。按 group 走统一数学主链，并尽量让中间张量与 attention 数据访问停留在 device。

默认值建议继续保持：

- 在没有明确切换前，默认仍使用已验证稳定的 `group_prefill_math`。

原因是：Phase 9A 是性能深化阶段，不应该在刚引入新 CUDA baseline 的同时立刻把默认路径切到新实现。先把它做成可切换、可验证、可回退，等后续稳定后再考虑变更默认值。

### 6.2 Device Tensor 能力

当前 `TensorView` 已支持 `DeviceType::kCUDA`，但多数 kernel 只实现了 CPU 路径。因此本阶段需要补一组最小 device-tensor helper，用于：

- 构造 device tensor view
- 统一 shape / stride 检查
- 在需要时安全封装 host/device 拷贝
- 为 kernel 提供一致的入口而不是在模型层散落裸 `cudaMemcpy`

这里不追求引入完整 tensor runtime，只做当前 packed-prefill 所需的薄层能力。

### 6.3 Device-Backed Packed Prefill Kernel 子集

本阶段优先补齐下面四个 kernel 的 CUDA 路径：

- `LaunchEmbeddingGather(...)`
- `LaunchRmsNorm(...)`
- `LaunchRoPE(...)`
- `LaunchPagedAttentionPackedPrefill(...)`

设计原则：

- kernel 先追求 correctness + device residency，不追求一开始就做到最终极性能。
- API 尽量保持不变，让 CPU 与 CUDA 路径共用同一接口。
- CPU 路径继续保留，用于回归与定位。

其中 `LaunchPagedAttentionPackedPrefill(...)` 是本阶段的核心：

- 输入仍然使用既有 `PackedPrefillAttentionMetadata`
- 允许 packed token 来自不同 segment / sequence
- 从 device-visible KV pool 读取 K/V
- 输出 device-side `attn_context`

这一步完成后，packed attention 才算真正开始脱离 CPU-only 约束。

### 6.4 Device-Visible Paged KV Cache

当前 `PagedKVCache` 的 `key_pool / value_pool` 是 host vector。要让 attention 真正跑在 device 上，至少需要以下两种设计中的一种：

1. host pool + device mirror
2. device primary pool + host inspection mirror

本阶段推荐先采用 **host pool + device mirror**：

- 对现有测试与调试干扰最小
- 仍然保留现有 host inspection 能力
- 更适合渐进式把读路径迁到 device

设计要求：

- 每层 K/V pool 需要对应 device buffer
- `WriteToken(...)` 需要具备同步到 device mirror 的能力
- attention 读路径在 `group_cuda_baseline` 下优先使用 device mirror
- 现有 host-only 路径不受影响

### 6.5 Packed Group 的 Device 主链

`QwenModel::ForwardPackedPrefillGroupArgmax(...)` 与 `DecoderLayer::ForwardPrefillPagedPackedGroup(...)` 需要新增一条 device-backed 变体，其核心思想是：

1. packed token embedding gather 到 device hidden states
2. 每层执行：
   - RMSNorm on device
   - Q/K/V GEMM on device
   - RoPE on device
   - K/V 写入 paged cache 的 device-visible pool
   - packed paged attention on device
   - O projection on device
   - residual on device
   - MLP on device
3. 最终只在需要生成 `ModelStepOutput` 时，把最后 token 所需的最小结果拉回 host

这里的关键不是“一次消灭所有 host 操作”，而是让**大张量主链**留在 device，避免每个子算子之间都把完整 hidden states 往返到 host。

### 6.6 观测与回退

为了避免把新路径做成黑盒，本阶段需要把以下观测补进 trace / JSON / benchmark：

- `packed_prefill_execution_backend`
- `packed_prefill_device_path_enabled`
- `kv_cache_device_mirror_used`
- `device_bytes_h2d`
- `device_bytes_d2h`

这些字段不要求成为最终永久 API，但至少在性能深化阶段应可用于回答：

- 当前究竟走的是哪条 packed path
- 当前是不是还在大规模 host/device 往返
- 新路径是否真的减少了回传字节

## 7. 数据流

`group_cuda_baseline` 的目标数据流如下：

1. Scheduler / GPUWorker 产出 packed-prefill group
2. ModelRunner 根据 execution mode 进入 `group_cuda_baseline`
3. QwenModel 在 device 上完成 packed embedding
4. Decoder layers 在 device 上完成 packed prefill 主链
5. K/V 同步进入 device-visible paged cache
6. packed paged attention 直接读取 device KV
7. 最终只回传 segment 最后 token 所需输出到 host，生成 `ModelStepOutput`

对比当前路径，Phase 9A 的本质变化是：

- 当前：每个阶段都在 host 上重建/接收大张量
- 新路径：只在入口与出口保留必要 host 交互，中间主链尽量 device 常驻

## 8. 错误处理

Phase 9A 必须把以下错误显式化，而不能静默 fallback：

- execution mode 请求 `group_cuda_baseline`，但 device mirror 未初始化
- kernel 收到 CPU / CUDA tensor 与 metadata 设备类型不一致
- packed token 数、segment indptr、block table 长度不一致
- K/V 写入 host pool 成功但 device mirror 同步失败
- benchmark 请求 `group_cuda_baseline`，但当前构建未包含所需 CUDA 路径

原因是：在性能阶段，静默回退会让 benchmark 与 profiling 结果失真，进而破坏整个阶段的判断基础。

## 9. 测试与验收

Phase 9A 的测试分三层：

### 9.1 单元回归

- 各 kernel 的 CPU/CUDA 输出一致性
- `group_prefill_math` 与 `group_cuda_baseline` 的输出一致性
- packed metadata 与 KV device mirror 状态一致性

### 9.2 集成回归

- mixed requests 下 `serial / group(host) / group(cuda)` 三路径生成结果一致
- trace 能正确记录 execution backend 与 device path 观测字段
- existing continuous batching / packed prefill integration 不回退

### 9.3 性能验收

不要求达到最终简历数字，但至少要满足：

- `group_cuda_baseline` 相比 `group_prefill_math` 明显减少 `D2H/H2D` 大张量往返
- benchmark harness 能稳定输出 `serial / group(host) / group(cuda)` 三路比较
- profiling harness 能区分新旧路径的 kernel / memcpy 结构差异

## 10. 推荐实现顺序

推荐按下面顺序推进：

1. 扩 execution mode 与 trace 观测字段，但先不切默认值
2. 为 `PagedKVCache` 增加 device mirror
3. 补 `EmbeddingGather / RMSNorm / RoPE` 的 CUDA 路径
4. 补 `LaunchPagedAttentionPackedPrefill(...)` 的 CUDA 路径
5. 为 `DecoderLayer / QwenModel` 增加 packed group device 主链
6. 跑三路径一致性回归
7. 扩 benchmark / profiling harness
8. 写阶段总结并评估是否进入 Phase 9B

## 11. 结论

Phase 9A 最合理的定义，不是“直接宣称最终高性能 CUDA 内核阶段完成”，而是：

- 把 packed-prefill 从“控制面已完整、执行语义已贯通”推进到“主计算链开始 device-backed”
- 保留现有 host 路径作为回归基线
- 为后续更激进的 fused kernel、FP16 深化、Llama 扩展建立稳定地基

如果 Phase 9A 做扎实，后续每一步性能深化都会更可验证、更可解释，也更接近你最初那段项目描述里的“高性能 CUDA 推理框架”。
