# Phase 11B 设计：Decode CUDA Graph 主线

阶段文档命名日：2026-05-08

适用范围：`mytrue_vllm/`

阶段主题：在保持 `Phase 11A` 的 `Qwen + Llama` 兼容主线、`paged attention`、`chunked prefill`、`packed-prefill` 与现有 batch trace 语义不回退的前提下，只为 `GPUWorker` 的 `decode-only batch iteration` 引入 `CUDA Graph` capture / replay，优先解决高并发 decode 场景里的 launch-bound 开销。

## 1. 当前状态与核心瓶颈

截至 `Phase 11A`，工程已经具备：

- `Qwen + Llama` 的最小 decoder-only 兼容主线
- `GPUWorker -> ModelRunner -> CausalLMModel` 的统一运行时入口
- `PagedKVCache`、`chunked prefill`、`continuous batching`
- `packed-prefill` 的 `serial|group|cuda` 三条执行路径
- 完整的 batch trace、metadata trace、focused regression tests

但当前 decode 热路径依然存在三个明显瓶颈：

### 1.1 `GPUWorker` 的 decode 迭代仍是 host-driven 串行调度

`GPUWorker::ExecuteIteration(...)` 当前会：

1. 先把 decode metadata 从 host staged 到 device
2. 再通过 `MaterializeStagedDecodeMetadata(...)` 把 device metadata 拷回 host
3. 然后在 host 侧逐条循环调用 `ModelRunner::RunDecodeStep(...)`

这意味着 decode iteration 虽然已经有了 batch 级调度语义，但真正的模型执行仍然是 host 逐条发射。

### 1.2 `ForwardDecodeArgmax(...)` 不是 graph-ready

当前 `DecoderOnlyModelBase::ForwardDecodeArgmax(...)` 的 decode 路径混合了：

- host `std::vector<float>` 临时张量
- 多次 `cudaMemcpyAsync`
- `RunLinearHost(...)` 内部的 `cudaStreamSynchronize`
- host 侧 `RoPE`、`RMSNorm`、激活和 residual 组织

这说明当前 decode 子链虽然已经有部分 CUDA 基线能力，但并不是一条可以直接做稳定 graph capture 的纯 device-resident 子链。

### 1.3 现有 decode metadata staging 路径和 graph 目标相反

`ExecutionMetadataArena` 已经能把 decode metadata staged 到 device，但 `GPUWorker` 随后又调用 `MaterializeStagedDecodeMetadata(...)` 做 D2H 物化和同步。这条路径对 correctness 没问题，但和 `CUDA Graph` 的目标相反：

- graph 希望复用稳定地址
- graph 希望减少 launch 和小块 memcpy 调度
- graph 不希望在热路径里做额外的 D2H 物化

因此，`Phase 11B` 的重点不是“把现有 decode 直接 capture 一下”，而是先把 decode hot path 收敛成一条 graph-friendly 的 batch subchain，再在 `GPUWorker` 这一层做 graph cache 与 replay。

## 2. 为什么这一阶段只做 decode CUDA Graph

当前有三种看起来可行、但优先级不同的方向：

- decode + prefill 一起做 graph
- 只做 decode graph
- 只搭 graph 基础设施，不真正启用 replay

推荐只做 `decode CUDA Graph`，原因如下：

### 2.1 decode 更接近项目的性能痛点

你的项目描述里最关键的系统级性能问题是高并发 decode 下的 launch-bound 和 CPU-GPU 控制流碎片。`GPUWorker` 的 decode-only batch iteration 恰好是最贴近这个问题的位置。

### 2.2 prefill 的 shape 更不稳定

prefill、chunked prefill、packed-prefill 都会让：

- token 数变化更大
- metadata 形状更不稳定
- 路径分支更多

如果在 `Phase 11B` 同时把 prefill 带进来，graph key、缓存命中条件、fallback 语义会明显复杂化，风险和返工概率都更高。

### 2.3 当前工程已经为 decode-only graph 提供了更好的结构基础

`GPUWorker` 已经把 decode entries、sequence ids、predicted metadata、paged KV 状态汇总成了稳定的 batch 入口；`Phase 11A` 之后，`ModelRunner` 和模型族接口也不再是 `Qwen-only`。这使得 decode-only graph 已经具备清晰的接入点。

## 3. 方案对比

### 3.1 方案 A：在 `GPUWorker` 外层做 iteration-level decode graph

做法：

- graph 的接入点放在 `GPUWorker::ExecuteIteration(...)`
- 只处理 `decode-only` iteration
- graph key 绑定 batch decode shape
- graph capture / replay 复用稳定的 input/output/device buffer 地址

优点：

- 和连续批处理主线最一致
- 直接优化高并发 batch decode 的真实热路径
- graph 命中条件可以直接利用 `BatchExecutionContext`
- 后续 telemetry、benchmark、Nsight profiling 都更容易落在真正的 iteration 语义上

缺点：

- 需要处理 graph cache、shape key、stable address、fallback reason
- 需要引入 graph-ready 的 decode device subchain

这是推荐方案。

### 3.2 方案 B：在 `ModelRunner` 内层做单条 decode graph

做法：

- 把 graph capture 放在 `ModelRunner::RunDecodeStep(...)`
- 每个 request 的 decode step 自己尝试 graph 化

优点：

- 表面上改动面更小

缺点：

- 看不到 batch iteration 的完整 shape
- 很难表达 cache key 和命中语义
- 最终大概率还要再往 `GPUWorker` 提一层

不推荐作为当前阶段主方案。

### 3.3 方案 C：先搭基础设施，不在本阶段真正启用 replay

做法：

- 只引入 `cuda_graph_runner` 骨架
- 暂不接入真实运行时

优点：

- 风险最低

缺点：

- 缺少真实收益闭环
- 无法证明 graph 设计真的适配当前 decode 路径

不推荐作为当前阶段主方案。

## 4. Phase 11B 目标

`Phase 11B` 的目标是完成以下可验证结果：

- 在 `GPUWorker` 中引入一个只服务于 `decode-only batch iteration` 的 `CUDA Graph` 运行器
- 对稳定 decode shape 实现 `capture -> cache -> replay`
- 为当前 decode 链路补一条 graph-ready 的 device subchain，避免 host vector 和中途同步进入 captured region
- 保持 `Qwen + Llama` 共用同一条 graph 主线，而不是为某个模型族单独分叉
- 在 batch trace 中暴露 graph 相关 telemetry，能够区分 `未启用 / 命中 / 未命中 / fallback`
- 在 focused tests 中证明 graph 开启前后结果一致，且 decode metadata trace 语义不回退

## 5. 非目标

`Phase 11B` 明确不包含：

- prefill / chunked prefill / packed-prefill 的 graph capture
- 单请求 CLI-only graph 优化
- 全新的 fused decode kernel
- quantization
- multi-GPU
- 全量 end-to-end 吞吐数据复刻
- “任意 shape 都强行 graph 化”的激进策略

这一阶段只解决一件事：把 `decode-only batch iteration` 变成一个有明确边界、可复用、可回退、可观测的 `CUDA Graph` 执行路径。

## 6. 推荐设计

### 6.1 总体结构

推荐引入三个层次的改动：

1. `GPUWorker` 层：识别 graph 适用的 decode-only iteration，并调度 graph runner
2. `runtime/cuda_graph_runner` 层：管理 graph key、capture、cache、replay、fallback telemetry
3. `model` 层：新增 graph-ready decode device subchain，供 graph capture 复用

整体原则是：

- graph 的“策略和缓存”留在 `runtime`
- graph 的“数学执行”仍然留在共享的 decoder-only 模型栈
- prefill 和 packed-prefill 路径完全保持原状

### 6.2 graph 只接在 `GPUWorker::ExecuteIteration(...)` 的 decode-only 分支

graph path 只在以下条件全部满足时启用：

- `context.decode_entries` 非空
- `context.prefill_entries` 为空
- `context.packed_prefill_groups` 为空
- 当前 `KVCacheBackend` 为 `paged`
- `ModelRunner` 所持模型支持 graph-ready decode path
- `decode cuda graph mode != off`

任何一个条件不满足，都直接走现有 eager 路径，不做 capture。

这条边界有两个目的：

- 避免把 prefill 和 decode 混合迭代的复杂性带进 `Phase 11B`
- 让 graph 命中条件与 “高并发 decode 稳定形状” 保持一致

### 6.3 graph path 不再走 “stage 到 device 再 D2H materialize 回 host” 的 decode metadata 路线

当前 eager path 的 decode metadata 流程是：

- `BatchExecutionContext.decode_host`
- `ExecutionMetadataArena::Stage(...)`
- `MaterializeStagedDecodeMetadata(...)`
- host 侧逐条构造 `DecodeAttentionMetadata`

`Phase 11B` 推荐对 graph path 单独走一条更短的路线：

- 直接从 `BatchExecutionContext` 读取 host 侧 decode shape 与数据
- 写入 graph runner 自己维护的 pinned host staging buffers
- 在 captured graph 中把这些 pinned host buffers H2D 拷贝到稳定 device buffers
- 用这些稳定 device buffers 驱动 decode graph-ready model path

这样做的结果是：

- 现有 eager path 不用改语义
- graph path 避开了多余的 D2H materialization
- input 地址和 output 地址可以稳定复用

### 6.4 graph key 只绑定“形状”，不绑定“内容”

`DecodeGraphKey` 推荐至少包含：

- `decode_batch_size`
- `decode_host.block_table_indptr`
- `decode_host.block_tables.size()`

必要时可以再显式带上：

- `ModelFamily`
- `num_hidden_layers`
- `hidden_size`

但因为一个 `GPUWorker` 生命周期内通常只服务一个已加载模型，这些静态模型属性可以不作为高频动态 key 的主体。

关键原则是：

- `token_id` 不进 key
- `query_position` 不进 key
- `kv_seq_len` 不进 key
- `sequence_id` 不进 key
- `physical block id` 的具体值不进 key

也就是说，graph 复用的条件不是“这一步和上一步完全相同”，而是“这一步和之前某个 graph 的 decode 形状相同”。对当前工程来说，真正决定 launch 结构稳定性的不是 token 内容，而是：

- batch 里有多少条 decode request
- 每条 request 当前对应多少 logical blocks
- 因而 block table 的 indptr 结构是否一致

### 6.5 graph cache 用 exact-shape 复用，不做模糊匹配

`Phase 11B` 不做“近似 shape 命中”。推荐使用 exact-shape cache：

- `block_table_indptr` 完全一致才算命中
- 否则就 miss

这样做的好处是：

- 设计简单
- fallback 语义清晰
- 便于验证 correctness

图缓存可以用一个小容量 LRU，例如 `8` 或 `16` 个 graph exec。这个容量已经足够覆盖常见的 decode batch 形状变化，又不会把当前阶段的缓存策略搞复杂。

### 6.6 graph 捕获采用 “warmup eager 一次，再 capture” 的策略

推荐流程：

1. 第一次见到某个 graphable key：走 eager path，并把该 key 标记为 `warmup_seen`
2. 第二次再见到同一个 key：执行 capture，并在同一次迭代里完成首次 graph launch
3. 后续相同 key：直接 replay

这样做的原因是：

- 让 workspace、cuBLAS handle、KV cache 基本路径先经过一次真实执行
- 降低“第一次就 capture 时仍有懒分配/懒初始化”的不确定性
- 避免把 capture 失败和第一次执行初始化问题混在一起

### 6.7 graph-ready decode device subchain 是本阶段的必要前提

当前 `ForwardDecodeArgmax(...)` 使用了大量 host 临时向量和 `RunLinearHost(...)`。这条链路不能直接放进 captured region。

因此，`Phase 11B` 必须新增一条 narrow but real 的 graph-ready decode path，满足以下约束：

- captured region 内不再依赖 `std::vector<float>` 临时 host tensor
- captured region 内不再调用包含 `cudaStreamSynchronize(...)` 的 `RunLinearHost(...)`
- decode 所需的 token ids、positions、block tables、sequence ids、输出 buffers 都来自稳定地址
- 数学链路继续复用现有 decoder-only 执行逻辑，而不是引入新的 fused layer

这条 graph-ready path 不要求在本阶段变成一个全新“超级优化 decode kernel”。它只需要做到：

- device-resident
- graph-safe
- 结果与 eager path 一致

### 6.8 graph-ready model path 仍然允许“capture 时的 host 循环”，但不允许“replay 时依赖 host 参与”

这是本阶段一个很重要的范围控制。

推荐做法不是立刻引入一个全新的 batched transformer kernel，而是在 capture 时仍由 host 侧循环：

- 遍历 batch 内的 decode entry
- 遍历每层 decoder layer
- 逐步向 `compute_stream` 提交 graph-safe 的 device ops

这样 capture 结束后，replay 就不再需要 host 重新进入这些循环。也就是说：

- host loop 只在 capture 发生一次
- replay 只发一个 graph launch

这正是 `CUDA Graph` 在当前工程阶段最实际的收益来源。

### 6.9 结果输出与 trace 语义保持

graph path 不能为了减少输出而破坏现有 batch trace 语义，尤其是：

- `actual_decode_block_table`
- `actual_decode_query_position`
- `actual_decode_kv_seq_len`
- `prediction_matches_actual`

推荐做法是：

- graph-ready model path 的 device 输出只保留最小必要字段：
  - `argmax_token_id`
  - `kv_cache_seq_len`
  - `kv_cache_logical_block_count`
- graph replay 完成后，`GPUWorker` 仍然根据 `sequence_id` 从 `PagedKVCache` 查询：
  - 当前实际 block table
  - 实际 query position
  - 实际 kv seq len

这样可以避免为了 trace 去扩大 graph 输出面，同时保留现有 metadata trace 的观测语义。

### 6.10 失败与回退策略

要区分两类情况：

#### A. 非错误性的 graph miss / fallback

例如：

- 本 iteration 含 prefill
- `block_table_indptr` 形状没命中
- graph mode 关闭
- key 首次出现，仅 warmup 不 capture

这类情况应当直接回退到 eager path，并记录清晰的 fallback reason。

#### B. graph capture / replay 的真实 CUDA 错误

例如：

- stream capture 失败
- graph instantiate 失败
- graph launch 失败

这类情况不应当“静默吞掉然后继续跑”。推荐 fail-closed：

- 销毁对应 graph cache entry
- 向上抛错，让本次迭代失败

原因很简单：decode 会修改 live `PagedKVCache` 和 sequence 状态。对这类错误做“同次迭代内盲目重试 eager”很容易把状态一致性搞模糊。当前阶段应优先保证正确性而不是隐藏错误。

## 7. 关键组件边界

### 7.1 `runtime/cuda_graph_runner`

新增：

- `include/runtime/cuda_graph_runner.h`
- `src/runtime/cuda_graph_runner.cpp`

职责：

- 维护 `DecodeGraphKey`
- 维护 graph cache
- 管理 warmup / capture / replay
- 持有 pinned host staging buffers 与稳定 device buffers
- 向 `GPUWorker` 返回 graph telemetry

它不负责：

- scheduler
- prefill
- packed-prefill
- 模型数学实现

### 7.2 `GPUWorker`

`GPUWorker` 是 graph 的唯一 runtime 入口。

职责变化：

- 在 `ExecuteIteration(...)` 里识别 decode-only iteration
- 对 eligible iteration 尝试走 `CudaGraphRunner`
- 对非 eligible iteration 继续走原 eager path
- 统一汇总 graph telemetry 到 `IterationExecutionResult`

### 7.3 `ModelRunner`

`ModelRunner` 需要新增一个 graph-ready decode batch 入口，但不改变现有 eager API 的语义。

推荐新增的能力是：

- 接收 decode graph batch device view
- 在给定 `compute_stream` 上提交一条 graph-safe decode 子链
- 把最小必要结果写入稳定 output buffers

它不负责：

- graph cache
- graph key
- graph replay 决策

### 7.4 `DecoderOnlyModelBase`

`Phase 11B` 的 graph-ready decode path 应该继续落在共享的 `DecoderOnlyModelBase`，而不是为 `QwenModel` 或 `LlamaModel` 单独分叉。

这样可以保证：

- `Qwen + Llama` 共享一条 graph 主线
- 后续 `Phase 11C` 或更后续阶段如果要继续优化 decode，不需要拆成两套实现

## 8. 运行时控制面与观测面

### 8.1 推荐增加 decode cuda graph mode

建议引入：

- `off`
- `auto`
- `force`

语义：

- `off`：完全禁用 graph
- `auto`：满足条件就尝试 graph，否则回退 eager
- `force`：要求当前 iteration 必须 graphable，否则直接报错

默认推荐 `auto`。这样：

- 平时运行能自然受益
- 回归测试可以用 `off` 做 eager baseline
- 调试时可以用 `force` 暴露边界问题

### 8.2 batch trace 推荐新增字段

建议在 `IterationExecutionResult` / `BatchIterationTrace` 中新增：

- `decode_cuda_graph_mode`
- `decode_cuda_graph_used`
- `decode_cuda_graph_cache_hit`
- `decode_cuda_graph_captured`
- `decode_cuda_graph_fallback_reason`
- `decode_cuda_graph_key_repr`

原则：

- 让 graph 是否命中、为什么没命中、这次是不是新 capture，一眼可见
- 不要把 graph 行为隐藏在 opaque runtime 状态里

## 9. 测试与验证原则

`Phase 11B` 至少需要覆盖四类验证：

### 9.1 key / cache 行为测试

验证：

- 相同 `block_table_indptr` 形状命中同一个 graph
- 不同 `block_table_indptr` 形状会 miss
- 首次出现只 warmup，不直接复用旧 graph

### 9.2 runtime fallback 测试

验证：

- 含 prefill 的 iteration 不走 graph
- 含 packed-prefill 的 iteration 不走 graph
- `continuous` backend 不走 graph
- `force` 模式下遇到非 graphable iteration 会失败

### 9.3 结果一致性测试

在相同 decode-only batch 输入下比较：

- `graph off`
- `graph auto`

要求一致的字段至少包括：

- `argmax_token_id`
- `kv_cache_seq_len`
- `kv_cache_logical_block_count`
- `actual_decode_block_table`
- `prediction_matches_actual`

### 9.4 观测性测试

验证 trace 中：

- `decode_cuda_graph_used`
- `decode_cuda_graph_cache_hit`
- `decode_cuda_graph_fallback_reason`

这些字段与运行行为一致。

## 10. 本阶段完成后的工程状态

`Phase 11B` 完成后，工程应当从：

- “有高并发 batch decode 调度，但真正 decode 执行仍由 host 逐条发射”

推进到：

- “对稳定 shape 的 decode-only batch iteration，runtime 可以命中 exact-shape `CUDA Graph`，并复用一条共享的 decoder-only graph-ready decode 子链”

这一步完成后，项目描述里的以下能力会更接近真实工程落地：

- launch-bound 优化不再只是分析结论，而是进入具体运行时实现
- `Qwen + Llama` 主线之上出现第一条真实的 graph capture / replay 路径
- 后续如果要继续推进 prefill graph、整层 fused 或更激进的 decode device path，就有了明确边界，而不是继续在 `Qwen-only` 或 host-driven decode 路径上堆补丁

## 11. 与后续阶段的关系

`Phase 11B` 完成后，后续更自然的路线是：

- `Phase 11C`：在验证收益明确后，评估是否把 full-prefill 纳入 graph 体系
- 或进入更激进的 decode device path / layer-level fused 优化

但这两件事都不应混入当前阶段。当前阶段只聚焦：

- `GPUWorker`
- `decode-only`
- `exact-shape`
- `CUDA Graph`

这就是本设计的边界。
