# Qwen2.5-0.5B 第五阶段 A 设计说明：GPUWorker 与 Metadata Batching

> 日期：2026-04-24
> 范围：`mytrue_vllm/`
> 主题：`GPUWorker` 雏形、host 侧 metadata 连续化、`cudaMemcpyAsync` 批量下发

## 1. 背景

到第四阶段 B 为止，项目已经完成了以下关键演进：

- 单请求 correctness-first 基线
- `PagedKVCache + PagedAttention`
- 多请求调度、`Continuous Batching`、`Chunked Prefill`
- `BatchMetadata -> execution` 打通
- decode prediction vs actual trace/debug 可观测性

当前的核心优点是：

- 调度语义已经稳定
- 分页 cache 行为已经可验证
- 控制面 metadata 已经成型

但当前仍有一个明显缺口：

- metadata 虽然结构正确、边界清晰，但仍主要停留在 host 侧对象层
- 执行主路径还是 `LLMEngine -> ModelRunner -> QwenModel`
- 控制面到计算面之间，还没有形成更接近 vLLM 风格的“批量下发 + worker 执行”模型

也就是说，我们现在已经把“控制面语义”做对了，但还没有把“控制面传输形态”做对。

## 2. 本阶段目标

第五阶段 A 的目标是：

1. 引入 `GPUWorker` 作为单 GPU 执行器边界
2. 新增 `BatchExecutionContext`，把 iteration 级执行信息整理成可执行快照
3. 将 decode/prefill 的执行必需 metadata 做成连续 host buffer
4. 由 `GPUWorker` 通过 `cudaMemcpyAsync` 将 metadata 批量下发到 device
5. 在不破坏第四阶段正确性的前提下，为后续 `token packing / fused kernel / GPUWorker` 扩展奠定接口基础

本阶段的关键定位不是“立刻把吞吐做到极致”，而是先把执行架构推进到“控制面 batching 真正成立”的状态。

## 3. 本阶段明确不做的内容

本阶段不包含：

- token packing
- fused multi-request CUDA kernel
- 多 worker / 多 GPU
- 后台线程 + 命令队列模型
- 服务化 request ingress/egress
- Llama 架构兼容层
- 量化
- 端到端性能冲刺与简历级 benchmark 复现

也就是说，Phase 5A 只解决一个问题：

把当前已经稳定的 iteration-level metadata，从“host 侧逻辑对象”推进为“可连续化、可批量 H2D、由 worker 消费的执行输入”。

## 4. 方案比较与选型

### 4.1 方案 1：最小包装版 `GPUWorker`

做一个很薄的 `GPUWorker`，只是把 `ModelRunner` 包一层，metadata 仍按现在的 host 对象链路层层透传。

优点：

- 改动小
- 风险低

缺点：

- 几乎没有真正解决控制面 batching 问题
- 对后续 `cudaMemcpyAsync` 优化帮助有限

### 4.2 方案 2：单线程单 GPU 的 control-plane batching

新增 `GPUWorker`，同时引入 `BatchExecutionContext` 和连续 host/device metadata buffer；API 保持同步，但内部采用分离的 metadata stream 与 compute stream。

优点：

- 正好承接 Phase 4B 的 predicted metadata
- 能真正开始做“批量下发”而不是形式包装
- 风险和收益比较平衡

缺点：

- 还不是最终版服务执行架构
- 不会马上带来 token packing 或 fused kernel 的最终收益

### 4.3 方案 3：后台线程 + 命令队列版 `GPUWorker`

直接做成更服务化的异步 worker，执行线程和调度线程解耦，worker 自己维护队列、stream、buffer 生命周期。

优点：

- 更像完整推理服务

缺点：

- 把接口重构、并发状态机和异步生命周期管理叠到一轮里
- 当前阶段风险过大

### 4.4 选型结论

本阶段选择方案 2。

原因：

- 方案 1 解决不了“metadata batching 真正成立”的问题
- 方案 3 超出当前阶段的风险承受范围
- 方案 2 最适合把第四阶段的控制面抽象继续向执行架构推进一步

## 5. 设计原则

本阶段遵循以下五条原则：

1. `同步 API，异步内部执行`
   对外保持简单同步调用，对内开始使用分离 stream 和 batched H2D

2. `控制面先连续化，再优化 kernel`
   先把 metadata batching 做对，再推进 token packing / fused kernel

3. `host 与 device 分层`
   host 侧保持调试友好的逻辑结构；device 侧采用连续 buffer 形态

4. `只连续化执行必需字段`
   trace/debug 字段优先保留在 host 侧，不提前把所有观测信息一起压到 device

5. `保持第四阶段正确性不回退`
   prediction vs actual 机制、mixed request 调度、block reuse 回归必须持续成立

## 6. 总体架构

Phase 5A 完成后，推荐主路径变为：

`Scheduler -> LLMEngine -> BatchExecutionContext -> GPUWorker -> QwenModel / kernels`

### 6.1 Scheduler

- 继续产出 `IterationPlan`
- 不负责 device metadata 组织
- 不直接依赖 `GPUWorker`

### 6.2 LLMEngine

- 继续负责 request 生命周期、调度、trace 汇总
- 基于 `IterationPlan`、`BatchMetadata`、`PredictedDecodeBatchMetadata` 构造 `BatchExecutionContext`
- 将本轮执行上下文交给 `GPUWorker`
- 接收执行结果并更新 request state

### 6.3 BatchExecutionContext

- 表示“一轮 iteration 的可执行快照”
- 把 decode/prefill 所需 metadata 整理成连续 host buffer
- 保留 request id / sequence id / slot mapping 等 host 侧回写信息

### 6.4 GPUWorker

- 持有模型、KV cache、workspace 和长期复用的 device metadata buffer
- 负责 metadata H2D batching
- 负责 stream/event 协调
- 负责执行本轮 prefill / decode
- 返回 `IterationExecutionResult`

### 6.5 QwenModel / kernels

- 继续专注于“消费 metadata 并执行”
- 不承担上层 execution context 组装职责

## 7. `BatchExecutionContext` 设计

`BatchExecutionContext` 的职责不是调度，也不是执行，而是作为调度层和 worker 层之间的稳定中间表示。

建议至少包含：

- `batch_kind`
- `decode_request_ids`
- `prefill_request_ids`
- decode 连续 host metadata buffer
- prefill 连续 host metadata buffer
- request slot / sequence id 映射
- trace/debug 所需的 host 侧回写信息

## 8. Host Metadata Buffer 设计

### 8.1 Decode Host Buffer

建议 decode 连续化为以下字段：

- `decode_block_tables_host`
- `decode_block_table_indptr_host`
- `decode_query_positions_host`
- `decode_kv_seq_lens_host`
- `decode_sequence_ids_host`
- `decode_request_slots_host`

其中：

- `decode_block_tables_host` 持有扁平 block table
- `decode_block_table_indptr_host` 标识每个 request 的 block span
- `decode_request_slots_host` 用于执行结果回写到 request 顺序

### 8.2 Prefill Host Buffer

prefill 本阶段只做最小连续化：

- `prefill_sequence_ids_host`
- `prefill_chunk_starts_host`
- `prefill_chunk_ends_host`
- `prefill_request_slots_host`

### 8.3 为什么本阶段不把 trace/debug 信息一起压到 device

因为本阶段目标是控制面 batching，而不是最终版 metadata schema。

如果把 prediction vs actual 全量 trace 字段也一起下发到 device，会带来两个问题：

- 增加无必要的 device buffer 复杂度
- 让“执行必需字段”和“调试字段”边界混在一起

因此推荐：

- 执行必需字段：连续化并下发
- 观测字段：主要保留在 host 侧，由执行结果回填

## 9. Device Metadata Arena 设计

`GPUWorker` 内部应维护长期复用的 device metadata arena。

### 9.1 Decode Device Buffer

建议 decode 侧至少包含：

- `d_decode_block_tables`
- `d_decode_block_table_indptr`
- `d_decode_query_positions`
- `d_decode_kv_seq_lens`
- `d_decode_sequence_ids`

### 9.2 Prefill Device Buffer

建议 prefill 侧至少包含：

- `d_prefill_sequence_ids`
- `d_prefill_chunk_starts`
- `d_prefill_chunk_ends`

### 9.3 布局选择

本阶段推荐采用 SoA（structure of arrays）布局，而不是 AoS。

原因：

- 更贴近当前 kernel 按字段读取的消费方式
- 更容易和现有 `DecodeAttentionMetadata` / `BatchMetadata` 衔接
- 后续如果做 token packing 或 fused descriptor，再决定是否改成更紧凑表示

## 10. `GPUWorker` 职责边界

### 10.1 负责的事情

- 模型与 KV cache 生命周期持有
- device metadata buffer 持有与扩容
- metadata H2D batching
- stream/event 管理
- iteration 级执行

### 10.2 不负责的事情

- request 生命周期管理
- 调度决策
- 后台线程与命令队列
- 网络服务接口
- 多 GPU 编排

换句话说：

- `LLMEngine` 是控制器
- `GPUWorker` 是执行器

## 11. Stream 与执行模型

本阶段推荐采用两个 stream：

- `metadata_stream`
- `compute_stream`

每轮 iteration 的推荐执行顺序：

1. `LLMEngine` 构造 `BatchExecutionContext`
2. `GPUWorker` 检查 device metadata arena 容量
3. 在 `metadata_stream` 上发起 `cudaMemcpyAsync`
4. 记录 metadata-ready event
5. `compute_stream` 等待该 event
6. 在 `compute_stream` 上执行本轮 prefill / decode
7. 将必要的结果同步回 host

这个模型的关键价值是：

- 把零散小传输收敛成少量批量传输
- 在结构上正式分离 copy 与 compute

## 12. 推荐接口形态

### 12.1 `LLMEngine`

建议新增：

- `BuildBatchExecutionContext(...)`

### 12.2 `GPUWorker`

建议至少提供：

- `LoadModel(...)`
- `Prepare(...)`
- `ExecuteIteration(const BatchExecutionContext&) -> IterationExecutionResult`

### 12.3 `IterationExecutionResult`

建议只包含本轮执行后 `LLMEngine` 真正需要的内容：

- 每个 decode request 的输出 token
- 每个 prefill request 的输出 token
- actual metadata / block info
- 必要的错误状态

## 13. 错误处理与安全策略

本阶段必须显式处理以下情况：

- host metadata buffer 为空但 batch kind 非空
- device metadata arena 容量不足
- H2D copy size 与 host buffer size 不一致
- worker 执行结果与 request slot 映射数量不一致
- decode actual metadata 与 predicted metadata 不一致

原则是：

- worker 边界上的错误要尽量早失败
- 不允许 silent fallback

## 14. 测试与验收设计

### 14.1 C++ 单元测试

至少覆盖：

1. `BatchExecutionContext` 连续化结果正确
2. `GPUWorker` device metadata arena 扩容逻辑正确
3. metadata H2D 前后字段布局一致
4. decode actual metadata 与 predicted metadata 继续一致

### 14.2 Python 集成测试

必须保持以下回归通过：

- `test_continuous_batching_mixed_requests.py`
- `test_request_block_reuse_integration.py`
- `test_paged_block_boundary_integration.py`
- `test_predicted_decode_trace_integration.py`

此外建议新增：

- `test_gpuworker_metadata_trace_integration.py`

用于验证：

- iteration trace 暴露 metadata bytes
- metadata copy count 合理
- 是否发生 arena 扩容

### 14.3 阶段观测指标

本阶段不强求最终 benchmark，但至少应新增这些可观测指标：

- `metadata_bytes`
- `decode_request_count`
- `prefill_chunk_count`
- `metadata_copy_count`
- `device_buffer_resized`

这些指标可以先作为 trace/debug 字段存在。

## 15. 成功标准

Phase 5A 完成时，必须满足：

1. batch 主路径已变为 `LLMEngine -> BatchExecutionContext -> GPUWorker -> execution`
2. decode/prefill 执行必需 metadata 已连续化
3. `GPUWorker` 已具备 device metadata arena、`metadata_stream`、`compute_stream` 与 event 同步
4. metadata H2D 已通过 `cudaMemcpyAsync` 批量下发
5. 第四阶段全部关键正确性回归继续通过
6. 至少能输出一组最小 metadata batching 指标

## 16. 分阶段落地建议

建议将 Phase 5A 再拆成三个小步：

### 16.1 第一步：`BatchExecutionContext`

- 新增 execution context
- 先完成 host 侧 metadata 连续化
- 用单测锁住字段布局

### 16.2 第二步：`GPUWorker`

- 新增 worker
- 引入 device metadata arena
- 引入 `metadata_stream` / `compute_stream`
- 让 worker 消费 execution context

### 16.3 第三步：trace/metric 收口

- 暴露 metadata batching 指标
- 补齐 integration 回归
- 验证第四阶段行为不回退

## 17. 风险与后续影响

### 17.1 风险

本阶段的主要风险是：

1. worker 边界引入后，结果回写顺序或 request mapping 出错
2. metadata 连续化后，字段对齐或长度管理出现问题
3. 过早把 trace/debug 也设备化，导致 schema 复杂度失控

### 17.2 风险控制

控制方式：

- 先做 host 连续化，再做 worker
- 执行必需字段与 debug 字段严格分层
- 保留 Phase 4B 的 prediction vs actual 校验机制

### 17.3 对后续阶段的意义

Phase 5A 完成后，项目会具备更接近 vLLM 的执行边界。

这将直接为后续阶段铺路：

- `token packing`
- fused multi-request kernel
- 更强的 `GPUWorker`
- 更真实的 control-plane / compute-plane 优化
