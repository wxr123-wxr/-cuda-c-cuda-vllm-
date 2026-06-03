# Phase 11C/11D 设计：Prefill CUDA Graph 与 Packed-Prefill CUDA Graph 主线

阶段文档命名日：2026-05-08

适用范围：`mytrue_vllm/`

阶段主题：在已经完成 `Phase 11B decode-only CUDA Graph` 的前提下，继续把 graph 能力从 decode 扩展到 prefill 侧，但严格限制范围，只覆盖 `paged backend`。其中：

- `Phase 11C`：完成 `full prefill + chunked prefill` 的 `prefill-only iteration CUDA Graph`
- `Phase 11D`：在 `Phase 11C` 稳定后，完成 `packed-prefill` 的 `group_cuda_baseline CUDA Graph`

本设计明确不把 `continuous backend`、`mixed iteration`、`serial/group_prefill_math packed-prefill`、`quantization`、`multi-GPU` 混入当前阶段。

## 1. 当前状态与为什么要继续做 prefill graph

截至 `Phase 11B`，工程已经具备：

- `Qwen + Llama` 共用的 decoder-only 主线
- `decode-only paged iteration` 的 exact-shape CUDA Graph warmup / capture / replay
- `GPUWorker -> ModelRunner -> DecoderOnlyModelBase` 的统一运行时入口
- `full prefill`、`chunked prefill`、`packed-prefill` 的 eager 正确性主线
- `packed-prefill` 的三条执行路径：
  - `serial_chunk_reuse`
  - `group_prefill_math`
  - `group_cuda_baseline`

但 prefill 侧仍然保留两个明显空白：

### 1.1 full/chunked prefill 仍然完全走 eager 提交

当前 [`GPUWorker::ExecuteIteration(...)`](../../../../mytrue_vllm/src/runtime/gpu_worker.cpp) 在 prefill-only 分支中，仍然逐条调用：

- `ModelRunner::RunPrefill(...)`
- `ModelRunner::RunPrefillChunk(...)`

这意味着即使 iteration 级别已经稳定成 `prefill-only`，运行时仍然会在 host 侧重复提交一批 prefill 子链，没有复用 graph capture 带来的 launch 压缩收益。

### 1.2 packed-prefill 的 device-backed 路径已经接近 graph，但还不 graph-safe

当前 [`ModelRunner::RunPackedPrefillGroup(...)`](../../../../mytrue_vllm/src/runtime/model_runner.cpp) 已经具备 `group_cuda_baseline` 路径，但它仍带有两个明显限制：

- 当前 contract 明确要求 `compute_stream == nullptr`，也就是默认流路径
- `GPUWorker` 需要在切到该路径前先 `cudaStreamSynchronize(compute_stream_)`

这条路径已经非常接近真正适合 graph 的 device path，但仍然不是一条可以直接 capture / replay 的稳定 graph 主线。

## 2. 为什么拆成 11C 和 11D 两个小阶段

你已经明确选择了以下范围：

- 只覆盖 `paged backend`
- `packed-prefill` 只先做 `group_cuda_baseline`

在这个边界下，最稳的做法不是“一次性做完所有 prefill graph”，而是：

1. 先把 `full/chunked prefill` 统一进一条 graph-friendly prefill batch 主线
2. 再把 `packed-prefill group_cuda_baseline` 单独 graph 化

原因有三点：

### 2.1 普通 prefill 和 packed-prefill 的 shape 语义不同

`full/chunked prefill` 真正决定 launch 结构的是：

- batch 内 entry 数
- 每个 entry 覆盖的 token span 长度
- 总 token 数

而 `packed-prefill` 除了 token 数之外，还显式依赖：

- group 边界
- packed token indptr
- segment 边界
- group 内 segment 组织方式

两者虽然都属于 prefill，但 graph key 不应该混成一套。

### 2.2 先打通普通 prefill graph，更容易复用到 packed 路径

`Phase 11C` 一旦完成：

- graph-friendly prefill input staging
- pinned host / stable device buffer 组织
- prefill telemetry / CLI / trace 规范
- prefill graph 的 warmup / capture / replay / invalidate 机制

这些都可以直接复用到 `Phase 11D`，只需要额外处理 packed 形状与 `group_cuda_baseline` 路径。

### 2.3 这样更符合“可写进项目描述”的演进叙事

从项目表达角度，这条线会更自然：

- `Phase 11B`：decode CUDA graph
- `Phase 11C`：prefill CUDA graph
- `Phase 11D`：packed-prefill CUDA graph

这比“一次性把所有 graph 都塞进一个阶段”更清楚，也更容易对应到你后面的总结、benchmark、profiling 与简历表述。

## 3. 方案对比

### 3.1 方案 A：分两段做，先普通 prefill graph，再 packed-prefill graph

做法：

- `Phase 11C` 只做 `full/chunked prefill graph`
- `Phase 11D` 只做 `packed-prefill group_cuda_baseline graph`

优点：

- 风险最低
- 复用当前 decode graph 的控制面经验
- 每个阶段都容易做 focused regression
- 出问题时更容易定位是普通 prefill 还是 packed-prefill

缺点：

- 阶段数更多
- 文档与计划会略长

这是推荐方案。

### 3.2 方案 B：一次性把普通 prefill 和 packed-prefill 一起 graph 化

优点：

- 表面上阶段更少

缺点：

- key 设计、fallback 语义、缓冲区生命周期会同时复杂化
- 很容易把问题搅在一起
- 回归失败时难以判断是哪条 graph 路径破坏了现有语义

不推荐作为当前阶段主方案。

### 3.3 方案 C：只先做 packed-prefill graph

优点：

- 更贴近“高阶优化项”

缺点：

- 没有普通 prefill graph 作为中间站
- packed graph 的 staging / buffer / replay 设计需要一步到位
- 调试和回归成本更高

不推荐作为当前阶段主方案。

## 4. 阶段目标与非目标

## 4.1 Phase 11C 目标

`Phase 11C` 需要达成以下可验证结果：

- 在 `prefill-only paged iteration` 上引入一条 `prefill CUDA Graph` 主线
- 覆盖 `full prefill` 和 `chunked prefill`
- graph key 只绑定稳定 shape，不绑定 token 内容
- `GPUWorker` 在 graph hit / miss / fallback 时都能产出明确 telemetry
- graph 打开与关闭前后，prefill 输出和 batch trace 语义不回退

## 4.2 Phase 11D 目标

`Phase 11D` 需要达成以下可验证结果：

- 在 `packed-prefill` 中，仅对 `PackedPrefillExecutionMode::kGroupCudaBaseline` 引入 `CUDA Graph`
- 只覆盖 `prefill-only` 且 `packed-prefill groups` 覆盖整个 prefill entry 集合的 iteration
- 移除当前 `group_cuda_baseline` 的默认流 / 手动同步限制，使其成为 graph-safe 路径
- 在 CLI / batch trace 中显式暴露 packed-prefill graph telemetry

## 4.3 当前阶段非目标

本阶段明确不包含：

- `continuous backend` 的 prefill graph
- `mixed iteration` 的 prefill/decode 统一 graph
- `serial_chunk_reuse` packed-prefill graph
- `group_prefill_math` packed-prefill graph
- 量化
- 多卡
- 整层 fused

## 5. 推荐架构

### 5.1 不继续硬扩展 `decode` 的 graph runner，而是新增 prefill 专用 graph 控制面

当前 decode graph 已经有：

- [`include/runtime/cuda_graph_runner.h`](../../../../mytrue_vllm/include/runtime/cuda_graph_runner.h)
- [`src/runtime/cuda_graph_runner.cpp`](../../../../mytrue_vllm/src/runtime/cuda_graph_runner.cpp)

这套设计已经明确服务于 decode-only iteration。

对 prefill 侧，推荐新增：

- `include/runtime/prefill_cuda_graph_runner.h`
- `src/runtime/prefill_cuda_graph_runner.cpp`

它负责：

- `PrefillCudaGraphMode`
- `PrefillCudaGraphTelemetry`
- `PrefillGraphKey`
- `PackedPrefillCudaGraphMode`
- `PackedPrefillCudaGraphTelemetry`
- `PackedPrefillGraphKey`
- warmup / capture / replay / invalidate
- 小容量 exact-shape LRU cache

这样可以避免把 decode graph 逻辑改脏，也能让 prefill 与 packed-prefill 拥有各自清晰的 key 语义。

### 5.2 graph 仍然只接在 `GPUWorker::ExecuteIteration(...)` 这一层

这次仍然推荐把 graph 的运行时入口放在 [`GPUWorker`](../../../../mytrue_vllm/include/runtime/gpu_worker.h)。

原因：

- `GPUWorker` 最完整地看到了 iteration 形状
- 能同时识别 `prefill-only`、`packed-prefill`、`mixed`
- 能统一写入 `IterationExecutionResult`
- `LLMEngine` 已经在这里接 telemetry，继续沿用当前层次最自然

### 5.3 `Phase 11C` 的 graphable 条件

普通 prefill graph 只在以下条件全部满足时启用：

- `context.batch_kind == BatchKind::kPrefillOnly`
- `context.decode_entries.empty()`
- `context.prefill_entries` 非空
- `context.packed_prefill_groups.empty()`
- `model_runner_.backend_type() == KVCacheBackendType::kPaged`
- `prefill_cuda_graph_mode != off`

不满足任一条件时，直接 eager fallback。

### 5.4 `Phase 11D` 的 graphable 条件

packed-prefill graph 只在以下条件全部满足时启用：

- `context.batch_kind == BatchKind::kPrefillOnly`
- `context.decode_entries.empty()`
- `context.prefill_entries` 非空
- `!context.packed_prefill_groups.empty()`
- `covered_prefill_entries == context.prefill_entries.size()`
- `packed_prefill_execution_mode == PackedPrefillExecutionMode::kGroupCudaBaseline`
- `model_runner_.backend_type() == KVCacheBackendType::kPaged`
- `packed_prefill_cuda_graph_mode != off`

这里特意要求 `covered_prefill_entries == prefill_entries.size()`，也就是 graph 只覆盖“纯 packed-prefill iteration”。如果存在 unpacked suffix，就整次 iteration eager fallback，而不是只 graph 前缀。

这样可以保持当前阶段的 graph 边界足够干净。

## 6. Phase 11C：普通 prefill graph 的数据流设计

### 6.1 不复用“stage 到 device 再 D2H materialize 回 host”的旧路径

当前 eager prefill 路径已经有：

- [`ExecutionMetadataArena::Stage(...)`](../../../../mytrue_vllm/src/runtime/execution_metadata_arena.cpp)
- [`MaterializeStagedPrefillMetadata(...)`](../../../../mytrue_vllm/src/runtime/staged_prefill_metadata.cpp)

这条路径对 correctness 没问题，但对 graph 不是理想路线，因为它本质上还是 host-driven 控制平面。

对 `Phase 11C`，推荐和 decode graph 一样：

- graph path 直接从 `BatchExecutionContext.prefill_entries` 读取 host 语义
- 写入 runner 自己维护的 pinned host staging buffers
- 再 H2D 拷贝到稳定 device buffers
- 用这些稳定 device buffers 驱动 graph-ready prefill 子链

旧 eager 路径完全保留，不回退现有行为。

### 6.2 统一 full prefill 和 chunked prefill 的 graph host input

推荐新增统一的 host input，例如：

- `token_ids`
- `token_positions`
- `entry_indptr`
- `sequence_ids`
- `chunk_starts`
- `chunk_ends`
- `request_slots`

这样：

- `full prefill` 只是 `chunk_start=0, chunk_end=prompt_len`
- `chunked prefill` 只是普通局部 span

两者都进入同一条 `RunPrefillGraphBatch(...)`。

### 6.3 `Phase 11C` 的 graph key

推荐 `PrefillGraphKey` 至少包含：

- `prefill_batch_size`
- `entry_indptr`
- `total_token_count`

必要时可补充：

- `num_entries`

但不绑定：

- `token_id`
- `sequence_id`
- `request_slot`
- 具体 physical block id
- 具体 token position 值

原因是对 graph 来说，真正决定 launch 结构稳定性的不是 token 内容，而是 segment 形状与总 token 数。

### 6.4 `Phase 11C` 的 graph-ready 模型入口

推荐在 [`ModelRunner`](../../../../mytrue_vllm/include/runtime/model_runner.h) 新增：

- `RunPrefillGraphBatch(const PrefillGraphBatchHostInput&, cudaStream_t)`

并在共享的 [`DecoderOnlyModelBase`](../../../../mytrue_vllm/include/model/decoder_only_model_base.h) 中新增 graph-friendly prefill batch 子链，而不是为 `QwenModel` 或 `LlamaModel` 单独分叉。

这条 prefill graph-ready 子链需要满足：

- 不依赖热路径里的 host 临时向量
- 不在 captured region 里做同步
- 输入输出地址稳定
- 数学主线仍然落在共享 decoder-only 模型栈

## 7. Phase 11D：packed-prefill graph 的数据流设计

### 7.1 只 graph 化 `group_cuda_baseline`

对 `Phase 11D`，推荐只改造：

- `PackedPrefillExecutionMode::kGroupCudaBaseline`

不碰：

- `kSerialChunkReuse`
- `kGroupPrefillMath`

这是因为 `group_cuda_baseline` 已经是最接近真实 device path 的 packed-prefill 主线，最适合被改造成 graph-safe。

### 7.2 当前默认流 contract 必须被移除

当前 [`ModelRunner::RunPackedPrefillGroup(...)`](../../../../mytrue_vllm/src/runtime/model_runner.cpp) 对 `kGroupCudaBaseline` 有一个显式限制：

- 当 `compute_stream != nullptr` 时直接报错

这意味着它目前不是 graph-safe 路径。

`Phase 11D` 的核心前提之一，就是把这条路径改成：

- 支持在给定 `compute_stream` 上运行
- 不再依赖 `GPUWorker` 先手动 `cudaStreamSynchronize`
- 输入输出缓冲区地址稳定

### 7.3 `Phase 11D` 的 graph host input 与 graph key

推荐单独定义 packed host input，例如：

- `group_indptr`
- `packed_token_indptr`
- `token_ids`
- `token_positions`
- `segment_request_slots`
- `segment_sequence_ids`
- `segment_chunk_starts`
- `segment_chunk_ends`

推荐 `PackedPrefillGraphKey` 至少绑定：

- `packed_group_count`
- `group_indptr`
- `packed_token_indptr`
- `packed_token_count`
- `packed_segment_count`

同样不绑定：

- token 内容
- sequence id 的具体值
- physical block id 的具体值

### 7.4 packed-prefill graph 的输出语义

graph replay 完成后，`GPUWorker` 仍然需要回填当前 eager 路径已有的结果语义：

- `PrefillExecutionOutput.request_id`
- `request_slot`
- `sequence_id`
- `chunk_start`
- `chunk_end`
- `prefill_mode`
- `physical_blocks`
- `ModelStepOutput`

也就是说，graph path 不能为了“只保留最小输出”而破坏 batch trace 和 request result 的现有观测语义。

## 8. 控制面、CLI 与 telemetry

### 8.1 普通 prefill graph 控制面

推荐新增：

- `PrefillCudaGraphMode`
  - `off`
  - `auto`
  - `force`

对应 CLI：

- `--prefill-cuda-graph-mode off|auto|force`

对应 batch trace：

- `prefill_cuda_graph_mode`
- `prefill_cuda_graph_used`
- `prefill_cuda_graph_cache_hit`
- `prefill_cuda_graph_captured`
- `prefill_cuda_graph_fallback_reason`
- `prefill_cuda_graph_key_repr`

### 8.2 packed-prefill graph 控制面

推荐新增：

- `PackedPrefillCudaGraphMode`
  - `off`
  - `auto`
  - `force`

对应 CLI：

- `--packed-prefill-cuda-graph-mode off|auto|force`

对应 batch trace：

- `packed_prefill_cuda_graph_mode`
- `packed_prefill_cuda_graph_used`
- `packed_prefill_cuda_graph_cache_hit`
- `packed_prefill_cuda_graph_captured`
- `packed_prefill_cuda_graph_fallback_reason`
- `packed_prefill_cuda_graph_key_repr`

### 8.3 fallback 语义

普通 prefill graph 与 packed-prefill graph 都应沿用 `Phase 11B` 的风格：

- `off`
  - 完全禁用 graph
- `auto`
  - 可 graph 就尝试，不行就 eager fallback
- `force`
  - 不满足 graph 条件直接报错
  - capture / replay 真实失败也直接报错

推荐的非错误性 fallback reason 包括：

- `mode_off`
- `non_prefill_only_iteration`
- `has_packed_prefill_groups`
- `unpacked_prefill_suffix_present`
- `non_paged_backend`
- `warmup`

对 packed-prefill graph，还可显式增加：

- `non_cuda_baseline_packed_prefill_mode`

## 9. 文件级责任划分

推荐文件地图如下：

### 新增

- `mytrue_vllm/include/runtime/prefill_cuda_graph_runner.h`
- `mytrue_vllm/src/runtime/prefill_cuda_graph_runner.cpp`
- `mytrue_vllm/tests/cpp/test_prefill_cuda_graph_runner.cpp`
- `mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py`
- `mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py`

### 修改

- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/runtime/gpu_worker.h`
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/include/model/causal_lm_model.h`
- `mytrue_vllm/include/model/decoder_only_model_base.h`
- `mytrue_vllm/src/model/decoder_only_model_base.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/main.cpp`
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/README.md`
- `mytrue_vllm/docs/README.md`

## 10. 验证策略

### 10.1 `Phase 11C` focused C++ checks

- `test_prefill_cuda_graph_runner`
- `model_runner_prefill_chunk_stream`
- `model_runner_full_prefill_stream`
- `test_gpu_worker`
- `llm_engine_batch`

### 10.2 `Phase 11D` focused C++ checks

- `test_prefill_cuda_graph_runner`
- `test_gpu_worker`
- `llm_engine_batch`
- `model_runner_prefill_chunk_stream`

### 10.3 Python integration checks

- `test_prefill_cuda_graph_integration.py`
- `test_packed_prefill_cuda_graph_integration.py`
- carried-forward:
  - `test_packed_prefill_cuda_path_integration.py`
  - `test_continuous_batching_mixed_requests.py`
  - `test_gpuworker_metadata_trace_integration.py`

## 11. 阶段完成后的项目含义

如果 `Phase 11C/11D` 完成，工程的表述会从：

- “只有 decode-only paged iteration 可以走 CUDA Graph”

推进到：

- “paged runtime 已经具备 decode graph、prefill graph，以及 device-backed packed-prefill graph 的分阶段主线”

这会让你的项目更接近“系统性 graph 化推理 runtime”的表达，而不再只是单点的 decode graph 优化。

## 12. 与后续阶段的衔接

`Phase 11C/11D` 完成后，下一步更自然的方向会是：

- 评估 `mixed iteration` 是否值得 graph 化
- 判断是否需要把 `group_prefill_math` 也纳入 graph 体系
- 继续往更强的 prefill device path、fused layer 或 profiling deepening 推进

但这些都不属于当前设计范围。
