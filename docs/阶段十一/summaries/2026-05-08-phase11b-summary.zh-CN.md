# Phase 11B 总结

阶段文档命名日：2026-05-08

完整验证与收口完成日：2026-05-08

## 本阶段目标

将 `decode-only paged batch iteration` 推进到可验证、可回归、可观测的 decode CUDA graph 主线上，重点补齐：

- `GPUWorker` 级别的 decode-only graph warmup / capture / replay 调度语义
- `ModelRunner` 级别的 graph-ready decode batch 入口
- `qwen_infer` CLI 与 batch JSON trace 的 decode cuda graph 控制面和遥测字段
- C++ / Python 双侧回归覆盖

## 本阶段完成内容

- 新增 `runtime/cuda_graph_runner.{h,cpp}`，提供 exact-shape key、warmup/capture/replay 判定，以及失效控制。
- `ModelRunner` 新增 `backend_type()` 与 `RunDecodeGraphBatch(...)`，让 decode-only paged batch 可以走 graph-ready decode 子链。
- `GPUWorker::ExecuteIteration(...)` 现在会对 graphable 的 decode-only iteration 执行：
  - 第一次同形状：`warmup`
  - 第二次同形状：`capture`
  - 后续同形状：`cache-hit / replay`
- `GPUWorker` 保留 eager decode helper，因此：
  - `off` 模式保持纯 eager 语义
  - 非 decode-only 或非 paged iteration 会显式回退并留下 fallback telemetry
- `qwen_infer` batch JSON 已可稳定输出：
  - `decode_cuda_graph_mode`
  - `decode_cuda_graph_used`
  - `decode_cuda_graph_cache_hit`
  - `decode_cuda_graph_captured`
  - `decode_cuda_graph_fallback_reason`
  - `decode_cuda_graph_key_repr`
- 新增 Python integration `test_decode_cuda_graph_integration.py`，覆盖 CLI 的 `auto` 与 `off` 模式。

## 关键修正

- 修正了 [`test_model_runner_decode_stream.cpp`](../../../../mytrue_vllm/tests/cpp/test_model_runner_decode_stream.cpp) 的 graph-ready decode 对照基线，避免复用首条序列的陈旧 decode metadata。
- 修正了 [`CMakeLists.txt`](../../../../mytrue_vllm/CMakeLists.txt) 中 `qwen_infer` 缺失 `src/runtime/cuda_graph_runner.cpp` 的链接缺口，确保 CLI 真正能带着 decode graph 代码路径构建通过。
- 调整了 CLI integration 请求长度，使 `auto` 模式真实链路稳定覆盖 `warmup -> capture -> cache-hit`。

## 验证矩阵

### C++

- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker test_llm_engine_batch`
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "gpu_worker|llm_engine_batch"`
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "cuda_graph_runner|model_runner_decode_stream|model_runner_full_prefill_stream"`

结果：

- `test_gpu_worker` passed
- `gpu_worker` passed
- `llm_engine_batch` passed
- `cuda_graph_runner` passed
- `model_runner_decode_stream` passed
- `model_runner_full_prefill_stream` passed

### Python

- `$env:UV_OFFLINE='1'`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_decode_cuda_graph_integration.py -v -m integration`

结果：

- `2 passed`

## 阶段边界

Phase 11B 完成的是 decode-only paged path 的 graph 控制面、graph-ready decode 执行入口和可观测性补齐，不代表以下方向已经完成：

- prefill CUDA graph
- packed-prefill CUDA graph
- 整层 fused
- quantization
- multi-GPU

## 产物

- 设计：`docs/阶段十一/designs/2026-05-08-phase11b-decode-cuda-graph-design.zh-CN.md`
- 计划：`docs/阶段十一/plans/2026-05-08-phase11b-decode-cuda-graph-plan.zh-CN.md`
- 汇总：`docs/阶段十一/summaries/2026-05-08-phase11b-summary.zh-CN.md`
