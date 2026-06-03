# Phase 11C/11D Summary

阶段文档命名日：2026-05-08

完整验证与收口完成日：2026-05-08

## 阶段目标

把 `Phase 11B decode-only CUDA graph` 继续扩展到 prefill 侧，但严格限制范围：

- `Phase 11C`：完成 `paged prefill-only iteration` 上的 `prefill CUDA graph` 主线
- `Phase 11D`：完成 `packed-prefill + group_cuda_baseline` 的 `packed-prefill CUDA graph` 主线

## 本阶段完成内容

- `GPUWorker` 现在同时具备三条 iteration-level graph 控制面：
  - `decode-only paged iteration`
  - `prefill-only paged iteration`
  - `packed-prefill + group_cuda_baseline + prefill-only iteration`
- `PrefillCudaGraphRunner` / `PackedPrefillCudaGraphRunner` 已接入 `GPUWorker`，对 graphable 形状提供：
  - `warmup`
  - `capture`
  - `cache-hit / replay`
  - `invalidate`
- `prefill-only` 图路径继续保持 `full prefill` 与 `chunked prefill` 的统一 batch host input / graph-ready 执行链路。
- `packed-prefill` 图路径现已真正接入执行面：
  - 仅覆盖 `PackedPrefillExecutionMode::kGroupCudaBaseline`
  - `warmup` 继续走 eager packed path
  - `capture / cache-hit` 走 graph-safe `compute_stream` 设备路径
  - 执行失败时会回滚 paged sequence state，并退回 eager packed path
- `BatchIterationTrace` / CLI JSON 现在稳定暴露两组 prefill graph telemetry：
  - `prefill_cuda_graph_mode`
  - `prefill_cuda_graph_used`
  - `prefill_cuda_graph_cache_hit`
  - `prefill_cuda_graph_captured`
  - `prefill_cuda_graph_fallback_reason`
  - `prefill_cuda_graph_key_repr`
  - `packed_prefill_cuda_graph_mode`
  - `packed_prefill_cuda_graph_used`
  - `packed_prefill_cuda_graph_cache_hit`
  - `packed_prefill_cuda_graph_captured`
  - `packed_prefill_cuda_graph_fallback_reason`
  - `packed_prefill_cuda_graph_key_repr`
- 新增 Python integration：
  - `test_prefill_cuda_graph_integration.py`
  - `test_packed_prefill_cuda_graph_integration.py`

## 关键修正

- 修正了此前 `packed-prefill cuda graph` 只有 planner / telemetry 骨架、但 `GPUWorker` 未真正接入 graph path 的缺口。
- 为 packed-prefill graph path 增加了 paged sequence snapshot / restore 回滚保护，避免 graph-safe 设备路径失败后污染 sequence 状态。
- 保留历史 eager packed path 作为 warmup 与失败回退路径，避免把阶段边界扩大到新的模型层 graph wrapper。

## 验证矩阵

### C++

- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_prefill_cuda_graph_runner test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch qwen_infer`
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "prefill_cuda_graph_runner|model_runner_full_prefill_stream|model_runner_prefill_chunk_stream|test_gpu_worker|gpu_worker|llm_engine_batch"`

结果：

- `prefill_cuda_graph_runner` passed
- `model_runner_full_prefill_stream` passed
- `model_runner_prefill_chunk_stream` passed
- `test_gpu_worker` passed
- `gpu_worker` passed
- `llm_engine_batch` passed

### Python

- `$env:UV_OFFLINE='1'`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_prefill_cuda_graph_integration.py -v -m integration`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_graph_integration.py -v -m integration`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration`

结果：

- `test_prefill_cuda_graph_integration.py`: `1 / 1` passed
- `test_packed_prefill_cuda_graph_integration.py`: `2 / 2` passed
- `test_packed_prefill_cuda_path_integration.py`: `3 / 3` passed

## 阶段边界

本阶段完成的是 prefill-only paged runtime 上的 graph 控制面、graph-safe 执行路径与 trace 暴露，不代表以下方向已经完成：

- `mixed iteration` 的 prefill/decode 统一 graph
- `continuous backend` 的 prefill graph
- `serial_chunk_reuse` packed-prefill graph
- `group_prefill_math` packed-prefill graph
- 整层 fused
- quantization
- multi-GPU

## 产物

- 设计：`docs/阶段十一/designs/2026-05-08-phase11c11d-prefill-packed-prefill-cuda-graph-design.zh-CN.md`
- 计划：`docs/阶段十一/plans/2026-05-08-phase11c11d-prefill-packed-prefill-cuda-graph-plan.zh-CN.md`
- 总结：`docs/阶段十一/summaries/2026-05-08-phase11c11d-summary.zh-CN.md`
