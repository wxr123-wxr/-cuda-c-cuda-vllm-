# Phase 9A 收尾总结

日期：2026-05-07

## 本阶段实际完成了什么

Phase 9A 的目标不是直接宣称“最终版 fused kernel 已完成”，而是把 `packed-prefill group` 推进到一条真实可回归的 device-backed baseline：

- `packed-prefill` 新增了 `group_cuda_baseline` 执行路径，并继续保留 `serial_chunk_reuse` 与 `group_prefill_math` 作为 correctness baseline。
- `PagedKVCache` 现在可以暴露 device mirror，供 CUDA packed-prefill 路径读取 paged KV。
- `embedding`、`rmsnorm`、`rope`、`packed paged attention` 已补齐 CUDA baseline path。
- `GPUWorker / LLMEngine / CLI / batch trace / benchmark` 已经能透出 Phase 9A 的执行模式与 device-path 统计字段。

这意味着当前仓库已经具备：

- host baseline
- group-level packed math baseline
- device-backed CUDA packed-prefill baseline

但它仍然只是 Phase 9A 的 baseline deepening，不是最终 warp-specialized fused-kernel 阶段。

## Closeout Matrix

本次 Phase 9A closeout matrix 结果为通过。

### C++ / ctest

- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker` -> passed
- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch` -> passed
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|kernel_primitives|paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"` -> `100% tests passed, 0 tests failed out of 7`

Passed tests from the broader C++ closeout run:

- `model_runner_prefill_chunk_stream`
- `kernel_primitives`
- `paged_attention`
- `paged_kv_cache`
- `shared_paged_kv_cache`
- `test_gpu_worker`
- `llm_engine_batch`

Phase 9A focused C++ checks:

- `paged_kv_cache`
- `kernel_primitives`
- `paged_attention`
- `model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `llm_engine_batch`

### Python integration

- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration` -> `1 passed in 10.62s`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration` -> `1 passed in 10.36s`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration` -> `1 passed in 43.56s`

Phase 9A focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_packed_prefill_cuda_path_integration.py`

## Benchmark Artifact

Fresh controller benchmark command:

`uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase9a_benchmark.json --packed-prefill-execution-mode all` -> passed

Benchmark output path:

- `mytrue_vllm/tmp_phase9a_benchmark.json`

本次 benchmark 证明三条路径都能被同一个 harness 回归：

- `serial_chunk_reuse`
  - `packed_prefill_device_path_enabled=false`
  - `kv_cache_device_mirror_used=false`
  - `device_bytes_h2d=0`
  - `device_bytes_d2h=0`
  - `device_transfer_bytes_are_lower_bounds=false`
- `group_prefill_math`
  - `packed_prefill_device_path_enabled=false`
  - `kv_cache_device_mirror_used=false`
  - `device_bytes_h2d=0`
  - `device_bytes_d2h=0`
  - `device_transfer_bytes_are_lower_bounds=false`
- `group_cuda_baseline`
  - `packed_prefill_device_path_enabled=true`
  - `kv_cache_device_mirror_used=true`
  - `device_bytes_h2d=1210492`
  - `device_bytes_d2h=3056640`
  - `device_transfer_bytes_are_lower_bounds=true`

这些数字的含义是：

- `cuda` 模式确实走到了 Phase 9A 的 device-backed packed-prefill path。
- paged KV device mirror 在 `group_cuda_baseline` 下确实被使用。
- 当前 device byte 统计是工程回归信号，且明确按 lower-bound 语义解释，不应被包装成最终性能结论。

## 明确未完成 / 非目标

Phase 9A 没有完成，也没有声称完成以下内容：

- 最终版 fused kernel
- warp-specialized / block-specialized performance kernel
- full-chain FP16 深化
- Llama 支持
- CUDA Graph
- multi-GPU
- quantization

因此，Phase 9A 的正确结论是：device-backed packed-prefill baseline 已经建立，后续若继续推进，应进入新的 fused-kernel / performance-specialization 阶段，而不是把这些内容回填进 Phase 9A 的完成定义里。
