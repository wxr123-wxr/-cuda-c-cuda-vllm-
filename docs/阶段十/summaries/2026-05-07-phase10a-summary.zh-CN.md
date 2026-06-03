# Phase 10A 总结

阶段文档命名日：2026-05-07

完整验证与收口完成日：2026-05-08

## 本阶段完成内容

Phase 10A 的目标不是泛化宣称“整条 prefill CUDA 高性能栈已经完成”，而是把 packed paged attention specialized kernel 这一阶段收口到可验证、可回归、可观测的状态：

- `group_cuda_baseline` 现已支持 `baseline|auto|specialized` 三种 packed attention kernel mode，用于 Phase 10A specialization regression。
- `LaunchPagedAttentionPackedPrefill(...)` 新增 specialized CUDA kernel，并在条件不满足时走 fail-closed dispatch，避免把不满足 specialization 前提的请求误记为 specialized 命中。
- `BatchIterationTrace` / batch JSON / benchmark 新增 `packed_prefill_cuda_kernel_variant` 与 `packed_prefill_cuda_kernel_fallback_reason`，使运行时实际命中的 kernel 变体和回退原因都可直接观测。

这意味着当前仓库已经不只是拥有 Phase 9A 的 device-backed baseline，还新增了一个可独立回归的 packed paged attention specialized-kernel 阶段。

## 验证矩阵

以下 Phase 10A focused 验证矩阵、额外 benchmark helper 回归，以及下文 benchmark artifact 的 fresh 跑数，均完成于 `2026-05-08`。本次验证结果为通过。

### C++

- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch` -> passed
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"` -> `100% tests passed, 0 tests failed out of 4`

Focused C++ checks:

- `paged_attention`
- `model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `llm_engine_batch`

### Python

- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration` -> `1 passed in 9.91s`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_cuda_path_integration.py -v -m integration` -> `3 passed in 29.62s`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration` -> `1 passed in 67.11s`

Focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_packed_prefill_cuda_path_integration.py`
- `test_continuous_batching_mixed_requests.py`

额外补跑的 benchmark helper 回归：

- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_benchmark_packed_prefill.py -v` -> `3 passed in 0.04s`

## Benchmark Artifact

Fresh benchmark command:

`uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase10a_benchmark.json --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all` -> passed

Benchmark artifact:

- `mytrue_vllm/tmp_phase10a_benchmark.json`

本次 artifact 至少包含三条 CUDA run，requested mode 分别为：

- `baseline`
- `auto`
- `specialized`

其中本次实际结果里：

- `baseline` -> `packed_prefill_cuda_kernel_variant=baseline`
- `auto` -> `packed_prefill_cuda_kernel_variant=specialized`
- `specialized` -> `packed_prefill_cuda_kernel_variant=specialized`

三条 run 的 `packed_prefill_cuda_kernel_fallback_reason` 均为空字符串，说明这组 fixture 上没有触发 specialization fail-closed fallback。

## 阶段边界

Phase 10A 完成的是 packed paged attention specialized kernel 这一层：

- `group_cuda_baseline` kernel mode 选择已经可回归。
- specialized CUDA kernel 已接入 runtime 主链并具备 fail-closed dispatch。
- trace / JSON / benchmark / README / docs 已与该阶段对齐。

本阶段仍未完成，也没有宣称完成以下内容：

- 整层 fused
- 全链路 FP16
- Llama
- CUDA Graph
- quantization
- multi-GPU
