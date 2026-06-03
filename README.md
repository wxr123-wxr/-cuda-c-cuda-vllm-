# mytrue_vllm

`mytrue_vllm/` is a correctness-first decoder-only inference engine with current local
evidence centered on `Qwen2.5-1.5B-Instruct`, while the Phase 11A compatibility track extends
that runtime shape toward `Qwen + Llama`.

Current phase boundary: see `Phase 10A boundary` in this README for the current packed-prefill closeout scope, including specialized packed attention kernel regression coverage and remaining non-goals.

Current scope:

- real `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` weight loading
- a correctness-first `toy_llama` fixture path for Phase 11A compatibility checks
- shared `PagedKVCache` with per-request sequence state
- `chunked prefill + decode-time paged attention`
- iteration-level scheduling for mixed short/long requests
- `ContinuousKVCache` kept as an internal regression backend
- HuggingFace `argmax next token` alignment checks

Current runtime snapshot:

- default runtime backend is now `paged`
- the Phase 11A compatibility track keeps a single decoder-only execution stack instead of
  forking separate attention kernels for `Llama`
- decode path uses `PagedAttention`
- chunked prefill advances prompt tokens on the same paged sequence
- packed-prefill now supports both real chunk math reuse and a real group-level packed math path
- packed-prefill also has a device-backed `group_cuda_baseline` path for CUDA packed-prefill reads
- `PagedKVCache` can expose a device mirror so paged KV stays readable from the CUDA packed-prefill path
- `embedding`, `rmsnorm`, `rope`, and packed paged attention now have CUDA baseline paths, and `group_cuda_baseline` supports `baseline|auto|specialized` packed attention kernel modes for Phase 10A kernel specialization regression
- single-request paged full-prefill now routes CUDA-backed linear/GEMM work through a dedicated ModelRunner compute stream
- `qwen_infer` supports both `--tokens-json` and `--requests-json`
- `qwen_infer` now also exposes `--decode-cuda-graph-mode off|auto|force` for decode-only paged batch regression
- batch output includes per-request steps plus iteration traces
- batch trace now exposes `packed_prefill_execution_backend`, `packed_prefill_cuda_kernel_variant`, and `packed_prefill_cuda_kernel_fallback_reason`
- batch trace now also exposes `decode_cuda_graph_mode`, `decode_cuda_graph_used`, `decode_cuda_graph_cache_hit`, `decode_cuda_graph_captured`, `decode_cuda_graph_fallback_reason`, and `decode_cuda_graph_key_repr`
- the CLI now supports `serial|group|cuda` packed-prefill execution modes plus `baseline|auto|specialized` CUDA kernel-mode selection for Phase 10A regression
- current paged block size is fixed to `16` tokens

Phase 11A compatibility boundary:

- this phase extends the runtime along a `Qwen + Llama` decoder-only compatibility mainline
- compatibility is intentionally minimal and correctness-first; it does not aim to cover the
  broader HuggingFace Llama ecosystem in one step
- `toy_llama` is the preferred regression fixture because it exercises the shared runtime path
  without requiring a committed binary snapshot in the repository

Phase 11B decode CUDA graph boundary:

- decode-only paged iterations now route through an exact-shape decode graph planning path with
  warmup, capture, and cache-hit telemetry
- the current scope is intentionally limited to decode-only paged iterations; prefill-only,
  mixed, and packed-prefill iterations stay on eager execution and report an explicit fallback
- the current Phase 11B work does not add prefill CUDA graphs, packed-prefill CUDA graphs,
  quantization, or multi-GPU execution

Phase 11C/11D prefill CUDA graph boundary:

- prefill-only paged iterations now route through an exact-shape prefill graph planning path with
  warmup, capture, and cache-hit telemetry
- packed-prefill graph support now exists only for `PackedPrefillExecutionMode::kGroupCudaBaseline`
  on fully packed prefill-only iterations
- packed-prefill graph warmup keeps the eager packed execution path, while capture/cache-hit
  iterations use the graph-safe `compute_stream` device path
- mixed iterations, `continuous` backend prefill graphs, `serial_chunk_reuse` packed graphs,
  `group_prefill_math` packed graphs, quantization, and multi-GPU remain out of scope

## Resume / Interview Evidence

This repository now includes a dedicated project-packaging guide for resume wording, benchmark
methodology, and evidence boundaries:

- `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`
- `mytrue_vllm/docs/项目包装/designs/2026-06-01-enterprise-internal-inference-service-design.zh-CN.md`
- `mytrue_vllm/docs/项目包装/plans/2026-06-01-phase-e1-enterprise-service-shell-plan.zh-CN.md`

Phase E1 service-shell status:

- `qwen_infer` now supports request-level JSONL event streaming through `--stream-events-jsonl`
- `mytrue_vllm/service/` provides a thin `FastAPI` service shell, request store, short batch window, and engine bridge
- `mytrue_vllm/scripts/run_inference_service.py` starts a local HTTP ingress for internal text-generation integration
- the Phase E2 control-plane layer now adds request-status lookup, queued cancellation, queue timeout enforcement, and admission rejection counters
- the Phase E3 validation layer now adds service-level workload replay, client-observed latency aggregation, and report generation through `run_service_validation.ps1`
- the current service hot path now reuses a resident HuggingFace tokenizer for prompt encode / token decode instead of launching a fresh tokenize subprocess per request
- the Phase E4 execution path now supports `--service-engine-mode resident`, keeping a resident `qwen_infer` worker process alive across batches instead of cold-starting a new subprocess for every batch
- Phase E2 explicitly does **not** yet preempt an already-running `qwen_infer` subprocess batch

Current service bottleneck note:

- after resident tokenizer reuse, the dominant remaining service latency had been the per-batch `qwen_infer` cold start and model load cost; the resident worker path is the new mitigation path to compare against the earlier `oneshot` baseline

Current verified local evidence is centered on:

- `Qwen2.5-1.5B-Instruct`
- `RTX 3080 Ti`
- `FP16`
- mixed concurrent workloads driven by the checked-in benchmark harness

Some quickstart examples below still use the earlier `Qwen2.5-0.5B-Instruct` path from prior
phases. The checked-in resume/profiling evidence for the project-packaging track is based on
`Qwen2.5-1.5B-Instruct`.

Generated report outputs are written under:

- `mytrue_vllm/reports/resume_metrics/`
- `mytrue_vllm/reports/local_validation/`
- `mytrue_vllm/reports/nsys_hotspot/`
- `mytrue_vllm/reports/service_validation/`

The repository keeps the report-generation scripts and checked-in methodology, while
large local report artifacts, profiler traces, and model snapshots are intentionally
excluded from version control.

Generate a fresh end-to-end evidence bundle with one command:

```powershell
mytrue_vllm/scripts/run_interview_evidence_bundle.ps1 --% -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct
```

This command orchestrates:

- resume metrics generation
- local runtime validation
- service-level mixed sync / streaming replay validation
- Nsight summary collection unless `-SkipNsys` is set
- a bundle-level `bundle_summary.md` and `bundle_index.json`

Boundary reminder:

- `Qwen + Llama` compatibility can be presented as shared decoder-only runtime design
- `A100 80G`, `Llama-2-7B`, multi-GPU, and quantization results should not be claimed unless you
  regenerate matching evidence in this repository

## 1. Download the model

The local helper script downloads the required snapshot into `mytrue_vllm/models/`.

```powershell
uv run --no-project --with huggingface_hub python mytrue_vllm/scripts/download_qwen_snapshot.py --output-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct
```

## 2. Configure and build

Use `uv tool run --from cmake` because `cmake` is not assumed to be on `PATH` in this environment.

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
```

## 3. Generate tokenizer input and HuggingFace reference

```powershell
uv run --no-project --with transformers python mytrue_vllm/scripts/tokenize_qwen.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --prompt-file mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt --output-json mytrue_vllm/tmp_tokens.json
uv run --no-project --with transformers --with torch --with safetensors python mytrue_vllm/scripts/hf_reference_generate.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --output-json mytrue_vllm/tmp_reference.json --max-new-tokens 4
```

## 4. Run the runtime

Default path: `paged` backend.

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --max-new-tokens 4 --dump-steps-json mytrue_vllm/tmp_actual.json
uv run --no-project python mytrue_vllm/scripts/compare_next_token.py --expected mytrue_vllm/tmp_reference.json --actual mytrue_vllm/tmp_actual.json
```

Force the regression backend:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --max-new-tokens 4 --kv-cache-backend continuous --dump-steps-json mytrue_vllm/tmp_actual_continuous.json
```

Generate and run the Phase 11A `toy_llama` fixture:

```powershell
uv run --python 3.12 --no-project --with torch --with safetensors --with numpy --with packaging python mytrue_vllm/scripts/create_toy_llama_fixture.py --output-dir mytrue_vllm/tmp_toy_llama
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tmp_toy_llama --tokens-json mytrue_vllm/tmp_tokens.json --max-new-tokens 1 --dump-steps-json mytrue_vllm/tmp_toy_llama_actual.json
```

The dumped `steps` JSON now includes:

- `kv_cache_seq_len`
- `kv_cache_logical_block_count`
- `attention_backend`

Run chunked prefill for a single request:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --max-new-tokens 4 --prefill-chunk-tokens 8 --dump-steps-json mytrue_vllm/tmp_chunked.json
```

Run a mixed multi-request workload:

```json
{
  "requests": [
    {
      "request_id": "short",
      "token_ids": [1, 2, 3],
      "max_new_tokens": 2
    },
    {
      "request_id": "long",
      "token_ids": [4, 5, 6, 7],
      "max_new_tokens": 2,
      "arrival_iteration": 1
    }
  ]
}
```

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --dump-steps-json mytrue_vllm/tmp_batch.json
```

Emit incremental request-level events for service integration:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_qwen --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --stream-events-jsonl - --dump-steps-json mytrue_vllm/tmp_batch_events.json
```

Run the Phase E1 service shell:

```powershell
uv run --python 3.12 --no-project --with fastapi --with uvicorn --with transformers python mytrue_vllm/scripts/run_inference_service.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct --qwen-infer-bin E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe --service-engine-mode resident
```

Non-streaming request:

```powershell
curl -X POST http://127.0.0.1:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Hello CUDA\",\"max_new_tokens\":8,\"stream\":false}"
```

Streaming request:

```powershell
curl -N -X POST http://127.0.0.1:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Hello CUDA\",\"max_new_tokens\":8,\"stream\":true}"
```

Query request status:

```powershell
curl http://127.0.0.1:8000/requests/<request_id>
```

Cancel a queued request:

```powershell
curl -X POST http://127.0.0.1:8000/requests/<request_id>/cancel
```

Control-plane boundary:

- queued requests can be cancelled before batch dispatch
- queue wait can be timed out and counted in service metrics
- over-limit requests can be rejected before entering the batch window
- requests already in `prefill/decode` are observable but not yet preemptible in this phase

Run the Phase E3 service validation bundle:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_service_validation.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -QwenInferBin E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe
```

This produces:

- `workload.json`
- `requests.json`
- `service_metrics.json`
- `summary.json`
- `summary.md`

Switch the packed-prefill execution backend for A/B/C checks:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode serial --dump-steps-json mytrue_vllm/tmp_batch_serial.json
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode group --dump-steps-json mytrue_vllm/tmp_batch_group.json
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode cuda --dump-steps-json mytrue_vllm/tmp_batch_cuda.json
mytrue_vllm/build/Release/qwen_infer.exe --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode auto --dump-steps-json mytrue_vllm/tmp_batch_cuda_auto.json
```

Exercise decode-only CUDA graph telemetry on the batch path:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_qwen --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --decode-cuda-graph-mode auto --dump-steps-json mytrue_vllm/tmp_batch_decode_graph_auto.json
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_qwen --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 16 --prefill-chunk-tokens 8 --decode-cuda-graph-mode off --dump-steps-json mytrue_vllm/tmp_batch_decode_graph_off.json
```

Exercise prefill CUDA graph and packed-prefill CUDA graph telemetry on the batch path:

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_qwen --requests-json mytrue_vllm/tmp_requests.json --kv-cache-backend paged --max-running-requests 2 --max-batch-tokens 8 --prefill-chunk-tokens 4 --prefill-cuda-graph-mode auto --packed-prefill-execution-mode cuda --packed-prefill-cuda-graph-mode auto --dump-steps-json mytrue_vllm/tmp_batch_prefill_graph_auto.json
```

Batch output now includes:

- iteration-level `batch_kind`
- per-request `generated_token_ids`
- per-request `steps`
- iteration-level `decode_request_ids`
- iteration-level `decode_metadata_traces`
- iteration-level `prefill_chunks`
- iteration-level `released_blocks`
- per-trace `predicted_block_table`
- per-trace `actual_block_table`
- per-trace `reservation_added_block`
- per-trace `prediction_matches_actual`
- iteration-level `metadata_bytes`
- iteration-level `metadata_copy_count`
- iteration-level `device_buffer_resized`
- iteration-level `decode_request_count`
- iteration-level `prefill_chunk_count`
- iteration-level `packed_prefill_execution_backend`
- iteration-level `packed_prefill_cuda_kernel_variant`
- iteration-level `packed_prefill_cuda_kernel_fallback_reason`
- iteration-level `packed_prefill_device_path_enabled`
- iteration-level `kv_cache_device_mirror_used`
- iteration-level `device_bytes_h2d`
- iteration-level `device_bytes_d2h`
- iteration-level `device_transfer_bytes_are_lower_bounds`
- iteration-level `decode_cuda_graph_mode`
- iteration-level `decode_cuda_graph_used`
- iteration-level `decode_cuda_graph_cache_hit`
- iteration-level `decode_cuda_graph_captured`
- iteration-level `decode_cuda_graph_fallback_reason`
- iteration-level `decode_cuda_graph_key_repr`
- iteration-level `prefill_cuda_graph_mode`
- iteration-level `prefill_cuda_graph_used`
- iteration-level `prefill_cuda_graph_cache_hit`
- iteration-level `prefill_cuda_graph_captured`
- iteration-level `prefill_cuda_graph_fallback_reason`
- iteration-level `prefill_cuda_graph_key_repr`
- iteration-level `packed_prefill_cuda_graph_mode`
- iteration-level `packed_prefill_cuda_graph_used`
- iteration-level `packed_prefill_cuda_graph_cache_hit`
- iteration-level `packed_prefill_cuda_graph_captured`
- iteration-level `packed_prefill_cuda_graph_fallback_reason`
- iteration-level `packed_prefill_cuda_graph_key_repr`

Phase 5D boundary:

- `GPUWorker` still uses `metadata_stream_` for decode/prefill staging and hands staged metadata materialization to `compute_stream_` via `metadata_ready_event_`.
- `ModelRunner -> QwenModel` now provides paged chunked-prefill internal stream-aware overloads for `RunPrefillChunk(...)` / `ForwardPrefillChunkArgmax(...)`.
- This phase only covers staged prefill metadata D2H materialization plus the decode-side CUDA-backed linear/GEMM sub-chain reused inside chunked-prefill.
- This is still not full device-native prefill; `ForwardPrefillArgmax(...)`, `DecoderLayer::ForwardPrefill(...)`, `DecoderLayer::ForwardPrefillPaged(...)`, `ContinuousKVCache` prefill path, `embedding.cu`, `rmsnorm.cu`, `rope.cu`, `paged_attention.cu`, and `PagedKVCache::WriteToken(...)` remain outside scope.

Phase 6A boundary:

- `ModelRunner` now owns a dedicated internal compute stream for paged full-prefill.
- `RunPrefill(...) -> ForwardPrefillArgmax(...) -> ForwardPrefillPaged(...)` threads `cudaStream_t` through the paged full-prefill path.
- Stream ownership in this phase only covers CUDA-backed `RunLinearHost(...) + GEMM` work.
- This is still not full device-native prefill; `embedding`, `rmsnorm`, `rope`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside stream-native scope.

Phase 6B boundary:

- the default owned `ModelRunner::RunPrefill(prompt_token_ids, sequence_id)` path now stages a single full-prefill metadata entry through `ExecutionMetadataArena`
- full-prefill staging in this phase only covers control-plane metadata ownership; the mathematical full-prefill path still runs through `ForwardPrefillArgmax(...)`
- explicit `RunPrefill(..., nullptr, ...)` and `RunPrefill(..., external_stream, ...)` remain direct-path baselines for regression coverage
- this is still not full device-native prefill; `prompt_token_ids`, `embedding`, `rmsnorm`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside the staged/device-native scope

Phase 6C boundary:

- `BuildBatchExecutionContext(...)` now classifies each staged prefill span as `full` or `chunked`, but it does not change scheduler chunk sizing or expand the staged metadata schema.
- `GPUWorker::ExecuteIteration(...)` now routes whole-prompt prefill spans through `RunPrefill(..., compute_stream_, sequence_id)` while partial or continued spans keep using `RunPrefillChunk(...)`.
- batch `dump-steps-json` keeps the historical `prefill_chunks` field name, but each entry now includes `prefill_mode`, and each iteration now reports `full_prefill_count` plus `chunked_prefill_count`.
- this is still not token packing or full device-native prefill; `prompt_token_ids`, `embedding`, `rmsnorm`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside the staged/device-native scope.

Phase 7A boundary:

- batch iteration planning now exposes `packed_prefill_groups` while retaining `prefill_chunks` as a compatibility view
- `BatchMetadata`, `BatchExecutionContext`, and batch JSON now preserve packed-prefill group boundaries plus packed token offsets
- `GPUWorker` still follows a per-entry correctness-first prefill path over flat `prefill_entries`
- this is not yet true CUDA-side token packing or fused multi-request prefill execution; model math and kernels are unchanged in this phase
- `ExecutionMetadataArena::Stage()` and `metadata_copy_count` still reflect only decode/prefill metadata that is actually staged to device, excluding host-only packed indptr views

Phase 7B boundary:

- packed-prefill now advances through a real group-driven runtime path instead of remaining a trace-only control-plane shape
- packed metadata and packed token layout now enter device-visible staging before execution
- `GPUWorker` now prefers packed-prefill groups when they are present, while retaining legacy `prefill_entries` fallback coverage
- this still does not introduce a brand-new fused multi-request prefill kernel; Phase 7 closes with runtime-level packed-prefill execution, not final kernel fusion

Phase 10A boundary:

- paged chunked-prefill no longer replays the decode path token by token
- packed-prefill segments reuse the real chunked-prefill math path
- packed-prefill groups now execute through a real group-level packed math path
- packed-prefill now has a device-backed `group_cuda_baseline` path
- `group_cuda_baseline` now supports `baseline|auto|specialized` packed attention kernel modes
- paged KV can expose a device mirror for CUDA packed-prefill reads
- `embedding`, `rmsnorm`, `rope`, and packed paged attention now have CUDA baseline paths
- `LaunchPagedAttentionPackedPrefill(...)` now includes a specialized CUDA kernel plus fail-closed dispatch when specialization requirements are not met
- the runtime exposes `--packed-prefill-execution-mode serial|group|cuda` for regression, benchmark, and profiling
- batch trace / JSON / benchmark now expose `packed_prefill_cuda_kernel_variant` and `packed_prefill_cuda_kernel_fallback_reason`
- benchmark helper coverage is now aligned to Phase 10A through `benchmark_packed_prefill.py --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all`
- this phase completes the packed paged attention specialized-kernel step, not the final end-to-end fused-kernel stack; broader performance work remains out of scope

## 5. Observe block-boundary behavior

Use the lightweight inspection helper to simulate the current single-request paged allocator layout:

```powershell
uv run --no-project --with transformers python mytrue_vllm/scripts/inspect_paged_kv_layout.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --prompt-file mytrue_vllm/tests/fixtures/prompts/block_boundary.txt --max-new-tokens 16
```

This prints:

- prompt token length
- configured `block_tokens`
- reserved physical block capacity
- prefill and decode-time logical block counts
- logical-to-physical block table mapping at each step

Phase 10A benchmark helper:

```powershell
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json --output-json mytrue_vllm/tmp_phase10a_benchmark.json --packed-prefill-execution-mode cuda --packed-prefill-cuda-kernel-mode all
```

## 6. Run tests

All Python tests:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v
```

On this Windows setup, the HuggingFace reference helper can be more stable if we keep
`uv` offline and force the reference model onto CPU:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v
```

Phase 5D required integration tests:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

Additional paged integration coverage:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
```

Phase 6A focused checks:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_(decode_stream|prefill_chunk_stream|full_prefill_stream)"
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

For the full Phase 6A closeout matrix, keep those focused checks and the carried-forward paged Python integrations together:

- `test_default_paged_backend.py`
- `test_chunked_prefill_integration.py`
- `test_paged_decode_step.py`
- `test_full_prefill_matches_chunked_prefill.py`

C++ tests:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
```

Phase 6A focused C++ tests:

- `model_runner_decode_stream`
- `model_runner_prefill_chunk_stream`
- `model_runner_full_prefill_stream`

Phase 6B focused C++ checks:

- `execution_metadata_arena`
- `model_runner_full_prefill_stream`
- `model_runner_prefill_chunk_stream`
- `model_runner_decode_stream`
- `test_gpu_worker`

Phase 6C focused C++ checks:

- `test_batch_execution_context`
- `test_gpu_worker`

Phase 6C focused Python checks:

- `test_batched_full_prefill_path_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`

Phase 7A focused C++ checks:

- `scheduler`
- `batch_metadata`
- `test_batch_execution_context`
- `execution_metadata_arena`
- `test_gpu_worker`

Phase 7A focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_batched_full_prefill_path_integration.py`
- `test_request_block_reuse_integration.py`

Phase 7B focused C++ checks:

- `scheduler`
- `batch_metadata`
- `test_batch_execution_context`
- `execution_metadata_arena`
- `test_staged_prefill_metadata` (registered in `ctest` as `staged_prefill_metadata`)
- `test_gpu_worker`
- `llm_engine_batch`
- `model_runner_decode_stream`
- `model_runner_prefill_chunk_stream`
- `model_runner_full_prefill_stream`

Phase 7B focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_batched_full_prefill_path_integration.py`
- `test_request_block_reuse_integration.py`

Phase 10A focused C++ checks:

- `paged_attention`
- `model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `llm_engine_batch`

Phase 10A focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_packed_prefill_cuda_path_integration.py`

Phase 11A focused Python checks:

- `test_llama_toy_integration.py`

Phase 11B focused C++ checks:

- `cuda_graph_runner`
- `model_runner_decode_stream`
- `model_runner_full_prefill_stream`
- `test_gpu_worker`
- `llm_engine_batch`

Phase 11B focused Python checks:

- `test_decode_cuda_graph_integration.py`

Phase 11C/11D focused Python checks:

- `test_prefill_cuda_graph_integration.py`
- `test_packed_prefill_cuda_graph_integration.py`
- `test_packed_prefill_cuda_path_integration.py`

Additional Phase 10A helper regression:

- `test_benchmark_packed_prefill.py`

The full Phase 6C closeout matrix still needs the carried-forward regression coverage from earlier phases in addition to those focused checks:

- carried-forward C++: `model_runner_decode_stream`, `model_runner_prefill_chunk_stream`, `model_runner_full_prefill_stream`
- carried-forward Python: `test_chunked_prefill_integration.py`, `test_paged_decode_step.py`, `test_full_prefill_matches_chunked_prefill.py`

Earlier Phase 5D-focused C++ coverage also included:

- `test_runtime_base`
- `model_runner_decode_stream`
- `test_staged_decode_metadata`
- `test_staged_prefill_metadata`
- `model_runner_prefill_chunk_stream`
- `test_gpu_worker`

Phase 7A closeout matrix:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|execution_metadata_arena|test_gpu_worker|llm_engine_batch|model_runner_decode_stream|model_runner_prefill_chunk_stream|model_runner_full_prefill_stream"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

Phase 7B closeout matrix:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|execution_metadata_arena|test_staged_prefill_metadata|test_gpu_worker|llm_engine_batch|model_runner_decode_stream|model_runner_prefill_chunk_stream|model_runner_full_prefill_stream"
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "staged_prefill_metadata"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

Phase 7B closeout results from the 2026-04-29 run:

- primary C++ regex run: `9 / 9` registered tests passed (`scheduler`, `batch_metadata`, `test_batch_execution_context`, `execution_metadata_arena`, `test_gpu_worker`, `llm_engine_batch`, `model_runner_decode_stream`, `model_runner_prefill_chunk_stream`, `model_runner_full_prefill_stream`)
- supplemental C++ closeout command: `staged_prefill_metadata` passed `1 / 1`; the test is currently registered in `ctest` without the `test_` prefix, so it must be run explicitly to complete the Phase 7B C++ closeout command set
- Python integration closeout matrix: `5 / 5` passed
- accurate Phase 7 completion boundary: runtime-level packed-prefill execution is complete, while fused multi-request prefill kernels and deeper performance work remain out of scope

## 7. Historical Phase 5D Boundaries

The list below records the historical boundary as of Phase 5D. It is kept for
timeline context only and should not be read as the current project boundary.

Phase 5D intentionally did not include:

- token packing
- async batch metadata submission
- fused multi-request CUDA kernels
- quantization
- service packaging

Later phases have since advanced part of that backlog:

- runtime-level packed-prefill execution and token-packing runtime integration
  are now complete through Phase 7B
- fused multi-request prefill kernels, quantization, and service packaging
  remain out of scope here

## 8. Run the local validation suite

This suite targets the current local validation boundary:

- GPU: `RTX 3080Ti`
- precision: `FP16`
- primary model: `Qwen2.5-0.5B-Instruct`
- default workload strength: `medium`

Run the end-to-end local validation suite with the PowerShell entrypoint:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_local_validation.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct `
  -SkipNsys
```

Outputs are written under `mytrue_vllm/reports/local_validation/<timestamp>/` and include:

- `summary.json`
- `summary.md`
- `workloads.json`
- `memory_samples.json`
- `nsys_summary.json`

Read the report with these distinctions in mind:

- `locally verified results`: statements backed by the current `RTX 3080Ti` + `FP16` run.
- `results that need adjusted wording`: statements that should be narrowed to what the local run actually demonstrates.
- `claims still not verifiable as written on current hardware`: statements that cannot be claimed directly from the current local setup.

## 9. Run the Phase 13 resume metrics suite

This suite targets the Phase 13 resume metrics baseline:

- GPU: `NVIDIA GeForce RTX 3080 Ti`
- precision: `FP16`
- primary model: `Qwen/Qwen2.5-1.5B-Instruct`

Download the model snapshot before running the suite:

```powershell
uv run --python 3.12 --no-project --with huggingface_hub python mytrue_vllm/scripts/download_qwen_snapshot.py `
  --repo-id Qwen/Qwen2.5-1.5B-Instruct `
  --output-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct
```

Run the full resume metrics suite with the PowerShell entrypoint:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_resume_metrics.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -SkipNsys
```

Outputs are written under `mytrue_vllm/reports/resume_metrics/<timestamp>/` and include:

- `summary.json`
- `resume_mapping.json`
- `summary.md`
- `stability_sweep.json`
- `paged_vs_continuous.json`
- `continuous_vs_static.json`
- `packed_prefill_modes.json`
- `nsys_summary.json` when `-SkipNsys` is omitted and `nsys` is available

This suite is the canonical source for the Phase 13 resume metrics wording. When the suite or report phrasing changes, update this section first so the documented language stays aligned with the generated artifacts.
