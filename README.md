# mytrue_vllm

`mytrue_vllm` is a correctness-first, performance-oriented `C++/CUDA` LLM inference prototype that rebuilds key `vLLM`-style ideas on a single-node setup: paged KV cache management, iteration-level scheduling, chunked/packed prefill, CUDA Graph execution, and a resident inference worker for service integration.

The current repository is positioned as an enterprise-internal / research-oriented inference prototype rather than a public production platform. The strongest checked local evidence today is based on `Qwen2.5-1.5B-Instruct`, `FP16`, and `NVIDIA GeForce RTX 3080 Ti`.

## Why This Project

- Rebuild the core runtime path of a modern decoder-only serving engine from scratch in pure `C++/CUDA`, instead of treating `vLLM` as a black box.
- Tackle the two bottlenecks that matter most in high-concurrency inference: `KV-cache memory efficiency` and `dynamic scheduling efficiency`.
- Extend the runtime into a thin service prototype so the project reads as an end-to-end systems effort, not only a kernel or model-loading demo.

## Key Features

- `Paged KV-Cache`: physical-block allocation with per-sequence block tables for decode-time memory reuse.
- `Continuous Batching`: iteration-level request scheduling that mixes short and long prompts without static-batch head-of-line blocking.
- `Chunked Prefill`: prompt prefill can be split across iterations instead of monopolizing the batch.
- `Token Packing`: packed-prefill group execution reduces wasted padding work inside mixed-request batches.
- `CUDA Graph`: decode-only, prefill-only, and packed-prefill graph paths are available for the currently supported runtime shapes.
- `Qwen + Llama-compatible runtime shape`: real `Qwen` weight loading plus a `toy_llama` compatibility fixture on the same decoder-only runtime path.
- `Resident inference worker`: a thin `FastAPI` service shell can keep a resident `qwen_infer` subprocess alive instead of paying per-batch cold start cost.
- `Validation and benchmark tooling`: the repository includes local validation, resume-metrics generation, service replay validation, and profiling helpers.

## Verified Results

All numbers below come from checked local runs in this repository. Large model snapshots and generated report artifacts are intentionally excluded from version control, but the scripts that reproduce them are kept in-tree.

### Core Runtime Metrics

| Workload | Hardware / Model | Result |
| --- | --- | --- |
| Mixed 13-request concurrent replay | `RTX 3080 Ti` + `Qwen2.5-1.5B-Instruct` + `FP16` | `18.73 tokens/s` |
| Same workload | same setup | `TTFT 951.79 ms` |
| Same workload | same setup | `TPOT 272.88 ms/token` |
| Same workload, paged main path peak memory | same setup | `7263 MB` |
| Same workload, block slack ratio | same setup | `0.321` |
| Same workload vs static replay baseline | same setup | `+47.24% throughput` |

### Service Prototype Metrics

Resident worker validation used the same `RTX 3080 Ti + Qwen2.5-1.5B-Instruct` setup on a 4-request mixed sync / streaming replay workload.

| Mode | Request Throughput | Output Tokens/s | P50 Latency | Stream TTFT P50 |
| --- | --- | --- | --- | --- |
| `oneshot` | `0.066 req/s` | `0.183 tok/s` | `60159.339 ms` | `59138.015 ms` |
| `resident` | `0.255 req/s` | `0.701 tok/s` | `15642.534 ms` | `14718.272 ms` |
| Improvement | `+286.36%` | `+283.06%` | `-74.00%` | `-75.11%` |

### Notes on Evidence Boundaries

- These are `single-node` local results, not cluster-scale serving claims.
- `Qwen2.5-1.5B-Instruct` is the primary performance evidence path in this repository today.
- `Llama` support should be described as a shared decoder-only compatibility path with a `toy_llama` fixture unless you generate stronger hardware-specific evidence later.
- `A100 80G`, `Llama-2-7B`, `multi-GPU`, and `quantization` results should not be claimed from the current repository state without new evidence.

## Architecture Overview

```mermaid
flowchart LR
    Client[CLI / HTTP Request] --> Scheduler[Iteration-level Scheduler]
    Scheduler --> Metadata[BatchMetadata + ExecutionMetadataArena]
    Metadata --> Worker[GPUWorker]
    Worker --> Runner[ModelRunner]
    Runner --> Model[Decoder Layers]
    Model --> Kernels[CUDA Kernels / PagedAttention]
    Kernels <--> KV[PagedKVCache]

    Service[FastAPI Service Shell] --> Client
    Service --> Resident[Resident qwen_infer Worker Mode]
```

At a high level:

- the scheduler decides which requests enter decode, full prefill, chunked prefill, or packed-prefill execution on each iteration;
- host-side metadata is normalized into execution-ready structures and staged before GPU execution;
- `GPUWorker` chooses eager vs graph execution and hands the batch to `ModelRunner`;
- `ModelRunner` drives the shared decoder-only model path and paged / packed attention kernels;
- `PagedKVCache` is the long-lived memory substrate that makes iterative decode feasible without per-token reallocation.

## Quick Start

The examples below assume `PowerShell` on Windows, which matches the current validated environment.

### 1. Download a model snapshot

```powershell
uv run --python 3.12 --no-project --with huggingface_hub python scripts/download_qwen_snapshot.py `
  --repo-id Qwen/Qwen2.5-1.5B-Instruct `
  --output-dir models/Qwen2.5-1.5B-Instruct
```

### 2. Configure and build

```powershell
uv tool run --from cmake cmake -S . -B build
uv tool run --from cmake cmake --build build --config Release --target qwen_infer
```

### 3. Run a single-request inference path

```powershell
$model = "models/Qwen2.5-1.5B-Instruct"

uv run --python 3.12 --no-project --with transformers python scripts/tokenize_qwen.py `
  --model-dir $model `
  --prompt-file tests/fixtures/prompts/hello_cuda.txt `
  --output-json tmp_tokens.json

build/Release/qwen_infer.exe `
  --model-dir $model `
  --tokens-json tmp_tokens.json `
  --max-new-tokens 4 `
  --dump-steps-json tmp_actual.json
```

### 4. Run a mixed batch workload

```powershell
$model = "models/Qwen2.5-1.5B-Instruct"

build/Release/qwen_infer.exe `
  --model-dir $model `
  --requests-json tests/fixtures/requests/normalized_requests.json `
  --kv-cache-backend paged `
  --max-running-requests 2 `
  --max-batch-tokens 16 `
  --prefill-chunk-tokens 8 `
  --packed-prefill-execution-mode cuda `
  --packed-prefill-cuda-kernel-mode auto `
  --dump-steps-json tmp_batch.json
```

### 5. Run the HTTP service shell in resident mode

```powershell
uv run --python 3.12 --no-project --with fastapi --with uvicorn --with transformers python scripts/run_inference_service.py `
  --model-dir models/Qwen2.5-1.5B-Instruct `
  --qwen-infer-bin build/Release/qwen_infer.exe `
  --service-engine-mode resident
```

### 6. Reproduce validation bundles

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_local_validation.ps1 `
  -ModelDir models/Qwen2.5-0.5B-Instruct `
  -SkipNsys

powershell -ExecutionPolicy Bypass -File scripts/run_resume_metrics.ps1 `
  -ModelDir models/Qwen2.5-1.5B-Instruct `
  -SkipNsys

powershell -ExecutionPolicy Bypass -File scripts/run_service_validation.ps1 `
  -ModelDir models/Qwen2.5-1.5B-Instruct `
  -QwenInferBin build/Release/qwen_infer.exe
```

## Repository Guide

- [Docs index (Chinese)](docs/README.md)
- [Repository showcase notes (Chinese)](docs/项目包装/github_repository_showcase.zh-CN.md)
- [Framework overview](docs/框架总览/llm_implementation_framework.md)
- [Detailed framework walkthrough](docs/框架总览/mytrue_vllm_framework_overview_detailed.zh-CN.md)
- [Minimal usage guide](docs/框架总览/mytrue_vllm_minimal_usage.zh-CN.md)
- [Interview / evidence package](docs/项目包装/mytrue_vllm_interview_package.zh-CN.md)
- [Enterprise-internal inference service design](docs/项目包装/designs/2026-06-01-enterprise-internal-inference-service-design.zh-CN.md)
- [Resident engine worker design](docs/项目包装/designs/2026-06-01-phase-e4-resident-engine-worker-design.zh-CN.md)

## Scope and Non-Goals

### Current Scope

- Decoder-only inference runtime in `C++/CUDA`
- Real `Qwen2.5-0.5B` and `Qwen2.5-1.5B` weight loading
- Shared paged decode / prefill execution path
- Continuous batching and packed-prefill runtime integration
- Decode / prefill / packed-prefill CUDA Graph coverage for the currently supported batch shapes
- Single-node service prototype with resident worker mode and validation tooling

### Current Non-Goals

- No verified `multi-GPU` execution path in the current repository state
- No verified `quantization` pipeline in the current repository state
- No claim of a public-cloud production serving platform
- No claim of complete `Llama` ecosystem coverage beyond the repository's current compatibility fixture path
- No fully preemptive online service scheduler yet; running decode/prefill work is still observable but not preemptible in the current service phase

## Roadmap

- Dual-GPU resident worker replicas with service-level routing on multi-GPU local hardware
- Stronger `Llama` compatibility beyond the current shared decoder-only fixture path
- More complete service control-plane behavior for long-running and preemptible workloads
- Broader benchmark automation and profiling evidence generation
- Tighter packaging for interview / hiring / lab presentation workflows
