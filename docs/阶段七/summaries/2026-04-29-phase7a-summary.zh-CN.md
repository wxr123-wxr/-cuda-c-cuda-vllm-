# Qwen2.5-0.5B 第七阶段 A 成果记录

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Packed Prefill Shape / Closeout`

## 1. 阶段目标

Phase 7A 的目标是把 packed-prefill 的控制面形状补齐到 batch 主路径中，让 scheduler、batch metadata、execution context、iteration trace 与 batch JSON 都能稳定表达 grouped prefill span 与 packed token offset，为后续真正的 fused packed prefill execution 提供可验证的数据边界。

## 2. 实现范围与非目标

本阶段实现范围：

- `Scheduler` 产出 `packed_prefill_groups`，并保留 `prefill_chunks` 作为兼容视图。
- `BatchMetadata` 产出 `prefill_group_indptr` 与 `prefill_packed_token_indptr`。
- `BatchExecutionContext` 持有 packed-prefill execution groups 以及 host-side indptr 视图。
- `BatchExecutionContext::Validate()` 强制 group termination 与 packed token span invariant。
- `LLMEngine` iteration trace 与 `main.cpp` 的 batch `dump-steps-json` 输出 packed-prefill 相关字段。
- host-only packed indptr 不参与 `ExecutionMetadataArena::Stage()` 的 device staging；`SerializedMetadataBytes()` 与真实 staged bytes 对齐。
- 本阶段同时完成了与上述契约一致的测试清理与 closeout 文档收尾。

本阶段明确非目标：

- 不实现真正的 CUDA-side token packing。
- 不实现 fused multi-request prefill execution。
- 不修改模型数学路径与现有 prefill kernel 语义。
- 不让 host-only packed indptr 进入设备侧 metadata staging。

## 3. 本阶段完成的关键实现

- `scheduler`
  - batch iteration planning 已暴露 `packed_prefill_groups`，并继续导出旧的 `prefill_chunks` 兼容视图，便于现有 trace / JSON 消费方平滑过渡。
- `batch metadata`
  - `BatchMetadata` 现在显式携带 prefill group boundary 与 packed token offset 两类 indptr，控制面能表达 group 终止位置以及 packed token span。
- `execution context`
  - `BatchExecutionContext` 已具备 packed-prefill execution groups 与 host indptr 视图，并在 `Validate()` 中校验 group termination 与 packed token span invariant，避免 host 控制面悄悄失真。
- `trace / JSON`
  - `LLMEngine` iteration trace 已输出 `packed_prefill_group_count`、`packed_prefill_segment_count`、`packed_prefill_groups`。
  - `main.cpp` 的 batch `dump-steps-json` 已同步输出 packed-prefill 字段，形成 CLI 落盘契约。
- `test cleanup`
  - closeout 关注点已经围绕 packed-prefill trace、GPUWorker metadata trace、mixed batching、batched full-prefill path 与 request block reuse 做过对齐，确保文档里的矩阵与当前实现状态一致。

## 4. 当前阶段边界

- `GPUWorker` 仍按 flat `prefill_entries` 串行执行 correctness-first prefill，没有进入 fused packed path。
- `ExecutionMetadataArena::Stage()` 与 `metadata_copy_count` 只统计真实 staged 到 device 的 decode/prefill metadata，不包含 host-only packed indptr。
- 这意味着 Phase 7A 已把 packed-prefill 的“形状与可观测性”补齐，但还没有把 packed execution 真正推进到 device-native 实现。

## 5. 验证矩阵

### C++ closeout

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|execution_metadata_arena|test_gpu_worker|llm_engine_batch|model_runner_decode_stream|model_runner_prefill_chunk_stream|model_runner_full_prefill_stream"
```

### Python closeout

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

## 6. 验证结果

- C++ closeout matrix：`9 / 9` 通过
  - `scheduler`
  - `batch_metadata`
  - `test_batch_execution_context`
  - `execution_metadata_arena`
  - `test_gpu_worker`
  - `llm_engine_batch`
  - `model_runner_decode_stream`
  - `model_runner_prefill_chunk_stream`
  - `model_runner_full_prefill_stream`
- Python integration closeout matrix：`5 / 5` 通过
  - `test_packed_prefill_trace_integration.py`
  - `test_gpuworker_metadata_trace_integration.py`
  - `test_continuous_batching_mixed_requests.py`
  - `test_batched_full_prefill_path_integration.py`
  - `test_request_block_reuse_integration.py`

补充说明：

- 本次收尾矩阵中，`test_continuous_batching_mixed_requests.py` 与 `test_request_block_reuse_integration.py` 依然是耗时最长的两项，但结果保持稳定通过，说明 Phase 7A 的 packed-prefill shape 接入没有破坏既有 mixed batching 与 block reuse 行为。
- C++ closeout 同时覆盖了新的 packed-prefill 控制面形状、已有 metadata staging 统计语义，以及 carried-forward 的 stream / batch 回归路径。

## 7. 当前状态

结论：`Phase 7A Done`。

原因：

- 任务定义内要求的 packed-prefill shape 控制面能力已经全部落地，并与当前实现事实一致。
- 项目入口文档、docs 索引和阶段总结入口已经同步更新完成。
- Phase 7A closeout matrix 已按当前环境命令实跑，`9 / 9` C++ 与 `5 / 5` Python integration 全部通过。

若以后续性能阶段的标准来表述，本阶段也可以视为“控制面 Ready、执行面仍待推进”的里程碑；但对本阶段既定范围而言，当前状态已经是 Done，而不是仅 Ready。

## 8. 已知后续工作

- 推进真正的 fused packed prefill execution，而不是继续停留在 flat `prefill_entries` 串行执行。
- 设计并实现 device-native packed token layout 与对应 kernel 接口。
- 评估 host-only packed indptr 是否需要在后续阶段演进成 device-visible metadata，以及如何保持 `SerializedMetadataBytes()` 与 staging 统计语义清晰一致。
