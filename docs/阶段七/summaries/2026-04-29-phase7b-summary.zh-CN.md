# Qwen2.5-0.5B 第七阶段 B 成果记录

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Packed Prefill Execution / Phase 7 Closeout`

## 1. 7B 目标

Phase 7B 的目标是把 Phase 7A 已完成的 packed-prefill 控制面形状，推进为真实的 runtime-level packed-prefill execution 主链，并以此完成整个阶段七的准确收尾。

本阶段的完成标准是：

- `GPUWorker` / `ModelRunner` 真实按 `packed_prefill_groups` 进入执行路径。
- packed metadata 与 packed token layout 进入 device-visible staging。
- engine trace、batch JSON、C++/Python 回归都能证明 packed execution 已真实发生。

## 2. 7B 范围与非目标

本阶段实现范围：

- `BatchExecutionContext`、`ExecutionMetadataArena`、`staged_prefill_metadata` 补齐 packed metadata / packed token layout 的 device-visible staging。
- `GPUWorker` 在存在 packed groups 时优先执行 packed-prefill groups，同时保留 legacy `prefill_entries` fallback。
- `ModelRunner` 提供 `RunPackedPrefillGroup(...)`，以 group-driven orchestration 复用现有 correctness-first 数学路径。
- `LLMEngine` trace 与 `dump-steps-json` 暴露 `packed_prefill_execution_used`、`packed_prefill_group_execution_count`、`packed_prefill_token_count`。
- 文档入口、focused checks、closeout matrix 与阶段七完成边界全部收口。

本阶段明确非目标：

- 不把 7B 表述成全新的 fused multi-request prefill kernel 阶段。
- 不在本轮重写 `QwenModel` / `DecoderLayer` 数学主链为更激进的 fused prefill kernel。
- 不把 benchmark 极限性能、CUDA Graph、多 GPU、多模型支持并入阶段七完成定义。

## 3. 本轮完成的关键实现

- packed-prefill 不再只是 host-side trace shape；它现在已经成为 `GPUWorker -> ModelRunner` 的真实 group-driven runtime path。
- packed metadata 与 packed token layout 已进入 device-visible staging，因此 packed groups 不再只是 host-only 记账结构。
- `GPUWorker` 现在优先消费 packed-prefill groups；不满足 packed 条件时仍保留 legacy fallback 作为回归基线。
- `LLMEngine` 与 batch JSON 现在能直接区分“有 packed shape”与“packed execution 实际被执行”。
- 阶段七的 closeout 文档已同步更新为 7B 边界，而不是停留在 7A 的 shape-only 结论。

## 4. Closeout Matrix

### C++ closeout

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|execution_metadata_arena|test_staged_prefill_metadata|test_gpu_worker|llm_engine_batch|model_runner_decode_stream|model_runner_prefill_chunk_stream|model_runner_full_prefill_stream"
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "staged_prefill_metadata"
```

说明：

- 按要求实跑的 regex 中包含 `test_staged_prefill_metadata`。
- 当前 `ctest` 注册名实际为 `staged_prefill_metadata`，所以完整的 Phase 7B C++ closeout matrix 需要同时执行上面两条命令。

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

## 5. 当前验证结果

本节结果全部来自 2026-04-29 当天的实跑。

- C++ primary closeout regex：`9 / 9` 通过
  - `scheduler`
  - `batch_metadata`
  - `test_batch_execution_context`
  - `execution_metadata_arena`
  - `test_gpu_worker`
  - `llm_engine_batch`
  - `model_runner_decode_stream`
  - `model_runner_prefill_chunk_stream`
  - `model_runner_full_prefill_stream`
- C++ supplemental closeout command：`1 / 1` 通过
  - `staged_prefill_metadata`
- Python integration closeout matrix：`5 / 5` 通过
  - `test_packed_prefill_trace_integration.py`
  - `test_gpuworker_metadata_trace_integration.py`
  - `test_continuous_batching_mixed_requests.py`
  - `test_batched_full_prefill_path_integration.py`
  - `test_request_block_reuse_integration.py`

补充观察：

- `test_continuous_batching_mixed_requests.py` 与 `test_request_block_reuse_integration.py` 仍然是本轮最耗时的两项 Python integration，但结果保持通过，说明 packed execution 接入没有破坏 mixed batching 与 block reuse 的既有行为。
- C++ 主矩阵的唯一命名差异来自 `staged_prefill_metadata` 的 `ctest` 注册名没有携带 `test_` 前缀，而不是测试失败。

## 6. “阶段七完成”的准确边界

结论：`Phase 7 Done`，但必须按下面的边界理解。

已经完成的是：

- runtime-level packed-prefill execution 已成立。
- packed metadata / packed token layout 已进入 device-visible staging。
- `GPUWorker` 优先走 packed groups，同时保留 legacy fallback。
- trace / JSON / 测试 / 文档都能证明 packed path 真实被执行。

仍未完成的是：

- 全新 fused multi-request prefill kernel。
- 更激进的 packed prefill 数学融合与 kernel 级性能重写。
- 以极限吞吐为目标的 profiling、benchmark 与后续性能专题。

因此，阶段七完成的准确含义是：token packing 已经从 control-plane shape 走到 runtime execution 主链；它不是“最终 fused kernel 已完成”的同义词。

## 7. 后续仍未完成的性能专题

- 设计并实现真正的 fused multi-request prefill kernel。
- 评估 packed token layout 与模型层 / attention kernel 的更深度融合。
- 做更系统的 profiling、benchmark 与回归性能基线。
- 视后续阶段需要，再讨论更复杂的多 group packing admission、overlap 和吞吐优化。
