# Phase 8A 成果记录：真实的 Paged Chunked-Prefill 数学路径

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Paged Chunked-Prefill Math Path / Phase 8A`

## 1. 8A 目标

Phase 8A 的目标，是把阶段七仍然保留的 “decode-loop replay” 语义继续推进为真实的 multi-token prefill 数学路径。

本阶段完成标准是：

- `QwenModel::ForwardPrefillChunkArgmax(...)` 在 paged backend 下不再逐 token 调 decode path。
- `DecoderLayer` 具备真实的 paged chunked-prefill 执行入口。
- `ModelRunner::RunPackedPrefillGroup(...)` 不再逐 token replay，而是按 segment 复用真实 chunk prefill path。
- C++ / Python 回归、trace 与文档都能证明 packed/chunked prefill 已进入 `paged_prefill` 语义。

## 2. 本阶段完成了什么

- 新增 `LaunchPagedAttentionPrefill(...)`，让 attention 直接从 paged KV cache pool + block table 读取 prefix/chunk K/V，并支持 chunk 内 causal growth。
- `DecoderLayer` 新增 `ForwardPrefillPagedChunk(...)`，执行 `RMSNorm -> QKV -> RoPE -> 写 chunk K/V -> paged prefill attention -> o_proj/residual/MLP`。
- `QwenModel` 现在提供 `ForwardPrefillChunkTokensArgmax(...)`，单请求 chunked prefill 与 packed segment 都能复用同一条 chunk-token helper。
- `RunPackedPrefillGroup(...)` 已从逐 token `PredictAppendTokenSlot(...) + RunDecodeStep(...)` 切换为按 segment 切片 token，再走真实 chunk prefill path。
- `GPUWorker` 外部 contract 未改变，但 packed-prefill execution 产出的 `attention_backend` 已随新路径切换为 `paged_prefill`。

## 3. 关键语义边界

已经成立的边界：

- paged chunked-prefill 不再回退到 token-by-token decode replay。
- packed-prefill segment 现在复用真实的 chunked-prefill 数学路径。
- `processed_tokens` 继续表示 absolute chunk end。
- `actual_decode_*` 继续保持“最终 appended token state”语义，以兼容既有回归。

明确未做的内容：

- brand-new fused multi-request prefill kernel
- 多 request 共享一个 attention kernel launch 的真正 fusion
- 更激进的 kernel-level 性能重写

因此，Phase 8A 的准确含义是：我们已经把 paged chunked / packed prefill 的数学主链补齐，但这仍不是最终版 fused multi-request packed prefill。

## 4. Closeout Matrix

### C++ closeout

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
```

### Python closeout

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
```

## 5. 当前验证结果

本节结果全部来自 2026-04-29 当天的实跑。

- C++ closeout regex：`4 / 4` 通过
  - `paged_attention`
  - `model_runner_prefill_chunk_stream`
  - `test_gpu_worker`
  - `llm_engine_batch`
- Python integration closeout matrix：`3 / 3` 通过
  - `test_full_prefill_matches_chunked_prefill.py`
  - `test_batched_full_prefill_path_integration.py`
  - `test_packed_prefill_trace_integration.py`

补充说明：

- `test_model_runner_prefill_chunk_stream` 额外补齐了 `chunk_start > 0` 的 direct regression，避免 `processed_tokens == absolute chunk end` 只被 `chunk_start == 0` 间接覆盖。
- `test_gpu_worker` 与两条 batch/packed Python integration 现在都直接要求 packed/chunked prefill steps 报告 `paged_prefill`，从 trace 层证明旧 decode-loop contract 已被替换。

## 6. 后续仍未完成的专题

- fused multi-request prefill kernel
- 更深层的 packed token layout 与 kernel 融合
- 更系统的 profiling / benchmark / 吞吐优化
- 未来阶段的 CUDA Graph、多 GPU、量化与更完整 serving 能力
