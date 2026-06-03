# Phase 8 完整收尾总结

日期：2026-05-07

## 本阶段目标

本阶段的目标不是直接把工程宣称为“最终版高性能 CUDA fused kernel 已完成”，而是把 `Phase 8` 诚实收尾到一个 repo-native、可验证、可回归的完整状态：

- `8A`：单请求 `paged chunked-prefill` 进入真实 multi-token 数学路径。
- `8B`：`packed-prefill` 从按 `segment` 串行复用 chunk path，升级为真实的 `group-level packed math path`。
- `8C`：补齐 `serial/group` A/B execution mode、trace / JSON 可观测性、benchmark harness、profiling harness 和 closeout 文档。

## 已完成内容

### 1. packed paged prefill attention primitive

- 新增 `PackedPrefillAttentionMetadata` / `OwnedPackedPrefillAttentionMetadata`。
- 新增 `LaunchPagedAttentionPackedPrefill(...)`。
- `paged_attention` 回归验证了 packed 输出与“按 segment 分别跑 paged chunk-prefill 再拼接”的 baseline 一致。

### 2. group-level packed prefill 主链

- `DecoderLayer` 新增 `ForwardPrefillPagedPackedGroup(...)`。
- `QwenModel` 新增 `ForwardPackedPrefillGroupArgmax(...)`。
- `ModelRunner::RunPackedPrefillGroup(...)` 默认切到 `kGroupPrefillMath`。
- 同时保留 `kSerialChunkReuse` 作为 A/B regression baseline。

### 3. execution mode / trace / CLI

- 新增 `PackedPrefillExecutionMode`：
  - `kSerialChunkReuse`
  - `kGroupPrefillMath`
- `GenerationConfig -> LLMEngine -> GPUWorker -> ModelRunner` 已贯通。
- `qwen_infer` 新增：
  - `--packed-prefill-execution-mode serial`
  - `--packed-prefill-execution-mode group`
- batch trace / JSON 新增：
  - `packed_prefill_execution_backend`

### 4. benchmark / profiling harness

- 新增 `mytrue_vllm/scripts/benchmark_packed_prefill.py`
- 新增 `mytrue_vllm/scripts/profile_phase8_packed_prefill.ps1`

其中 benchmark harness 支持：

- `--model-dir`
- `--requests-json`
- `--output-json`
- `--packed-prefill-execution-mode serial|group|both`

profiling harness 会统一生成 `serial/group` 两组 `nsys profile` 命令模板。

## 本次实际 benchmark 产物

使用如下输入完成了一次真实 A/B 跑数：

- model：`mytrue_vllm/models/Qwen2.5-0.5B-Instruct`
- requests：`mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
- output：`mytrue_vllm/tmp_phase8_benchmark.json`

结果如下：

- `serial_chunk_reuse`
  - `elapsed_ms = 11237.98`
  - `generated_token_count = 4`
  - `tokens_per_s = 0.3559`
  - `iteration_count = 5`
  - `packed_prefill_iteration_count = 4`
  - `packed_prefill_token_count = 39`
  - `packed_prefill_group_execution_count = 4`
- `group_prefill_math`
  - `elapsed_ms = 10886.85`
  - `generated_token_count = 4`
  - `tokens_per_s = 0.3674`
  - `iteration_count = 5`
  - `packed_prefill_iteration_count = 4`
  - `packed_prefill_token_count = 39`
  - `packed_prefill_group_execution_count = 4`

这组数字的意义是：

- harness 已经可以稳定完成 `serial/group` A/B 对比。
- 当前 repo-native 的 `group_prefill_math` 在这组 fixture 上比 `serial_chunk_reuse` 更快。
- 这不是简历级的极限吞吐结论，只是当前工程阶段的可复现实验闭环。

## 验证状态

本阶段完成后，已经通过以下 focused checks：

### C++

- `paged_attention`
- `model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `llm_engine_batch`

### Python integration

- `test_full_prefill_matches_chunked_prefill.py`
- `test_batched_full_prefill_path_integration.py`
- `test_packed_prefill_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`

这些检查覆盖了：

- paged chunked-prefill 数学正确性
- packed group math path 与 serial baseline 语义一致
- execution mode / trace / JSON 暴露正确
- serial/group A/B 在 mixed workload 下生成结果一致

## Phase 8 完成边界

截至本总结，`Phase 8` 可以诚实地定义为：

- `paged chunked-prefill` 已脱离逐 token decode replay。
- `packed-prefill` 已脱离旧的 segment-serial 执行语义，进入真实 group-level packed math path。
- runtime / trace / CLI / benchmark / profiling / docs 已形成完整闭环。

## 明确未完成的内容

本阶段仍然没有完成，也没有宣称完成：

- 最终版 warp-specialized / block-specialized CUDA fused kernel
- CUDA Graph
- multi-GPU
- quantization
- Llama 全量支持
- 简历级极限吞吐数字复现

后续如果继续推进，这些内容应该进入新的性能深化阶段，而不是继续混在 `Phase 8` 的完成定义里。
