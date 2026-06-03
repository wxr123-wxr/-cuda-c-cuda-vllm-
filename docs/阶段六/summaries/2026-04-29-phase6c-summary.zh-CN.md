# Qwen2.5-0.5B 第六阶段 C 成果记录

> 日期：2026-04-29
> 范围：`mytrue_vllm/`
> 主题：`Batched Full-Prefill Main Path`

## 1. 已完成能力

- `BuildBatchExecutionContext(...)` 已能在不改 `Scheduler`、不扩 staged metadata schema 的前提下，为 batch prefill span 推导 `PrefillExecutionMode`，区分 `full` 与 `chunked`。
- `GPUWorker::ExecuteIteration(...)` 已支持按 mode 分流 whole-prompt prefill 与 continued/partial prefill：
  - whole-prompt span 走 `RunPrefill(..., compute_stream_, sequence_id)`
  - partial / continued span 继续走 `RunPrefillChunk(...)`
- `LLMEngine` 的 iteration trace 已新增 `prefill_mode`、`full_prefill_count`、`chunked_prefill_count`，并保持 `prefill_chunks` 与 `prefill_chunk_count` 旧字段名不变，完成兼容扩展。
- batch `dump-steps-json` 已稳定暴露 Phase 6C 新契约：
  - `prefill_chunks[].prefill_mode`
  - `iterations[].full_prefill_count`
  - `iterations[].chunked_prefill_count`
- C++ / Python 回归测试已从“只校验标签字段”升级为“校验真实分流行为”，会检查 `attention_backend` 与 `processed_tokens`，确保 full-prefill 没有悄悄退化回 chunked path。
- batch 路径下 `max_new_tokens == 0` 的请求不再创建并遗留 paged sequence；`GenerateBatch(...)` 现在会为这类请求使用 `sequence_id = -1`，避免 sequence 生命周期泄漏。
- 项目入口文档与阶段文档索引已补齐 Phase 6C 边界、focused checks、完整 closeout matrix 与阶段总结入口。

## 2. 本阶段新增验证

- 新增 C++ 回归测试：`tests/cpp/test_llm_engine_batch.cpp`
- 强化 C++ 回归测试：
  - `tests/cpp/test_batch_execution_context.cpp`
  - `tests/cpp/test_gpu_worker.cpp`
- 新增 Python 集成回归：`tests/python/test_batched_full_prefill_path_integration.py`
- 强化 Python 集成回归：
  - `tests/python/test_gpuworker_metadata_trace_integration.py`

其中 Phase 6C focused C++ 回归覆盖：

- full / chunked prefill mode 推导正确性
- `GPUWorker` 对 full-prefill 与 chunked-prefill 的真实分流行为
- zero-token batch request 不遗留 live paged sequence

其中 Phase 6C focused Python 集成覆盖：

- batch 主路径下 `full` 与 `chunked` prefill 的 trace 区分
- iteration 级 `full_prefill_count` / `chunked_prefill_count` 契约落盘
- 混合长短文本 workload 下的 batch 行为与 metadata trace 稳定性

## 3. 关键验证命令

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "llm_engine_batch|test_batch_execution_context|test_gpu_worker|model_runner_full_prefill_stream|model_runner_prefill_chunk_stream|model_runner_decode_stream"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

## 4. 验证结果

- C++ closeout matrix：`6 / 6` 通过
- Python integration closeout matrix：`8 / 8` 通过

补充说明：

- Phase 6C 的最终收尾验证不仅包含 focused checks，也带上了 Phase 6A / 6B / 5D 延续下来的 carried-forward 覆盖，确保 full-prefill batch main path 接入后没有把既有 paged prefill / decode 行为打回去。
- zero-token batch sequence 泄漏问题采用了明确的 TDD 红绿闭环验证：
  - 修复前 `llm_engine_batch` 失败
  - 修复后 `llm_engine_batch` 与相关 batch 回归全部转绿

## 5. 本阶段明确未做的内容

- 未实现 token packing
- 未重写 `Scheduler` admission / chunk sizing 策略
- 未扩展 `BatchMetadata` / `ExecutionMetadataArena` 的 staged schema
- 未把 batch full-prefill 推进到 full device-native prefill kernel
- 未改动 `embedding`、`rmsnorm`、`dense attention`、`PagedKVCache::WriteToken(...)` 的数学与 kernel 语义
- 未引入 Llama 多架构支持；当前仍以 Qwen 路径为主

## 6. 建议的下一步

- 在 Phase 6C 主链稳定的基础上，优先推进 token packing，把 batch 内部的 padding 浪费进一步挤掉。
- 继续把 full-prefill / batch metadata 的控制面往 device-native 方向推进，减少 CPU 参与度与 host-device 往返。
- 如果目标回到最初的高性能项目表述，后续还需要补上更完整的 profiling / benchmark 证据链，包括 Nsight Systems 剖析、吞吐与延迟基线，以及更接近目标项目的高并发压测场景。
