# Phase 8 Full Closeout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成整个第 8 阶段，把 packed-prefill 从 segment-serial chunk reuse 推进为真实的 group-level packed math path，并补齐 benchmark / profiling / closeout 文档。

**Architecture:** 先引入 packed-prefill attention metadata 与新的 packed paged attention primitive，再把 `DecoderLayer -> QwenModel -> ModelRunner` 的 packed execution 主链切到 group-level packed path。随后补 execution mode 开关、trace / JSON 可观测性、benchmark / profiling harness，最后完成 Phase 8 closeout matrix 与文档收尾。

**Tech Stack:** `C++17`, `CUDA Runtime`, existing `PagedKVCache`, `DecoderLayer`, `QwenModel`, `ModelRunner`, `GPUWorker`, `LLMEngine`, `ctest`, `uv`, `pytest`, PowerShell

---

> 约束说明 1：本阶段要完成整个第 8 阶段，但不把“最终 warp-specialized CUDA fused kernel / CUDA Graph / 多 GPU / 量化 / Llama 全量支持”混进来。  
> 约束说明 2：默认 packed-prefill execution mode 将切到 `group_prefill_math`，但必须保留 `serial_chunk_reuse` 作为 A/B 回归与 benchmark 基线。  
> 约束说明 3：所有 Python 命令继续使用 `uv`；Windows 上不要在同一 build 目录并行构建多个 CMake target。  
> 约束说明 4：当前目录没有 `.git` 时，所有 Commit 步骤统一按“若存在 `.git` 则提交，否则跳过”处理。  

## File Map

### Modify

- `mytrue_vllm/include/runtime/attention_metadata.h`
  - 新增 packed-prefill attention metadata 与 owned builder/view。
- `mytrue_vllm/include/kernels/launchers.h`
  - 声明 `LaunchPagedAttentionPackedPrefill(...)`。
- `mytrue_vllm/src/kernels/paged_attention.cu`
  - 实现 packed-prefill paged attention primitive。
- `mytrue_vllm/include/model/decoder_layer.h`
  - 新增 group-level packed prefill layer 入口。
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 实现 packed group layer 数学主链。
- `mytrue_vllm/include/model/qwen_model.h`
  - 新增 packed group prefill helper。
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 实现 packed group 主路径，并按 segment 回收 `ModelStepOutput`。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 新增 packed-prefill execution mode 与 group path 入口/观测字段。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 默认切换到 `group_prefill_math`，同时保留 `serial_chunk_reuse`。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 暴露 packed-prefill execution backend 观测字段。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 把 packed execution backend 写入 iteration result。
- `mytrue_vllm/include/engine/llm_engine.h`
  - `GenerationConfig` 新增 packed-prefill execution mode；batch trace 新增 backend 字段。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 透传 packed execution mode，记录 trace。
- `mytrue_vllm/src/main.cpp`
  - 解析 `--packed-prefill-execution-mode`，把新 trace 字段写入 JSON。
- `mytrue_vllm/tests/cpp/test_paged_attention.cpp`
  - 新增 packed-prefill attention primitive 回归。
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 验证 default packed path 进入 group-level math；serial/group A/B 保持一致。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 验证 GPUWorker packed execution backend、serial/group fallback 与默认 mode。
- `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 验证 batch trace 暴露 packed execution backend。
- `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
  - 验证 batch JSON 暴露 packed execution backend，默认 mode 为 group。
- `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 验证 packed trace 中的 execution backend。
- `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
  - 验证 serial/group mode 生成结果一致。
- `mytrue_vllm/README.md`
  - 记录完整 Phase 8 边界、benchmark/profiling harness 和 focused checks。
- `mytrue_vllm/docs/README.md`
  - 加入 Phase 8 完整设计 / 计划 / 总结入口。

### Create

- `mytrue_vllm/scripts/benchmark_packed_prefill.py`
  - 执行 serial/group A/B benchmark，输出对比 JSON。
- `mytrue_vllm/scripts/profile_phase8_packed_prefill.ps1`
  - 生成 Nsight Systems profiling 命令模板。
- `mytrue_vllm/docs/阶段八/summaries/2026-05-07-phase8-full-closeout-summary.zh-CN.md`
  - 记录完整第 8 阶段的最终收尾结果。

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`

> 说明：完整第 8 阶段不改变 packed group 的外部 planning contract，也不重新设计 staged metadata arena；重点只在 packed group 的内部数学主链、A/B 切换与 benchmark/profiling 闭环。

## Task 1: Add Packed Prefill Attention Metadata and Primitive

**Files:**
- Modify: `mytrue_vllm/include/runtime/attention_metadata.h`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Test: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`

- [ ] **Step 1: 先写 packed-prefill attention 的失败回归**

在 `mytrue_vllm/tests/cpp/test_paged_attention.cpp` 新增一个最小 packed case：

- segment A: `chunk_start = 0, chunk_len = 2`
- segment B: 先构造 prefix，再追加 `chunk_start = 2, chunk_len = 2`
- 把两个 segment 的 query 拼成一段 packed q
- 断言新 primitive 输出等于“分别调用 `LaunchPagedAttentionPrefill(...)` 后再拼接”的 baseline

至少显式加入：

```cpp
if (packed_output != expected_output) {
  throw std::runtime_error("packed paged prefill attention should match the per-segment baseline");
}
```

- [ ] **Step 2: 跑红灯，确认新 primitive 尚不存在**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
```

Expected:

- 编译失败，报错落在：
  - `LaunchPagedAttentionPackedPrefill(...)` 未声明或未定义
  - 或 `PackedPrefillAttentionMetadata` 未声明

- [ ] **Step 3: 在 attention metadata 与 paged attention 中补齐 packed primitive**

在 `mytrue_vllm/include/runtime/attention_metadata.h` 新增：

```cpp
struct PackedPrefillAttentionMetadata {
  const std::int32_t* query_segment_ids = nullptr;
  const std::int32_t* query_positions = nullptr;
  const std::int32_t* segment_block_tables = nullptr;
  const std::int32_t* segment_block_table_indptr = nullptr;
  std::int32_t packed_token_count = 0;
  std::int32_t num_segments = 0;
};
```

在 `mytrue_vllm/include/kernels/launchers.h` 声明：

```cpp
void LaunchPagedAttentionPackedPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const PackedPrefillAttentionMetadata& attention_metadata,
    TensorView output);
```

在 `mytrue_vllm/src/kernels/paged_attention.cu` 实现：

- packed token `i` 先定位 `segment_id`
- 再用 `segment_block_table_indptr` 找到对应 block table slice
- 只累计 `0..query_positions[i]` 的 prefix + chunk K/V
- 输出 shape 与 packed q 完全对齐

- [ ] **Step 4: 跑 focused C++ test，确认 packed attention primitive 绿灯**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `paged_attention` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/attention_metadata.h `
          mytrue_vllm/include/kernels/launchers.h `
          mytrue_vllm/src/kernels/paged_attention.cu `
          mytrue_vllm/tests/cpp/test_paged_attention.cpp
  git commit -m "feat: add packed paged prefill attention primitive"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Implement Group-Level Packed Prefill Math Path

**Files:**
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Test: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 先写默认 packed group 进入 group-level math path 的失败回归**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 为 `RunPackedPrefillGroup(...)` 增补：

- default mode 下，packed group 不再只是旧 serial path
- serial/group 两条 mode 产出的 `argmax_token_id`、`processed_tokens`、`kv_cache_seq_len`、`kv_cache_logical_block_count` 一致

至少保留：

```cpp
if (group_mode_output.argmax_token_id != serial_mode_output.argmax_token_id) {
  throw std::runtime_error("group packed prefill output should match serial baseline");
}
```

- [ ] **Step 2: 跑红灯，确认当前 default packed path 仍缺少 group-level 主链**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

- 断言失败，表现为：
  - default path 仍是旧的 segment-serial 路径
  - 或 group/serial A/B 对比所需的观测字段缺失

- [ ] **Step 3: 在 DecoderLayer / QwenModel / ModelRunner 中落地 group-level packed path**

在 `DecoderLayer` 新增 packed group 入口，例如：

```cpp
void ForwardPrefillPagedPackedGroup(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const PackedPrefillAttentionMetadata& attention_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const;
```

在 `QwenModel` 新增：

```cpp
std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
    const std::vector<PackedPrefillSegmentExecutionInput>& segments,
    const std::vector<std::int32_t>& packed_token_ids,
    const std::vector<std::int32_t>& packed_token_positions,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream);
```

核心要求：

- 整个 packed group 只做一次 packed hidden-state 主链
- 每层统一做 `QKV / RoPE / WriteToken / packed attention / o_proj / MLP`
- 最后按 segment 抽取最后 token hidden，构造每个 `ModelStepOutput`

`ModelRunner::RunPackedPrefillGroup(...)` 要从：

- `for segment -> ForwardPrefillChunkTokensArgmax(...)`

切到：

- `ForwardPackedPrefillGroupArgmax(...)`

- [ ] **Step 4: 跑 focused C++ tests，确认 group-level packed path 成立**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream|paged_attention"
```

Expected:

- `model_runner_prefill_chunk_stream` PASS
- `paged_attention` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/model/decoder_layer.h `
          mytrue_vllm/src/model/decoder_layer.cpp `
          mytrue_vllm/include/model/qwen_model.h `
          mytrue_vllm/src/model/qwen_model.cpp `
          mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/src/runtime/model_runner.cpp `
          mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp
  git commit -m "feat: add group-level packed prefill math path"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Add Execution Mode Switch, Trace, and End-to-End Coverage

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Test: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Test: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Test: `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
- Test: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
- Test: `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`

- [ ] **Step 1: 先写 execution mode / trace 的失败回归**

把 C++ / Python 断言升级为：

- default mode == `group_prefill_math`
- JSON / iteration trace 中暴露 `packed_prefill_execution_backend`
- 切回 `serial_chunk_reuse` 时，生成结果与 default mode 一致

至少加入：

```cpp
if (first_iteration.packed_prefill_execution_backend != "group_prefill_math") {
  throw std::runtime_error("batch trace should expose the default packed prefill execution backend");
}
```

以及：

```python
assert target_iteration["packed_prefill_execution_backend"] == "group_prefill_math"
```

- [ ] **Step 2: 跑红灯，确认 trace / CLI mode 尚未补齐**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
```

Expected:

- C++ 或 Python 失败，表现为：
  - 新 trace 字段缺失
  - 默认 mode 仍不可观测
  - serial/group A/B 切换不可用

- [ ] **Step 3: 补 execution mode、trace 和 CLI**

新增 execution mode，例如：

```cpp
enum class PackedPrefillExecutionMode : std::int32_t {
  kSerialChunkReuse = 0,
  kGroupPrefillMath = 1,
};
```

补齐这些链路：

- `GenerationConfig`
- `LLMEngine -> GPUWorker -> ModelRunner`
- `main.cpp` CLI:

```text
--packed-prefill-execution-mode serial
--packed-prefill-execution-mode group
```

默认值：

- `group`

同时在 batch trace / JSON 新增：

```text
packed_prefill_execution_backend
```

- [ ] **Step 4: 跑 focused C++ / Python checks**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_gpu_worker|llm_engine_batch|model_runner_prefill_chunk_stream|paged_attention"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- `test_gpu_worker` PASS
- `llm_engine_batch` PASS
- `model_runner_prefill_chunk_stream` PASS
- `paged_attention` PASS
- 3 条 Python integration 全部 PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/src/runtime/model_runner.cpp `
          mytrue_vllm/include/runtime/gpu_worker.h `
          mytrue_vllm/src/runtime/gpu_worker.cpp `
          mytrue_vllm/include/engine/llm_engine.h `
          mytrue_vllm/src/engine/llm_engine.cpp `
          mytrue_vllm/src/main.cpp `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp `
          mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp `
          mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py `
          mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py
  git commit -m "feat: expose packed prefill execution mode and trace"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Add Benchmark and Profiling Harness

**Files:**
- Create: `mytrue_vllm/scripts/benchmark_packed_prefill.py`
- Create: `mytrue_vllm/scripts/profile_phase8_packed_prefill.ps1`

- [ ] **Step 1: 先为 benchmark harness 写最小 smoke 需求**

本任务不要求先写 pytest，但要求脚本至少支持：

- `--model-dir`
- `--requests-json`
- `--output-json`
- `--packed-prefill-execution-mode serial|group|both`

benchmark 输出 JSON 至少包含：

```json
{
  "runs": [
    {
      "packed_prefill_execution_backend": "serial_chunk_reuse",
      "elapsed_ms": 0.0,
      "generated_token_count": 0,
      "tokens_per_s": 0.0
    }
  ]
}
```

- [ ] **Step 2: 实现 benchmark 脚本与 profiling 脚本**

`benchmark_packed_prefill.py` 要：

- 调 `qwen_infer.exe`
- 分别跑 `serial` / `group`
- 读取 dump-steps-json
- 统计 elapsed time、generated tokens、tokens/s、iteration count

`profile_phase8_packed_prefill.ps1` 要：

- 统一 `qwen_infer.exe` 参数
- 给出 `nsys profile` 的 serial/group 两组命令模板
- 允许自定义输出目录

- [ ] **Step 3: 跑 benchmark harness 做一次实测**

Run:

```powershell
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project python mytrue_vllm/scripts/benchmark_packed_prefill.py `
  --model-dir mytrue_vllm/models/Qwen2.5-0.5B-Instruct `
  --requests-json mytrue_vllm/tests/fixtures/requests/mixed_short_long.json `
  --output-json mytrue_vllm/tmp_phase8_benchmark.json `
  --packed-prefill-execution-mode both
```

Expected:

- 脚本成功输出 comparison JSON
- `runs` 中同时包含 `serial_chunk_reuse` 和 `group_prefill_math`

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/scripts/benchmark_packed_prefill.py `
          mytrue_vllm/scripts/profile_phase8_packed_prefill.ps1
  git commit -m "feat: add phase 8 packed prefill benchmark harness"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 5: Close Out Phase 8

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段八/summaries/2026-05-07-phase8-full-closeout-summary.zh-CN.md`

- [ ] **Step 1: 更新 README 中完整 Phase 8 的边界**

在 `mytrue_vllm/README.md` 增加：

```text
Phase 8 complete boundary:

- paged chunked-prefill uses the real multi-token math path.
- packed-prefill groups now use a real group-level packed math path.
- the runtime exposes serial/group packed prefill execution modes for A/B regression and benchmark.
- benchmark / profiling harness is present, but this is still not the final warp-specialized CUDA fused kernel phase.
```

并补 focused checks：

```text
Phase 8 focused C++ checks:
- paged_attention
- model_runner_prefill_chunk_stream
- test_gpu_worker
- llm_engine_batch

Phase 8 focused Python checks:
- test_full_prefill_matches_chunked_prefill.py
- test_batched_full_prefill_path_integration.py
- test_packed_prefill_trace_integration.py
- test_continuous_batching_mixed_requests.py
```

- [ ] **Step 2: 更新 docs 索引并写完整 Phase 8 总结**

在 `mytrue_vllm/docs/README.md` 新增：

- `2026-05-07-phase8-full-closeout-design.zh-CN.md`
- `2026-05-07-phase8-full-closeout-plan.zh-CN.md`
- `2026-05-07-phase8-full-closeout-summary.zh-CN.md`

总结文档至少包含：

- 8A / 8B / 8C 的准确边界
- packed group math path 的完成情况
- A/B benchmark / profiling harness
- 实跑 closeout matrix
- 仍未完成的“真正最终 CUDA fused kernel / 更深 device-native 性能阶段”边界

- [ ] **Step 3: 跑完整 Phase 8 closeout matrix**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- C++ focused closeout 全部 PASS
- 4 条 Python integration 全部 PASS
- benchmark harness 已有一份实跑结果
- 文档中对“Phase 8 complete != 最终 warp-specialized CUDA fused kernel”边界保持准确

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md `
          mytrue_vllm/docs/阶段八/summaries/2026-05-07-phase8-full-closeout-summary.zh-CN.md
  git commit -m "docs: close out phase 8"
} else {
  Write-Host "Skip commit: .git not present"
}
```
