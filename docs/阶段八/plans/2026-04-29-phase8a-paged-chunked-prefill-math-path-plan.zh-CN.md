# Phase 8A Paged Chunked-Prefill Math Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 paged backend 下的 chunked prefill 与 packed-prefill segment 从 decode-step loop 推进为真实的 multi-token prefill 数学路径。

**Architecture:** 先在 kernel / layer 层新增 `paged chunked-prefill attention` 的 correctness-first 实现，再让 `QwenModel::ForwardPrefillChunkArgmax(...)` 走这条真实 chunk path，最后把 `ModelRunner::RunPackedPrefillGroup(...)` 的 segment 执行从逐 token decode replay 切换成复用新的 chunk prefill helper。外部调度、metadata staging、packed group contract 保持不变。

**Tech Stack:** `C++17`, `CUDA Runtime`, existing `PagedKVCache`, `DecoderLayer`, `QwenModel`, `ModelRunner`, `GPUWorker`, `ctest`, `uv`, `pytest`

---

> 约束说明 1：本阶段不做 fused multi-request prefill kernel；segment 之间仍允许串行，只要求每个 segment 自己进入真实 multi-token prefill math path。  
> 约束说明 2：本阶段不重写 full-prefill 主链；重点只在 paged chunked-prefill 与 packed segment reuse。  
> 约束说明 3：所有 Python 命令继续使用 `uv`，Windows 上不要在同一 build 目录里并行构建多个 CMake target。  
> 约束说明 4：当前工作区没有 `.git` 时，commit 步骤一律按 “若存在 `.git` 则提交，否则跳过” 记录。  

## File Map

### Modify

- `mytrue_vllm/include/kernels/launchers.h`
  - 声明新的 `LaunchPagedAttentionPrefill(...)`
- `mytrue_vllm/src/kernels/paged_attention.cu`
  - 实现 chunk-aware paged prefill attention
- `mytrue_vllm/include/model/decoder_layer.h`
  - 新增 paged chunked-prefill layer 入口
- `mytrue_vllm/src/model/decoder_layer.cpp`
  - 实现 K/V 写入后基于 paged cache 的 chunk causal attention 路径
- `mytrue_vllm/include/model/qwen_model.h`
  - 新增 chunk-token helper 入口
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 让 paged chunked-prefill 走真实 math path，并返回 `attention_backend = "paged_prefill"`
- `mytrue_vllm/include/runtime/model_runner.h`
  - 暴露 chunk-token prefill helper
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - `RunPrefillChunk(...)` 与 `RunPackedPrefillGroup(...)` 接入真实 chunk path
- `mytrue_vllm/tests/cpp/test_paged_attention.cpp`
  - 回归 paged chunked-prefill attention 的 prefix + chunk causal 语义
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 回归真实 chunk path 与旧 decode-loop baseline 一致
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 回归 packed segment / mixed prefill 进入 `paged_prefill`
- `mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py`
  - 验证 chunked prefill 的 prefill steps 改为真实 `paged_prefill`
- `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
  - 验证 batch packed/chunked prefill steps 使用 `paged_prefill`
- `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 补充 packed request prefill step backend 断言
- `mytrue_vllm/README.md`
  - 记录 Phase 8A 边界与 focused checks
- `mytrue_vllm/docs/README.md`
  - 加入阶段八设计 / 计划 / 总结入口

### Create

- `mytrue_vllm/docs/阶段八/summaries/2026-04-29-phase8a-summary.zh-CN.md`
  - 记录 Phase 8A 收尾结果

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`

> 说明：Phase 8A 不改变调度形状与 staged metadata contract，重点只在真实 chunk prefill 数学路径与 packed segment 执行切换。

## Task 1: Add Paged Chunked-Prefill Attention Primitive

**Files:**
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/kernels/paged_attention.cu`
- Test: `mytrue_vllm/tests/cpp/test_paged_attention.cpp`

- [ ] **Step 1: 先为 paged chunked-prefill attention 写红灯测试**

在 `mytrue_vllm/tests/cpp/test_paged_attention.cpp` 新增一个最小 case，手工构造：

- 一个已有 prefix 的 paged cache block table
- 一个长度为 `2` 的 chunk query
- chunk token 已提前写入 paged cache

断言新的 `LaunchPagedAttentionPrefill(...)`：

- query 0 只能看到 prefix + chunk token 0
- query 1 能看到 prefix + chunk token 0 + chunk token 1

测试里至少要显式区分：

```cpp
if (output_for_first_query == output_for_second_query) {
  throw std::runtime_error("paged chunked-prefill attention should respect intra-chunk causal growth");
}
```

- [ ] **Step 2: 跑红灯，确认缺口确实在新 launcher 尚未实现**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_attention
```

Expected:

- 编译失败，报错落在：
  - `LaunchPagedAttentionPrefill(...)` 未声明或未定义

- [ ] **Step 3: 在 launcher 与 paged attention 实现里补齐 chunk-aware prefill path**

在 `mytrue_vllm/include/kernels/launchers.h` 增加：

```cpp
void LaunchPagedAttentionPrefill(
    const TensorView& q,
    const TensorView& key_cache,
    const TensorView& value_cache,
    const DecodeAttentionMetadata& full_sequence_metadata,
    std::int32_t chunk_start,
    TensorView output);
```

在 `mytrue_vllm/src/kernels/paged_attention.cu` 实现：

- `q.shape[0]` 可以大于 `1`
- 对于 chunk 内第 `local_query_idx` 个 query：
  - `absolute_query_position = chunk_start + local_query_idx`
  - 只累计 `0..absolute_query_position` 的 key/value
- 继续直接从 paged cache pool + block table 读取 K/V

- [ ] **Step 4: 跑 focused C++ test，确认 paged chunk attention 绿灯**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention"
```

Expected:

- `paged_attention` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/kernels/launchers.h `
          mytrue_vllm/src/kernels/paged_attention.cu `
          mytrue_vllm/tests/cpp/test_paged_attention.cpp
  git commit -m "feat: add paged chunked-prefill attention primitive"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Switch QwenModel Chunked Prefill to Real Multi-Token Math Path

**Files:**
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Test: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 先写 chunk prefill path 的失败回归**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 保留现有 decode-loop baseline，对 paged backend 的 chunk path 增补断言：

```cpp
if (chunk_output.attention_backend != "paged_prefill") {
  throw std::runtime_error("paged chunk prefill should report paged_prefill backend");
}
if (chunk_output.processed_tokens != end) {
  throw std::runtime_error("paged chunk prefill should report the absolute chunk end as processed_tokens");
}
```

同时仍要求它与旧 baseline 在以下维度一致：

- `argmax_token_id`
- `kv_cache_seq_len`
- `kv_cache_logical_block_count`

- [ ] **Step 2: 跑红灯，确认当前 path 仍是 decode-loop 语义**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

- 断言失败，表现为：
  - `attention_backend` 仍是旧值
  - 或 chunk path 仍缺少真实 multi-token prefill 行为

- [ ] **Step 3: 在 DecoderLayer / QwenModel / ModelRunner 中落地真实 chunk math path**

在 `DecoderLayer` 新增接口，例如：

```cpp
void ForwardPrefillPagedChunk(
    std::vector<float>& hidden_states,
    const std::vector<std::int32_t>& positions,
    const std::vector<TokenBlockLocation>& token_locations,
    const DecodeAttentionMetadata& full_sequence_metadata,
    PagedKVCache& kv_cache,
    std::int32_t layer_idx,
    GemmRunner& gemm,
    WorkspaceManager& input_workspace,
    WorkspaceManager& output_workspace,
    cudaStream_t compute_stream) const;
```

在 `QwenModel` 增加 chunk-token helper，例如：

```cpp
ModelStepOutput ForwardPrefillChunkTokensArgmax(
    const std::vector<std::int32_t>& chunk_token_ids,
    std::int32_t chunk_start,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id);
```

核心要求：

- paged backend 下：
  - 先为 chunk 申请 `TokenBlockLocation`
  - 每层先写 chunk K/V 到 paged cache
  - 再调 `LaunchPagedAttentionPrefill(...)`
- `attention_backend` 返回 `paged_prefill`
- `processed_tokens` 继续对外报告 absolute chunk end

`ModelRunner::RunPrefillChunk(...)` 需要切到这个新 helper，而不是再走逐 token decode loop。

- [ ] **Step 4: 跑 focused C++ tests，确认 chunk math path 成立**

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
  git commit -m "feat: run paged chunked prefill through real math path"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Reuse Real Chunk Path for Packed Prefill Segments

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Test: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Test: `mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py`
- Test: `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
- Test: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`

- [ ] **Step 1: 先为 packed segment 切换写失败断言**

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 中，把 packed group / mixed packed prefill 的 dispatch 断言从旧值升级为：

```cpp
AssertPrefillDispatchBehavior(
    packed_group_result.prefill_results[0],
    "paged_prefill",
    3,
    "packed-group-first");
```

Python integration 至少增加：

```python
assert all(
    step["attention_backend"] == "paged_prefill"
    for step in long_prefill_steps
)
```

以及 packed request 的 prefill step backend 断言。

- [ ] **Step 2: 跑红灯，确认 packed path 还没有复用真实 chunk path**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

Expected:

- `test_gpu_worker` 或 Python integration 失败，表明 packed/chunked prefill 仍输出旧 backend

- [ ] **Step 3: 让 RunPackedPrefillGroup 按 segment 复用 chunk-token helper**

`ModelRunner::RunPackedPrefillGroup(...)` 改成：

- 按 segment token count 从 `group_input.token_ids` 切出连续 slice
- 调 `ForwardPrefillChunkTokensArgmax(...)`
- 继续保留：
  - token layout / token position 校验
  - segment identity 校验
  - `executed_token_count` 统计

`GPUWorker` 不需要改变外部 contract，但应保持：

- `used_packed_prefill_execution`
- `packed_prefill_group_execution_count`
- packed prefix + suffix fallback 混合行为

- [ ] **Step 4: 跑 focused C++ / Python checks**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_gpu_worker|model_runner_prefill_chunk_stream|llm_engine_batch"
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
```

Expected:

- `test_gpu_worker` PASS
- `model_runner_prefill_chunk_stream` PASS
- `llm_engine_batch` PASS
- Python 3 个 integration 全部 PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/src/runtime/model_runner.cpp `
          mytrue_vllm/src/runtime/gpu_worker.cpp `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp `
          mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py `
          mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py
  git commit -m "feat: reuse real chunk prefill path for packed segments"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Close Out Phase 8A

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段八/summaries/2026-04-29-phase8a-summary.zh-CN.md`

- [ ] **Step 1: 更新 README 中的 Phase 8A 边界**

在 `mytrue_vllm/README.md` 增加：

```text
Phase 8A boundary:

- paged chunked-prefill no longer replays the decode path token by token.
- packed-prefill segments now reuse the real chunked-prefill math path.
- this is still not fused multi-request packed prefill; segment execution remains correctness-first and serial across requests.
```

并补一组 focused checks：

```text
Phase 8A focused C++ checks:

- paged_attention
- model_runner_prefill_chunk_stream
- test_gpu_worker
- llm_engine_batch

Phase 8A focused Python checks:

- test_full_prefill_matches_chunked_prefill.py
- test_batched_full_prefill_path_integration.py
- test_packed_prefill_trace_integration.py
```

- [ ] **Step 2: 更新 docs 索引并写阶段总结**

在 `mytrue_vllm/docs/README.md` 新增阶段八目录说明与快速入口：

```markdown
- [阶段八设计（8A）](./阶段八/designs/2026-04-29-phase8a-paged-chunked-prefill-math-path-design.zh-CN.md)
- [阶段八计划（8A）](./阶段八/plans/2026-04-29-phase8a-paged-chunked-prefill-math-path-plan.zh-CN.md)
- [阶段八总结（8A）](./阶段八/summaries/2026-04-29-phase8a-summary.zh-CN.md)
```

新建总结文档，至少包含：

- 8A 目标
- 当前补齐的真实 chunk/prefill 数学路径
- packed segment 的复用方式
- closeout matrix 与实跑结果
- 仍未完成的 fused multi-request kernel 边界

- [ ] **Step 3: 跑 Phase 8A closeout matrix**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_attention|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
```

Expected:

- C++ focused closeout 全部 PASS
- Python integration closeout 全部 PASS
- 文档中对 “仍非 fused multi-request kernel” 的边界保持准确

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md `
          mytrue_vllm/docs/阶段八/summaries/2026-04-29-phase8a-summary.zh-CN.md
  git commit -m "docs: close out phase 8 paged chunked prefill math path"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Self-Review

- 这份计划把第八阶段收敛为 4 个任务：新 prefill attention primitive、真实 chunk math path、packed segment 复用、文档 closeout，没有把 fused multi-request kernel 过早塞进来。
- 计划覆盖了设计文档里的三条主线：
  - paged chunked-prefill 摆脱 decode-step loop
  - packed segment 复用真实 chunk prefill path
  - 外部测试与文档能证明阶段边界
- 本计划没有使用 `TODO`、`TBD` 或 “类似 Task N” 之类占位语句。
