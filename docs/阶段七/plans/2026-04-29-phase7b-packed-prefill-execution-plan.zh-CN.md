# Phase 7B Packed Prefill Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 packed-prefill 从 Phase 7A 的控制面形状推进为真实执行主链，补齐 device-visible packed metadata、packed token layout、group-driven runtime path，并以此完成整个阶段七。

**Architecture:** 本阶段继续保留 7A 已建立的 `packed_prefill_groups` 契约，但把它从 host-side trace 数据推进到 `ExecutionMetadataArena -> GPUWorker -> ModelRunner` 的真实执行输入。第一版 packed execution 复用现有正确的 `RunPrefillChunk(...)` / token 级 decode 数学语义，不在这一轮强行引入新的 fused multi-request prefill kernel。

**Tech Stack:** `C++17`, `CUDA Runtime`, `CMake`, `ctest`, `uv`, `pytest`, existing `Scheduler`, `BatchExecutionContext`, `ExecutionMetadataArena`, `GPUWorker`, `ModelRunner`, `QwenModel`

---

> 约束说明 1：当前工作区没有 `.git`，因此每个 Task 的 Commit 步骤都以“若存在 `.git` 则提交，否则跳过”的形式记录。  
> 约束说明 2：本阶段要完成整个阶段七，但不把“全新 fused multi-request prefill kernel / CUDA Graph / 多 GPU / Llama 支持”混进本轮。  
> 约束说明 3：`prefill_entries` 仍保留为 fallback 与对照路径，直到 closeout 完成；不能在中途粗暴删除。  
> 约束说明 4：所有 Python 命令继续使用 `uv`，所有代码编辑继续使用 `apply_patch`，Windows 上不要在同一个 build 目录里并行构建多个 CMake target。  

## File Map

### Modify

- `mytrue_vllm/include/runtime/batch_execution_context.h`
  - 为 packed-prefill 增加 host-side packed token layout、segment metadata、execution 标记字段。
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
  - 构建 packed token ids / token positions / segment spans，并补强 invariant 校验。
- `mytrue_vllm/include/runtime/execution_metadata_arena.h`
  - 为 packed-prefill 引入 device-visible metadata view 与对应 device buffer。
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
  - 把 packed-prefill metadata / packed token layout staged 到设备侧，维持统计语义一致。
- `mytrue_vllm/include/runtime/staged_prefill_metadata.h`
  - 扩展 materialized staged prefill 结构，让 GPUWorker 能拿到 packed group / segment / token 视图。
- `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
  - Materialize packed-prefill staged metadata，并校验 group/token 边界。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 新增 packed-prefill group 执行入口与必要的输入/输出结构。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 实现 `RunPackedPrefillGroup(...)`，第一版复用现有 chunk/decode 语义推进正确性。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 如需要，为 packed execution trace 或 helper 结果结构补字段。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 优先按 `packed_prefill_groups` 进入 packed execution path，并保留 legacy fallback。
- `mytrue_vllm/include/engine/llm_engine.h`
  - 增加 packed execution observability 字段。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 回填 packed execution flag / group execution count / token count / fallback reason。
- `mytrue_vllm/src/main.cpp`
  - 把 packed execution observability 写入 batch `dump-steps-json`。
- `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
  - 回归 packed token layout / segment span / execution context invariant。
- `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
  - 回归 packed device metadata staging 与统计语义。
- `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`
  - 回归 packed staged prefill metadata materialization。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 回归 packed group 优先执行与 legacy fallback 关系。
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 为 `RunPackedPrefillGroup(...)` 增补最小 correctness / stream 相关回归。
- `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 回归 engine trace / JSON-facing iteration state。
- `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 从“只看 shape”升级为“验证 packed execution 确实触发”。
- `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
  - 验证 packed execution transfer / fallback / observability 字段。
- `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
  - 在 mixed workload 下确认 packed path 不破坏参考输出。
- `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
  - 确认 full / chunked / packed 共存时路径正确。
- `mytrue_vllm/README.md`
  - 记录 Phase 7B 边界、focused checks、closeout matrix 与阶段七完成结论。
- `mytrue_vllm/docs/README.md`
  - 补阶段七 7B 设计 / 计划 / 总结入口。

### Create

- `mytrue_vllm/docs/阶段七/summaries/2026-04-29-phase7b-summary.zh-CN.md`
  - 阶段七最终收口总结。

### Explicitly Do Not Modify

- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/model/decoder_layer.cpp`

> 说明：本阶段不通过重写 kernel 完成阶段七，而通过建立真实 packed execution 主链完成阶段七。

## Task 1: Extend Packed Prefill Metadata and Device Staging

**Files:**
- Modify: `mytrue_vllm/include/runtime/batch_execution_context.h`
- Modify: `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- Modify: `mytrue_vllm/include/runtime/execution_metadata_arena.h`
- Modify: `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- Modify: `mytrue_vllm/include/runtime/staged_prefill_metadata.h`
- Modify: `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
- Test: `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
- Test: `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
- Test: `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`

- [ ] **Step 1: 先把 packed-prefill device-visible metadata 的红灯写出来**

在 `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp` 追加一组断言，要求 `BuildBatchExecutionContext(...)` 除了已有 `packed_prefill_groups` 之外，还必须提供：

```cpp
    if (context.packed_prefill_host.token_ids != std::vector<std::int32_t>({11, 12, 21, 22, 23})) {
      throw std::runtime_error("packed prefill token_ids should preserve segment packing order");
    }
    if (context.packed_prefill_host.token_positions != std::vector<std::int32_t>({0, 1, 0, 1, 2})) {
      throw std::runtime_error("packed prefill token_positions should preserve per-segment positions");
    }
    if (context.packed_prefill_host.segment_request_slots != std::vector<std::int32_t>({3, 4})) {
      throw std::runtime_error("packed prefill segment request slots are incorrect");
    }
```

在 `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp` 追加断言，要求 `ExecutionMetadataArena::Stage(context, stream)` 发布新的 packed-prefill device view，并把统计语义扩大到真实 staged packed arrays：

```cpp
    if (arena.packed_prefill_view().group_indptr == nullptr ||
        arena.packed_prefill_view().packed_token_indptr == nullptr ||
        arena.packed_prefill_view().token_ids == nullptr ||
        arena.packed_prefill_view().token_positions == nullptr) {
      throw std::runtime_error("packed prefill staging should publish packed device pointers");
    }
    if (first_stats.metadata_bytes != context.SerializedMetadataBytes()) {
      throw std::runtime_error("packed staging bytes should still match serialized metadata size");
    }
```

在 `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp` 补一组 materialize 断言，要求 staged packed metadata 能 roundtrip 回 host：

```cpp
    if (batch.packed_groups.size() != 1) {
      throw std::runtime_error("expected one packed prefill group");
    }
    if (batch.packed_groups[0].token_ids != std::vector<std::int32_t>({11, 12, 21, 22, 23})) {
      throw std::runtime_error("packed token ids did not roundtrip correctly");
    }
```

- [ ] **Step 2: 跑红灯，确认失败点真的是 packed metadata 尚未进入执行元数据**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_execution_metadata_arena
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_prefill_metadata
```

Expected:

- C++ 编译或断言失败，且失败点落在：
  - `packed_prefill_host.token_ids`
  - `packed_prefill_view()`
  - packed staged prefill materialization 缺失

- [ ] **Step 3: 在 execution context 中补齐 packed token layout 与 segment metadata**

把 `mytrue_vllm/include/runtime/batch_execution_context.h` 扩展为下述形状：

```cpp
struct PackedPrefillHostMetadataBuffer {
  std::vector<std::int32_t> group_indptr{0};
  std::vector<std::int32_t> packed_token_indptr{0};
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> segment_request_slots;
  std::vector<std::int32_t> segment_sequence_ids;
  std::vector<std::int32_t> segment_chunk_starts;
  std::vector<std::int32_t> segment_chunk_ends;
};
```

并在 `mytrue_vllm/src/runtime/batch_execution_context.cpp` 的 `BuildBatchExecutionContext(...)` 中显式按 segment 顺序 pack token 与 position：

```cpp
  for (const PackedPrefillGroup& group : plan.packed_prefill_groups) {
    for (const PackedPrefillSegment& segment : group.segments) {
      const RequestState& request_state = FindRequestState(request_states, segment.request_id);
      context.packed_prefill_host.segment_request_slots.push_back(request_state.arrival_order);
      context.packed_prefill_host.segment_sequence_ids.push_back(segment.sequence_id);
      context.packed_prefill_host.segment_chunk_starts.push_back(segment.chunk_start);
      context.packed_prefill_host.segment_chunk_ends.push_back(segment.chunk_end);
      for (std::int32_t token_idx = segment.chunk_start; token_idx < segment.chunk_end; ++token_idx) {
        context.packed_prefill_host.token_ids.push_back(
            request_state.request.prompt_token_ids[static_cast<std::size_t>(token_idx)]);
        context.packed_prefill_host.token_positions.push_back(token_idx);
      }
    }
  }
```

同时补强 `Validate()`，要求：

```cpp
  if (packed_prefill_host.token_ids.size() != packed_prefill_host.token_positions.size()) {
    throw std::runtime_error("packed prefill token ids and positions must stay aligned");
  }
  if (packed_prefill_host.packed_token_indptr.empty() ||
      packed_prefill_host.packed_token_indptr.back() !=
          static_cast<std::int32_t>(packed_prefill_host.token_ids.size())) {
    throw std::runtime_error("packed prefill token indptr must terminate at packed token count");
  }
```

- [ ] **Step 4: 在 arena / staged metadata 中把 packed arrays 真正下发到设备侧**

在 `mytrue_vllm/include/runtime/execution_metadata_arena.h` 新增：

```cpp
struct PackedPrefillDeviceMetadataView {
  const std::int32_t* group_indptr = nullptr;
  const std::int32_t* packed_token_indptr = nullptr;
  const std::int32_t* token_ids = nullptr;
  const std::int32_t* token_positions = nullptr;
  const std::int32_t* segment_request_slots = nullptr;
  const std::int32_t* segment_sequence_ids = nullptr;
  const std::int32_t* segment_chunk_starts = nullptr;
  const std::int32_t* segment_chunk_ends = nullptr;
};
```

并在 `ExecutionMetadataArena::Stage(const BatchExecutionContext&, ...)` 中显式 stage 这些数组：

```cpp
  packed_prefill_view.group_indptr = StageVector(
      context.packed_prefill_host.group_indptr,
      packed_prefill_group_indptr_buffer_,
      stats,
      stream);
  packed_prefill_view.token_ids = StageVector(
      context.packed_prefill_host.token_ids,
      packed_prefill_token_ids_buffer_,
      stats,
      stream);
```

把 `BatchExecutionContext::SerializedMetadataBytes()` 更新为真正 staged 的 packed arrays 总和，并在 `staged_prefill_metadata.h/.cpp` 中增加：

```cpp
struct StagedPackedPrefillGroup {
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
  std::vector<std::int32_t> request_slots;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
};
```

`MaterializeStagedPrefillMetadata(...)` 返回的 batch 同时带上 `packed_groups`。

- [ ] **Step 5: 跑 focused C++ tests，确认 packed metadata / staging 转绿**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_batch_execution_context|execution_metadata_arena|test_staged_prefill_metadata"
```

Expected:

- `test_batch_execution_context` PASS
- `execution_metadata_arena` PASS
- `test_staged_prefill_metadata` PASS

- [ ] **Step 6: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/batch_execution_context.h `
          mytrue_vllm/src/runtime/batch_execution_context.cpp `
          mytrue_vllm/include/runtime/execution_metadata_arena.h `
          mytrue_vllm/src/runtime/execution_metadata_arena.cpp `
          mytrue_vllm/include/runtime/staged_prefill_metadata.h `
          mytrue_vllm/src/runtime/staged_prefill_metadata.cpp `
          mytrue_vllm/tests/cpp/test_batch_execution_context.cpp `
          mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp `
          mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp
  git commit -m "feat: stage packed prefill metadata to device"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add Group-Driven Packed Prefill Execution to ModelRunner and GPUWorker

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Test: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
- Test: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`

- [ ] **Step 1: 先写 packed execution path 的红灯**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 增补一个最小 case，要求 `ModelRunner` 具备 packed-prefill group 入口：

```cpp
    const PackedPrefillGroupExecutionResult result = runner.RunPackedPrefillGroup(
        packed_group,
        stream);
    if (result.segment_results.size() != 2) {
      throw std::runtime_error("packed prefill group should produce one result per segment");
    }
```

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 增补断言，要求 prefill-only 双请求 iteration 优先使用 packed path，而不是只看得到 shape：

```cpp
    if (!prefill_result.used_packed_prefill_execution) {
      throw std::runtime_error("prefill-only packed group should use packed execution path");
    }
    if (prefill_result.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error("prefill-only packed group should execute exactly one packed group");
    }
```

- [ ] **Step 2: 跑红灯，确认失败点落在缺少 packed execution API**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
```

Expected:

- 编译失败或断言失败，报错落在：
  - `RunPackedPrefillGroup(...)` 不存在
  - `used_packed_prefill_execution` / `packed_prefill_group_execution_count` 不存在

- [ ] **Step 3: 在 ModelRunner 中新增 packed group 执行入口**

把 `mytrue_vllm/include/runtime/model_runner.h` 扩展为：

```cpp
struct PackedPrefillSegmentExecutionInput {
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> token_ids;
  std::vector<std::int32_t> token_positions;
};

struct PackedPrefillGroupExecutionInput {
  std::vector<PackedPrefillSegmentExecutionInput> segments;
};

struct PackedPrefillSegmentExecutionResult {
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  ModelStepOutput model_output;
};

struct PackedPrefillGroupExecutionResult {
  std::vector<PackedPrefillSegmentExecutionResult> segment_results;
};
```

并在 `mytrue_vllm/src/runtime/model_runner.cpp` 中实现第一版 `RunPackedPrefillGroup(...)`：

```cpp
PackedPrefillGroupExecutionResult ModelRunner::RunPackedPrefillGroup(
    const PackedPrefillGroupExecutionInput& group,
    cudaStream_t compute_stream) {
  PackedPrefillGroupExecutionResult out;
  out.segment_results.reserve(group.segments.size());
  for (const PackedPrefillSegmentExecutionInput& segment : group.segments) {
    if (segment.token_ids.empty()) {
      throw std::runtime_error("packed prefill segment token_ids must not be empty");
    }
    if (segment.token_ids.size() != segment.token_positions.size()) {
      throw std::runtime_error("packed prefill token ids and positions must stay aligned");
    }

    PackedPrefillSegmentExecutionResult result;
    result.request_slot = segment.request_slot;
    result.sequence_id = segment.sequence_id;
    result.chunk_start = segment.chunk_start;
    result.chunk_end = segment.chunk_end;

    for (std::size_t token_idx = 0; token_idx < segment.token_ids.size(); ++token_idx) {
      result.model_output = RunDecodeStep(
          segment.token_ids[token_idx],
          segment.token_positions[token_idx],
          compute_stream,
          segment.sequence_id);
    }

    out.segment_results.push_back(std::move(result));
  }
  return out;
}
```

> 说明：这里故意先复用已有 `RunPrefillChunk(...)` 语义，把 packed execution 主链立起来；后续性能阶段再替换底层实现。

- [ ] **Step 4: 在 GPUWorker 中优先走 packed-prefill group 执行路径**

在 `mytrue_vllm/src/runtime/gpu_worker.cpp` 为 `IterationExecutionResult` 回填 packed execution 状态，并优先执行 packed groups：

```cpp
  if (!context.packed_prefill_groups.empty()) {
    result.used_packed_prefill_execution = true;
    result.packed_prefill_group_execution_count =
        static_cast<std::int32_t>(context.packed_prefill_groups.size());
    for (const auto& packed_group : staged_prefill_batch.packed_groups) {
      PackedPrefillGroupExecutionInput input;
      input.segments = BuildSegmentInputsFromPackedGroup(packed_group);
      PackedPrefillGroupExecutionResult packed_result =
          model_runner_.RunPackedPrefillGroup(input, compute_stream_);
      AppendPackedResultsAsPrefillOutputs(packed_result, result.prefill_results);
    }
  } else {
    // keep legacy prefill_entries fallback
  }
```

要求：

- packed path 与 legacy path 不能同时重复执行同一批 prefill span
- legacy fallback 仍保留，用于无 packed group 的场景
- packed path 产出的 `PrefillExecutionOutput` 必须保持当前对外结构兼容

- [ ] **Step 5: 跑 focused C++ tests，确认 packed execution path 成立**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_model_runner_prefill_chunk_stream|test_gpu_worker"
```

Expected:

- `test_model_runner_prefill_chunk_stream` PASS
- `test_gpu_worker` PASS

- [ ] **Step 6: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h `
          mytrue_vllm/src/runtime/model_runner.cpp `
          mytrue_vllm/include/runtime/gpu_worker.h `
          mytrue_vllm/src/runtime/gpu_worker.cpp `
          mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp
  git commit -m "feat: execute packed prefill groups in runtime"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Expose Packed Execution Observability Through Engine, JSON, and Python Integrations

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Modify: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
- Modify: `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
- Modify: `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
- Modify: `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`

- [ ] **Step 1: 先把 packed execution observability 的红灯写出来**

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 增补 iteration trace 断言：

```cpp
    if (!iteration.used_packed_prefill_execution) {
      throw std::runtime_error("engine trace should report packed execution when packed path ran");
    }
    if (iteration.packed_prefill_group_execution_count != 1) {
      throw std::runtime_error("engine trace should report executed packed group count");
    }
```

在 `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py` 把断言从 shape 升级为 execution：

```python
    assert target_iteration["packed_prefill_execution_used"] is True
    assert target_iteration["packed_prefill_group_execution_count"] == 1
    assert target_iteration["packed_prefill_token_count"] == 12
```

在 `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py` 追加：

```python
    assert any(item["packed_prefill_execution_used"] for item in iterations)
    assert all("packed_prefill_group_execution_count" in item for item in iterations)
    assert all("packed_prefill_token_count" in item for item in iterations)
```

- [ ] **Step 2: 跑红灯，确认缺口在 execution observability 字段**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_llm_engine_batch
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
```

Expected:

- 缺失 `packed_prefill_execution_used`
- 缺失 `packed_prefill_group_execution_count`
- 缺失 `packed_prefill_token_count`

- [ ] **Step 3: 在 engine trace 与 JSON 中补齐 packed execution 字段**

在 `mytrue_vllm/include/engine/llm_engine.h` 给 `BatchIterationTrace` 增加：

```cpp
  bool packed_prefill_execution_used = false;
  std::int32_t packed_prefill_group_execution_count = 0;
  std::int32_t packed_prefill_token_count = 0;
  std::string packed_prefill_fallback_reason;
```

并在 `mytrue_vllm/src/engine/llm_engine.cpp` 从 `IterationExecutionResult` 回填：

```cpp
    iteration_trace.packed_prefill_execution_used =
        execution_result.used_packed_prefill_execution;
    iteration_trace.packed_prefill_group_execution_count =
        execution_result.packed_prefill_group_execution_count;
    for (const auto& group : plan.packed_prefill_groups) {
      iteration_trace.packed_prefill_token_count += group.packed_token_count;
    }
```

在 `mytrue_vllm/src/main.cpp` 的 JSON writer 中增加：

```cpp
    ofs << "      \"packed_prefill_execution_used\": "
        << (iteration.packed_prefill_execution_used ? "true" : "false") << ",\n";
    ofs << "      \"packed_prefill_group_execution_count\": "
        << iteration.packed_prefill_group_execution_count << ",\n";
    ofs << "      \"packed_prefill_token_count\": "
        << iteration.packed_prefill_token_count << ",\n";
```

- [ ] **Step 4: 跑 focused C++ / Python checks，确认外部可观测性稳定**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "llm_engine_batch|test_gpu_worker"
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
```

Expected:

- `llm_engine_batch` PASS
- `test_gpu_worker` PASS
- Python 4 项 integration 全部 PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/engine/llm_engine.h `
          mytrue_vllm/src/engine/llm_engine.cpp `
          mytrue_vllm/src/main.cpp `
          mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py `
          mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py `
          mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py `
          mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py
  git commit -m "feat: expose packed prefill execution observability"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Close Out Phase 7B and Record Phase 7 Completion

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段七/summaries/2026-04-29-phase7b-summary.zh-CN.md`

- [ ] **Step 1: 在 README 中写清楚 Phase 7B 边界与“阶段七完成”的含义**

在 `mytrue_vllm/README.md` 现有 `Phase 7A boundary` 后新增：

```text
Phase 7B boundary:

- packed-prefill now advances through a real group-driven runtime path instead of remaining a trace-only control-plane shape.
- packed-prefill metadata and packed token layout are now staged to device-visible buffers before execution.
- `GPUWorker` prefers packed-prefill group execution when packed groups are present, while keeping legacy `prefill_entries` as a fallback path.
- this still does not introduce a brand-new fused multi-request prefill kernel; Phase 7 closes with runtime-level packed execution, not final kernel fusion.
```

并补齐 focused checks：

```text
Phase 7B focused C++ checks:

- `test_batch_execution_context`
- `execution_metadata_arena`
- `test_staged_prefill_metadata`
- `test_model_runner_prefill_chunk_stream`
- `test_gpu_worker`
- `llm_engine_batch`

Phase 7B focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_batched_full_prefill_path_integration.py`
- `test_request_block_reuse_integration.py`
```

- [ ] **Step 2: 更新 docs 索引并写阶段七最终总结**

在 `mytrue_vllm/docs/README.md` 的阶段七目录与快速入口补：

```markdown
- [阶段七设计（7B）](./阶段七/designs/2026-04-29-phase7b-packed-prefill-execution-design.zh-CN.md)
- [阶段七计划（7B）](./阶段七/plans/2026-04-29-phase7b-packed-prefill-execution-plan.zh-CN.md)
- [阶段七总结（7B）](./阶段七/summaries/2026-04-29-phase7b-summary.zh-CN.md)
```

并创建 `mytrue_vllm/docs/阶段七/summaries/2026-04-29-phase7b-summary.zh-CN.md`，至少包含：

- 7B 目标
- 7B 范围与非目标
- 本轮新增的 packed execution 主链
- closeout matrix 与实跑结果
- “阶段七完成”的准确边界
- 进入后续阶段后剩余的性能专题

- [ ] **Step 3: 跑 Phase 7B closeout matrix**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|execution_metadata_arena|test_staged_prefill_metadata|test_gpu_worker|llm_engine_batch|model_runner_decode_stream|model_runner_prefill_chunk_stream|model_runner_full_prefill_stream"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

Expected:

- C++ closeout matrix 全部 PASS
- Python integration closeout matrix 全部 PASS
- 文档中的 `Phase 7 Done` 结论与本次实跑结果一致

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md `
          mytrue_vllm/docs/阶段七/summaries/2026-04-29-phase7b-summary.zh-CN.md
  git commit -m "docs: close out phase 7 packed prefill execution"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Self-Review

- 这份计划把阶段七最后一阶段收敛为 4 个任务：packed metadata / staging、packed execution path、execution observability、最终 closeout，没有把 fused kernel、CUDA Graph、benchmark 极限专题一起吞进来。
- 计划中的核心命名保持一致：
  - `packed_prefill_groups`
  - `PackedPrefillDeviceMetadataView`
  - `RunPackedPrefillGroup(...)`
  - `packed_prefill_execution_used`
  - `packed_prefill_group_execution_count`
  - `packed_prefill_token_count`
- 计划覆盖了设计文档要求的三条主线：
  - device-visible packed metadata
  - group-driven runtime path
  - 阶段七最终收口
- 本计划没有使用 `TODO`、`TBD`、`类似 Task N` 之类占位语句。
