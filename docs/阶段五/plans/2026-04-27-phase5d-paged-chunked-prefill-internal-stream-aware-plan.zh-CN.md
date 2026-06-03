# Phase 5D Paged Chunked-Prefill Internal Stream-Aware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变 `LLMEngine` 外部调用语义的前提下，让 `paged chunked-prefill` 路径真正消费 staged prefill metadata，并把其内部逐 token 复用的 decode CUDA 子链路显式归属 `compute_stream_`。

**Architecture:** 本阶段先新增 `staged_prefill_metadata` 叶子 helper，把 `ExecutionMetadataArena::prefill_view()` materialize 成 host-owned 执行元数据，再让 `GPUWorker` 在 `metadata_stream_ -> metadata_ready_event_ -> compute_stream_` 边界上真正消费这份 staged prefill metadata。随后给 `ModelRunner -> QwenModel` 增加 `RunPrefillChunk(...)` / `ForwardPrefillChunkArgmax(...)` 的 internal stream-aware 重载，并在 chunked-prefill 内部复用 Phase 5C 已验证的 decode stream-aware token-step 路径；`prompt_token_ids` 继续保持 host-owned，`ForwardPrefillArgmax(...)`、`DecoderLayer::ForwardPrefill(...)`、`DecoderLayer::ForwardPrefillPaged(...)` 与 `ContinuousKVCache` prefill 路径全部不动。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, existing `ExecutionMetadataArena`, `GPUWorker`, `ModelRunner`, `QwenModel`, `PagedKVCache`

---

> 约束说明 1：当前工作区没有 `.git/`。如果执行时 `Test-Path .git` 仍返回 `False`，则跳过每个 Task 里的 Commit 步骤。
>
> 约束说明 2：本阶段只覆盖 `paged chunked-prefill internal stream-aware`，不扩展到 full prefill、continuous backend 或 device-native prefill。
>
> 约束说明 3：所有 Python 相关命令继续使用 `uv`，所有文件编辑继续使用 `apply_patch`，不要改用系统 `python` 或 `pip`。

## File Map

### Create

- `mytrue_vllm/include/runtime/staged_prefill_metadata.h`
  - 声明 staged prefill metadata 的 host materialization 结构体与 API。
- `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
  - 实现 `PrefillDeviceMetadataView -> StagedPrefillExecutionMetadataBatch` 的 D2H materializer。
- `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`
  - 叶子层测试 staged prefill metadata materialization 的正确性、二次 materialize 稳定性与边界报错。
- `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 聚焦验证 `RunPrefillChunk(..., compute_stream, ...)` 在 paged backend 上的语义与后续 decode 状态。

### Modify

- `mytrue_vllm/CMakeLists.txt`
  - 注册 `test_staged_prefill_metadata` 与 `test_model_runner_prefill_chunk_stream`，并在需要时把 `src/runtime/staged_prefill_metadata.cpp` 加入 `qwen_infer` / `test_gpu_worker`。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 新增 internal stream-aware `RunPrefillChunk(...)` 重载声明。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 透传 `compute_stream` 给 `QwenModel::ForwardPrefillChunkArgmax(...)`。
- `mytrue_vllm/include/model/qwen_model.h`
  - 新增 prefill-chunk stream-aware 重载与 decode predicted-path 的 stream-aware 重载声明。
- `mytrue_vllm/src/model/qwen_model.cpp`
  - 让 chunked-prefill 内部逐 token 调用 stream-aware `ForwardDecodeArgmax(...)`。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 在 prefill 路径 materialize staged prefill metadata，做身份字段对齐校验，并调用 stream-aware `RunPrefillChunk(...)`。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 增加强制证明 prefill 路径已经消费 staged prefill metadata 的黑盒回归。
- `mytrue_vllm/README.md`
  - 记录 Phase 5D 边界、重点 C++/Python 验证项，以及它仍不是 full device-native prefill。

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/rope.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `ContinuousKVCache` prefill 路径

## Task 1: Add `staged_prefill_metadata` as the New Prefill Source-of-Truth Leaf Helper

**Files:**
- Create: `mytrue_vllm/include/runtime/staged_prefill_metadata.h`
- Create: `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`
- Create: `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 failing test，并把测试目标注册到 CMake**

新建 `mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp`：

```cpp
#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "runtime/batch_execution_context.h"
#include "runtime/device_buffer.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/staged_prefill_metadata.h"

namespace {

mytrue_vllm::BatchExecutionContext MakePrefillOnlyContext() {
  mytrue_vllm::BatchExecutionContext context;
  context.batch_kind = mytrue_vllm::BatchKind::kPrefillOnly;
  context.total_token_count = 5;

  mytrue_vllm::PrefillExecutionEntry first_entry;
  first_entry.request_id = "prefill-a";
  first_entry.request_slot = 3;
  first_entry.sequence_id = 41;
  first_entry.chunk_start = 0;
  first_entry.chunk_end = 3;
  first_entry.prompt_token_ids = {11, 12, 13, 14};
  context.prefill_entries.push_back(first_entry);

  mytrue_vllm::PrefillExecutionEntry second_entry;
  second_entry.request_id = "prefill-b";
  second_entry.request_slot = 4;
  second_entry.sequence_id = 77;
  second_entry.chunk_start = 3;
  second_entry.chunk_end = 5;
  second_entry.prompt_token_ids = {21, 22, 23, 24, 25};
  context.prefill_entries.push_back(second_entry);

  context.prefill_host.sequence_ids = {41, 77};
  context.prefill_host.chunk_starts = {0, 3};
  context.prefill_host.chunk_ends = {3, 5};
  context.prefill_host.request_slots = {3, 4};
  context.decode_host.block_table_indptr = {0};

  context.Validate();
  return context;
}

void AssertMaterializedMatches(
    const mytrue_vllm::StagedPrefillExecutionMetadataBatch& batch,
    const std::vector<std::int32_t>& expected_sequence_ids,
    const std::vector<std::int32_t>& expected_chunk_starts,
    const std::vector<std::int32_t>& expected_chunk_ends,
    const std::vector<std::int32_t>& expected_request_slots) {
  if (batch.entries.size() != expected_sequence_ids.size()) {
    throw std::runtime_error("materialized prefill entry count should match expectations");
  }

  for (std::size_t idx = 0; idx < batch.entries.size(); ++idx) {
    const mytrue_vllm::StagedPrefillExecutionMetadataEntry& entry = batch.entries[idx];
    if (entry.sequence_id != expected_sequence_ids[idx]) {
      throw std::runtime_error("materialized prefill sequence id should match");
    }
    if (entry.chunk_start != expected_chunk_starts[idx]) {
      throw std::runtime_error("materialized prefill chunk_start should match");
    }
    if (entry.chunk_end != expected_chunk_ends[idx]) {
      throw std::runtime_error("materialized prefill chunk_end should match");
    }
    if (entry.request_slot != expected_request_slots[idx]) {
      throw std::runtime_error("materialized prefill request_slot should match");
    }
  }
}

struct PrefillViewFixture {
  mytrue_vllm::DeviceBuffer sequence_ids;
  mytrue_vllm::DeviceBuffer chunk_starts;
  mytrue_vllm::DeviceBuffer chunk_ends;
  mytrue_vllm::DeviceBuffer request_slots;

  mytrue_vllm::PrefillDeviceMetadataView view() const {
    mytrue_vllm::PrefillDeviceMetadataView view;
    view.sequence_ids = static_cast<const std::int32_t*>(sequence_ids.data());
    view.chunk_starts = static_cast<const std::int32_t*>(chunk_starts.data());
    view.chunk_ends = static_cast<const std::int32_t*>(chunk_ends.data());
    view.request_slots = static_cast<const std::int32_t*>(request_slots.data());
    return view;
  }
};

void UploadValues(
    mytrue_vllm::DeviceBuffer& buffer,
    const std::vector<std::int32_t>& values) {
  if (values.empty()) {
    return;
  }
  const std::size_t bytes = values.size() * sizeof(std::int32_t);
  buffer.AllocateBytes(bytes);
  buffer.CopyFromHost(values.data(), bytes);
}

PrefillViewFixture MakePrefillViewFixture(
    const std::vector<std::int32_t>& sequence_ids,
    const std::vector<std::int32_t>& chunk_starts,
    const std::vector<std::int32_t>& chunk_ends,
    const std::vector<std::int32_t>& request_slots) {
  PrefillViewFixture fixture;
  UploadValues(fixture.sequence_ids, sequence_ids);
  UploadValues(fixture.chunk_starts, chunk_starts);
  UploadValues(fixture.chunk_ends, chunk_ends);
  UploadValues(fixture.request_slots, request_slots);
  return fixture;
}

}  // namespace

int main() {
  try {
    mytrue_vllm::BatchExecutionContext context = MakePrefillOnlyContext();
    const std::vector<std::int32_t> expected_sequence_ids = context.prefill_host.sequence_ids;
    const std::vector<std::int32_t> expected_chunk_starts = context.prefill_host.chunk_starts;
    const std::vector<std::int32_t> expected_chunk_ends = context.prefill_host.chunk_ends;
    const std::vector<std::int32_t> expected_request_slots = context.prefill_host.request_slots;

    cudaStream_t metadata_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t metadata_ready = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    MYTRUE_CUDA_CHECK(
        cudaEventCreateWithFlags(&metadata_ready, cudaEventDisableTiming));

    mytrue_vllm::ExecutionMetadataArena arena;
    arena.Stage(context, metadata_stream);
    MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready, metadata_stream));
    MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, metadata_ready, 0));

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch first_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            static_cast<std::int32_t>(context.prefill_entries.size()),
            compute_stream);
    AssertMaterializedMatches(
        first_batch,
        expected_sequence_ids,
        expected_chunk_starts,
        expected_chunk_ends,
        expected_request_slots);

    std::fill(context.prefill_host.sequence_ids.begin(), context.prefill_host.sequence_ids.end(), -1);
    std::fill(context.prefill_host.chunk_starts.begin(), context.prefill_host.chunk_starts.end(), -1);
    std::fill(context.prefill_host.chunk_ends.begin(), context.prefill_host.chunk_ends.end(), -1);
    std::fill(context.prefill_host.request_slots.begin(), context.prefill_host.request_slots.end(), -1);

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch second_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            static_cast<std::int32_t>(context.prefill_entries.size()),
            compute_stream);
    AssertMaterializedMatches(
        second_batch,
        expected_sequence_ids,
        expected_chunk_starts,
        expected_chunk_ends,
        expected_request_slots);

    const mytrue_vllm::StagedPrefillExecutionMetadataBatch empty_batch =
        mytrue_vllm::MaterializeStagedPrefillMetadata(
            arena.prefill_view(),
            0,
            compute_stream);
    if (!empty_batch.entries.empty()) {
      throw std::runtime_error("zero staged prefill entries should materialize to an empty batch");
    }

    bool threw = false;
    try {
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          arena.prefill_view(),
          -1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("negative prefill entry count should throw");
    }

    threw = false;
    try {
      PrefillViewFixture malformed_fixture = MakePrefillViewFixture(
          {13},
          {4},
          {4},
          {6});
      static_cast<void>(mytrue_vllm::MaterializeStagedPrefillMetadata(
          malformed_fixture.view(),
          1,
          compute_stream));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("non-positive prefill chunk spans should throw");
    }

    MYTRUE_CUDA_CHECK(cudaEventDestroy(metadata_ready));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(metadata_stream));
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
```

在 `mytrue_vllm/CMakeLists.txt` 里追加：

```cmake
add_executable(
  test_staged_prefill_metadata
  tests/cpp/test_staged_prefill_metadata.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_prefill_metadata.cpp)
target_link_libraries(
  test_staged_prefill_metadata
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME staged_prefill_metadata COMMAND test_staged_prefill_metadata)
set_tests_properties(
  staged_prefill_metadata
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_prefill_metadata
```

Expected:

```text
编译失败，并提示缺少 `runtime/staged_prefill_metadata.h` / `src/runtime/staged_prefill_metadata.cpp`，或者 `MaterializeStagedPrefillMetadata(...)` 未定义
```

- [ ] **Step 3: 写最小实现，让 staged prefill metadata materialization 先跑通**

创建 `mytrue_vllm/include/runtime/staged_prefill_metadata.h`：

```cpp
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

struct StagedPrefillExecutionMetadataEntry {
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::int32_t request_slot = -1;
};

struct StagedPrefillExecutionMetadataBatch {
  std::vector<StagedPrefillExecutionMetadataEntry> entries;
};

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count);
StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    cudaStream_t stream);

}  // namespace mytrue_vllm
```

创建 `mytrue_vllm/src/runtime/staged_prefill_metadata.cpp`：

```cpp
#include "runtime/staged_prefill_metadata.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

std::vector<std::int32_t> CopyDeviceArrayToHost(
    const std::int32_t* device_values,
    std::size_t value_count,
    cudaStream_t stream,
    const char* field_name) {
  if (value_count == 0) {
    return {};
  }
  if (device_values == nullptr) {
    throw std::runtime_error(std::string(field_name) + " device pointer is null");
  }

  std::vector<std::int32_t> host_values(value_count, 0);
  if (stream == nullptr) {
    MYTRUE_CUDA_CHECK(cudaMemcpy(
        host_values.data(),
        device_values,
        value_count * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost));
  } else {
    MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
        host_values.data(),
        device_values,
        value_count * sizeof(std::int32_t),
        cudaMemcpyDeviceToHost,
        stream));
  }
  return host_values;
}

void ValidateRequiredEntryPointers(const PrefillDeviceMetadataView& prefill_view) {
  if (prefill_view.sequence_ids == nullptr) {
    throw std::runtime_error("sequence_ids device pointer is null");
  }
  if (prefill_view.chunk_starts == nullptr) {
    throw std::runtime_error("chunk_starts device pointer is null");
  }
  if (prefill_view.chunk_ends == nullptr) {
    throw std::runtime_error("chunk_ends device pointer is null");
  }
  if (prefill_view.request_slots == nullptr) {
    throw std::runtime_error("request_slots device pointer is null");
  }
}

}  // namespace

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count) {
  return MaterializeStagedPrefillMetadata(
      prefill_view,
      prefill_entry_count,
      nullptr);
}

StagedPrefillExecutionMetadataBatch MaterializeStagedPrefillMetadata(
    const PrefillDeviceMetadataView& prefill_view,
    std::int32_t prefill_entry_count,
    cudaStream_t stream) {
  if (prefill_entry_count < 0) {
    throw std::runtime_error("prefill entry count must be non-negative");
  }
  if (prefill_entry_count == 0) {
    return {};
  }

  ValidateRequiredEntryPointers(prefill_view);

  const std::size_t entry_count = static_cast<std::size_t>(prefill_entry_count);
  const std::vector<std::int32_t> sequence_ids = CopyDeviceArrayToHost(
      prefill_view.sequence_ids,
      entry_count,
      stream,
      "sequence_ids");
  const std::vector<std::int32_t> chunk_starts = CopyDeviceArrayToHost(
      prefill_view.chunk_starts,
      entry_count,
      stream,
      "chunk_starts");
  const std::vector<std::int32_t> chunk_ends = CopyDeviceArrayToHost(
      prefill_view.chunk_ends,
      entry_count,
      stream,
      "chunk_ends");
  const std::vector<std::int32_t> request_slots = CopyDeviceArrayToHost(
      prefill_view.request_slots,
      entry_count,
      stream,
      "request_slots");
  if (stream != nullptr) {
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  StagedPrefillExecutionMetadataBatch batch;
  batch.entries.reserve(entry_count);
  for (std::size_t idx = 0; idx < entry_count; ++idx) {
    if (chunk_starts[idx] < 0 || chunk_ends[idx] <= chunk_starts[idx]) {
      throw std::runtime_error("prefill chunk span must be positive and non-empty");
    }

    StagedPrefillExecutionMetadataEntry entry;
    entry.sequence_id = sequence_ids[idx];
    entry.chunk_start = chunk_starts[idx];
    entry.chunk_end = chunk_ends[idx];
    entry.request_slot = request_slots[idx];
    batch.entries.push_back(entry);
  }

  return batch;
}

}  // namespace mytrue_vllm
```

确保 `mytrue_vllm/CMakeLists.txt` 中的 `test_staged_prefill_metadata` target 保持为：

```cmake
add_executable(
  test_staged_prefill_metadata
  tests/cpp/test_staged_prefill_metadata.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_prefill_metadata.cpp)
target_link_libraries(
  test_staged_prefill_metadata
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME staged_prefill_metadata COMMAND test_staged_prefill_metadata)
set_tests_properties(
  staged_prefill_metadata
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 4: 重新运行测试，确认 staged prefill metadata 叶子层通过**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_prefill_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R staged_prefill_metadata -V
```

Expected:

```text
1/1 Test #staged_prefill_metadata ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/include/runtime/staged_prefill_metadata.h mytrue_vllm/src/runtime/staged_prefill_metadata.cpp mytrue_vllm/tests/cpp/test_staged_prefill_metadata.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add staged prefill metadata materializer"
```

## Task 2: Add Stream-Aware `RunPrefillChunk(...)` / `ForwardPrefillChunkArgmax(...)`

**Files:**
- Create: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`

- [ ] **Step 1: 先写 focused failing test，并把 target 注册到 CMake**

新建 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`：

```cpp
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/kv_cache_backend.h"
#include "runtime/attention_metadata.h"
#include "runtime/model_runner.h"

namespace {

void AssertStepEquivalent(
    const mytrue_vllm::ModelStepOutput& actual,
    const mytrue_vllm::ModelStepOutput& expected,
    const char* label) {
  if (actual.argmax_token_id != expected.argmax_token_id) {
    throw std::runtime_error(std::string(label) + " argmax token id should match");
  }
  if (actual.processed_tokens != expected.processed_tokens) {
    throw std::runtime_error(std::string(label) + " processed token count should match");
  }
  if (actual.kv_cache_seq_len != expected.kv_cache_seq_len) {
    throw std::runtime_error(std::string(label) + " kv cache seq len should match");
  }
  if (actual.kv_cache_logical_block_count != expected.kv_cache_logical_block_count) {
    throw std::runtime_error(std::string(label) + " logical block count should match");
  }
  if (actual.attention_backend != expected.attention_backend) {
    throw std::runtime_error(std::string(label) + " attention backend should match");
  }
  if (actual.has_actual_decode_metadata != expected.has_actual_decode_metadata) {
    throw std::runtime_error(std::string(label) + " actual decode metadata flag should match");
  }
  if (actual.actual_decode_block_table != expected.actual_decode_block_table) {
    throw std::runtime_error(std::string(label) + " actual decode block table should match");
  }
  if (actual.actual_decode_query_position != expected.actual_decode_query_position) {
    throw std::runtime_error(std::string(label) + " actual decode query position should match");
  }
  if (actual.actual_decode_kv_seq_len != expected.actual_decode_kv_seq_len) {
    throw std::runtime_error(std::string(label) + " actual decode kv seq len should match");
  }
}

void AssertPredictionEquivalent(
    const mytrue_vllm::PredictedAppendResult& actual,
    const mytrue_vllm::PredictedAppendResult& expected,
    const char* label) {
  if (actual.query_position != expected.query_position) {
    throw std::runtime_error(std::string(label) + " query position should match");
  }
  if (actual.kv_seq_len != expected.kv_seq_len) {
    throw std::runtime_error(std::string(label) + " kv seq len should match");
  }
  if (actual.predicted_block_table != expected.predicted_block_table) {
    throw std::runtime_error(std::string(label) + " predicted block table should match");
  }
  if (actual.reservation_added_block != expected.reservation_added_block) {
    throw std::runtime_error(std::string(label) + " reservation growth flag should match");
  }
}

}  // namespace

int main() {
  try {
    mytrue_vllm::ModelRunner runner;
    runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    runner.Prepare(128, mytrue_vllm::KVCacheBackendType::kPaged);

    const std::vector<std::int32_t> prompt_token_ids{1, 2, 3, 4, 5};
    const std::int32_t chunk_start = 0;
    const std::int32_t chunk_end = 4;

    const std::int32_t reference_sequence_id = runner.CreateSequence();
    const std::int32_t stream_sequence_id = runner.CreateSequence();

    const mytrue_vllm::ModelStepOutput reference_prefill = runner.RunPrefillChunk(
        prompt_token_ids,
        chunk_start,
        chunk_end,
        reference_sequence_id);

    cudaStream_t compute_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream));
    const mytrue_vllm::ModelStepOutput stream_prefill = runner.RunPrefillChunk(
        prompt_token_ids,
        chunk_start,
        chunk_end,
        compute_stream,
        stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    AssertStepEquivalent(stream_prefill, reference_prefill, "prefill chunk");

    const mytrue_vllm::PredictedAppendResult reference_prediction =
        runner.PredictAppendTokenSlot(reference_sequence_id);
    const mytrue_vllm::PredictedAppendResult stream_prediction =
        runner.PredictAppendTokenSlot(stream_sequence_id);
    AssertPredictionEquivalent(stream_prediction, reference_prediction, "post-prefill prediction");

    const mytrue_vllm::OwnedDecodeAttentionMetadata reference_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            reference_prediction.predicted_block_table,
            reference_prediction.query_position,
            reference_prediction.kv_seq_len);
    const mytrue_vllm::OwnedDecodeAttentionMetadata stream_attention =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadataFromBlockTable(
            stream_prediction.predicted_block_table,
            stream_prediction.query_position,
            stream_prediction.kv_seq_len);

    const mytrue_vllm::ModelStepOutput reference_decode = runner.RunDecodeStep(
        reference_prefill.argmax_token_id,
        reference_prediction.query_position,
        reference_attention.view(),
        reference_sequence_id);
    const mytrue_vllm::ModelStepOutput stream_decode = runner.RunDecodeStep(
        stream_prefill.argmax_token_id,
        stream_prediction.query_position,
        stream_attention.view(),
        compute_stream,
        stream_sequence_id);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(compute_stream));

    AssertStepEquivalent(stream_decode, reference_decode, "post-prefill decode");
    if (!stream_decode.has_actual_decode_metadata) {
      throw std::runtime_error("stream-aware post-prefill decode should expose actual metadata");
    }
    if (stream_decode.actual_decode_query_position != stream_prediction.query_position) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve query position");
    }
    if (stream_decode.actual_decode_kv_seq_len != stream_prediction.kv_seq_len) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve kv seq len");
    }
    if (stream_decode.actual_decode_block_table != stream_prediction.predicted_block_table) {
      throw std::runtime_error("stream-aware post-prefill decode should preserve block table");
    }

    runner.ReleaseSequence(reference_sequence_id);
    runner.ReleaseSequence(stream_sequence_id);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
```

在 `mytrue_vllm/CMakeLists.txt` 里追加：

```cmake
add_executable(
  test_model_runner_prefill_chunk_stream
  tests/cpp/test_model_runner_prefill_chunk_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/qwen_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_prefill_chunk_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_prefill_chunk_stream COMMAND test_model_runner_prefill_chunk_stream)
set_tests_properties(
  model_runner_prefill_chunk_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 2: 运行新测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

```text
编译失败，并提示 `ModelRunner::RunPrefillChunk(...)` 或 `QwenModel::ForwardPrefillChunkArgmax(...)` 缺少接受 `cudaStream_t` 的重载
```

- [ ] **Step 3: 写最小实现，把 `compute_stream` 透传到 chunked-prefill 主路径**

把 `mytrue_vllm/include/runtime/model_runner.h` 中的 prefill-chunk 声明改成：

```cpp
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      std::int32_t sequence_id = -1);
  ModelStepOutput RunPrefillChunk(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
```

把 `mytrue_vllm/src/runtime/model_runner.cpp` 中的 `RunPrefillChunk(...)` 实现替换为：

```cpp
ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    std::int32_t sequence_id) {
  return RunPrefillChunk(
      prompt_token_ids,
      start,
      end,
      nullptr,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefillChunk(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return model_.ForwardPrefillChunkArgmax(
      prompt_token_ids,
      start,
      end,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}
```

把 `mytrue_vllm/include/model/qwen_model.h` 中的声明替换为：

```cpp
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id = -1);
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      KVCacheBackend& kv_cache,
      std::int32_t sequence_id = -1);
```

把 `mytrue_vllm/src/model/qwen_model.cpp` 中的 chunked-prefill 与 predicted decode 入口替换为：

```cpp
ModelStepOutput QwenModel::ForwardPrefillChunkArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardPrefillChunkArgmax(
      prompt_token_ids,
      start,
      end,
      kv_cache,
      nullptr,
      sequence_id);
}

ModelStepOutput QwenModel::ForwardPrefillChunkArgmax(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t start,
    std::int32_t end,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (prompt_token_ids.empty()) {
    throw std::runtime_error("prompt token ids must not be empty");
  }
  if (start < 0 || end <= start ||
      end > static_cast<std::int32_t>(prompt_token_ids.size())) {
    throw std::runtime_error("invalid prefill chunk range");
  }

  ModelStepOutput output;
  for (std::int32_t token_idx = start; token_idx < end; ++token_idx) {
    output = ForwardDecodeArgmax(
        prompt_token_ids[static_cast<std::size_t>(token_idx)],
        token_idx,
        kv_cache,
        compute_stream,
        sequence_id);
  }
  return output;
}

ModelStepOutput QwenModel::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    KVCacheBackend& kv_cache,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&kv_cache)) {
    const PredictedAppendResult prediction =
        sequence_id < 0 ? paged_cache->PredictAppendTokenSlot()
                        : paged_cache->PredictAppendTokenSlot(sequence_id);
    const OwnedDecodeAttentionMetadata attention_metadata =
        BuildOwnedDecodeAttentionMetadataFromBlockTable(
            prediction.predicted_block_table,
            prediction.query_position,
            prediction.kv_seq_len);
    return ForwardDecodeArgmax(
        token_id,
        position,
        attention_metadata.view(),
        kv_cache,
        compute_stream,
        sequence_id);
  }

  const DecodeAttentionMetadata attention_metadata;
  return ForwardDecodeArgmax(
      token_id,
      position,
      attention_metadata,
      kv_cache,
      compute_stream,
      sequence_id);
}

ModelStepOutput QwenModel::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  return ForwardDecodeArgmax(
      token_id,
      position,
      kv_cache,
      nullptr,
      sequence_id);
}
```

确保 `mytrue_vllm/CMakeLists.txt` 中的 `test_model_runner_prefill_chunk_stream` target 保持为：

```cmake
add_executable(
  test_model_runner_prefill_chunk_stream
  tests/cpp/test_model_runner_prefill_chunk_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/qwen_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_prefill_chunk_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_prefill_chunk_stream COMMAND test_model_runner_prefill_chunk_stream)
set_tests_properties(
  model_runner_prefill_chunk_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 4: 重新运行测试，确认 stream-aware chunked-prefill 能正常工作**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R model_runner_prefill_chunk_stream -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_decode_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R model_runner_decode_stream -V
```

Expected:

```text
1/1 Test #model_runner_prefill_chunk_stream ... Passed
1/1 Test #model_runner_decode_stream ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: thread compute stream through chunked prefill"
```

## Task 3: Rewire `GPUWorker` Prefill Path to Consume Staged Prefill Metadata

**Files:**
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先扩展 `test_gpu_worker.cpp`，让 prefill staged-metadata 失配先暴露出来**

把 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 里的 `AssertPrefillIdentity(...)` 替换为：

```cpp
void AssertPrefillIdentity(
    const mytrue_vllm::PrefillExecutionOutput& actual,
    const mytrue_vllm::PrefillExecutionEntry& expected,
    const char* label) {
  if (actual.request_slot != expected.request_slot) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve request slot");
  }
  if (actual.sequence_id != expected.sequence_id) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve sequence id");
  }
  if (actual.chunk_start != expected.chunk_start) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve chunk_start");
  }
  if (actual.chunk_end != expected.chunk_end) {
    throw std::runtime_error(
        std::string(label) + " prefill result should preserve chunk_end");
  }
}
```

在第一次 `prefill_result` 断言之后，立刻插入这两个新的 mismatch case：

```cpp
    BatchExecutionContext corrupted_prefill_slot_context = prefill_context;
    corrupted_prefill_slot_context.prefill_entries[0].request_slot += 17;

    bool prefill_slot_threw = false;
    std::string prefill_slot_error;
    try {
      static_cast<void>(worker.ExecuteIteration(corrupted_prefill_slot_context));
    } catch (const std::runtime_error& ex) {
      prefill_slot_threw = true;
      prefill_slot_error = ex.what();
    }
    if (!prefill_slot_threw) {
      throw std::runtime_error(
          "prefill iteration should reject staged request-slot identity mismatches");
    }
    if (prefill_slot_error.find("staged prefill request slot") == std::string::npos) {
      throw std::runtime_error(
          "prefill mismatch should fail specifically on staged request-slot identity mismatch");
    }

    BatchExecutionContext corrupted_prefill_chunk_context = prefill_context;
    corrupted_prefill_chunk_context.prefill_entries[0].chunk_start += 1;
    corrupted_prefill_chunk_context.prefill_entries[0].chunk_end += 1;

    bool prefill_chunk_threw = false;
    std::string prefill_chunk_error;
    try {
      static_cast<void>(worker.ExecuteIteration(corrupted_prefill_chunk_context));
    } catch (const std::runtime_error& ex) {
      prefill_chunk_threw = true;
      prefill_chunk_error = ex.what();
    }
    if (!prefill_chunk_threw) {
      throw std::runtime_error(
          "prefill iteration should reject staged chunk-span identity mismatches");
    }
    if (prefill_chunk_error.find("staged prefill chunk span") == std::string::npos) {
      throw std::runtime_error(
          "prefill mismatch should fail specifically on staged chunk-span identity mismatch");
    }
```

- [ ] **Step 2: 运行 `test_gpu_worker`，确认它先在 prefill mismatch 上失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
`gpu_worker` 失败，并提示 “prefill iteration should reject staged request-slot identity mismatches” 或 “prefill iteration should reject staged chunk-span identity mismatches”
```

- [ ] **Step 3: 写最小实现，让 `GPUWorker` prefill 路径真正消费 staged prefill metadata**

先把 `mytrue_vllm/src/runtime/gpu_worker.cpp` 头部 include 改成：

```cpp
#include "runtime/gpu_worker.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "common/cuda_utils.h"
#include "runtime/attention_metadata.h"
#include "runtime/staged_decode_metadata.h"
#include "runtime/staged_prefill_metadata.h"
```

再把 `mytrue_vllm/src/runtime/gpu_worker.cpp` 中的 prefill 部分替换为：

```cpp
  const StagedPrefillExecutionMetadataBatch staged_prefill_batch =
      MaterializeStagedPrefillMetadata(
          metadata_arena_.prefill_view(),
          static_cast<std::int32_t>(context.prefill_entries.size()),
          compute_stream_);
  if (staged_prefill_batch.entries.size() != context.prefill_entries.size()) {
    throw std::runtime_error(
        "staged prefill batch entry count does not match prefill execution entries");
  }

  result.prefill_results.reserve(context.prefill_entries.size());
  for (std::size_t prefill_idx = 0; prefill_idx < context.prefill_entries.size(); ++prefill_idx) {
    const PrefillExecutionEntry& entry = context.prefill_entries[prefill_idx];
    const StagedPrefillExecutionMetadataEntry& staged =
        staged_prefill_batch.entries[prefill_idx];
    if (staged.request_slot != entry.request_slot) {
      throw std::runtime_error(
          "staged prefill request slot does not match prefill execution entry");
    }
    if (staged.sequence_id != entry.sequence_id) {
      throw std::runtime_error(
          "staged prefill sequence id does not match prefill execution entry");
    }
    if (staged.chunk_start != entry.chunk_start || staged.chunk_end != entry.chunk_end) {
      throw std::runtime_error(
          "staged prefill chunk span does not match prefill execution entry");
    }

    PrefillExecutionOutput prefill_output;
    prefill_output.request_id = entry.request_id;
    prefill_output.request_slot = staged.request_slot;
    prefill_output.sequence_id = staged.sequence_id;
    prefill_output.chunk_start = staged.chunk_start;
    prefill_output.chunk_end = staged.chunk_end;
    prefill_output.model_output = model_runner_.RunPrefillChunk(
        entry.prompt_token_ids,
        staged.chunk_start,
        staged.chunk_end,
        compute_stream_,
        staged.sequence_id);
    prefill_output.physical_blocks = model_runner_.PhysicalBlocksForTokenRange(
        staged.sequence_id,
        staged.chunk_start,
        staged.chunk_end);
    result.prefill_results.push_back(std::move(prefill_output));
  }
```

把 `mytrue_vllm/CMakeLists.txt` 中 `qwen_infer` target 的 runtime source 列表改成：

```cmake
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp
  src/runtime/staged_prefill_metadata.cpp
  src/runtime/model_runner.cpp
  src/runtime/gpu_worker.cpp
```

把同一个文件中 `test_gpu_worker` target 的 runtime source 列表改成：

```cmake
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp
  src/runtime/staged_prefill_metadata.cpp
  src/runtime/model_runner.cpp
  src/runtime/gpu_worker.cpp
```

- [ ] **Step 4: 重新运行 C++ 回归，确认 prefill staged metadata 已经真正接入**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_prefill_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R staged_prefill_metadata -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R model_runner_prefill_chunk_stream -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
1/1 Test #staged_prefill_metadata ... Passed
1/1 Test #model_runner_prefill_chunk_stream ... Passed
1/1 Test #gpu_worker ... Passed
```

- [ ] **Step 5: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/src/runtime/gpu_worker.cpp mytrue_vllm/tests/cpp/test_gpu_worker.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: materialize staged prefill metadata in gpu worker"
```

## Task 4: Update README and Run the Phase 5D Verification Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 更新 README，把 Phase 5D 边界和验证入口写清楚**

把 `mytrue_vllm/README.md` 中当前的 `Phase 5C boundary:` 小节替换为：

```md
Phase 5D boundary:

- `GPUWorker` 继续使用 `metadata_stream_` 负责 decode / prefill metadata staging，并通过 `metadata_ready_event_` 把 decode-side 与 paged chunked-prefill-side 的 staged metadata materialization 交接给 `compute_stream_`。
- `ModelRunner -> QwenModel` 现在为 `RunPrefillChunk(...)` / `ForwardPrefillChunkArgmax(...)` 提供了 paged chunked-prefill internal stream-aware 重载，但 `LLMEngine` 的外部调用语义保持不变。
- 本阶段的 stream-aware 只覆盖 staged prefill metadata D2H materialization，以及 chunked-prefill 内部逐 token 复用的 decode-side CUDA-backed linear/GEMM 子链路。
- 这仍不是 full device-native prefill：`ForwardPrefillArgmax(...)`、`DecoderLayer::ForwardPrefill(...)`、`DecoderLayer::ForwardPrefillPaged(...)`、`ContinuousKVCache` prefill 路径、`embedding.cu`、`rmsnorm.cu`、`rope.cu`、`paged_attention.cu` 与 `PagedKVCache::WriteToken(...)` 都保持当前语义。
```

把 `README` 里的 focused C++ tests 小节替换为：

```md
Phase 5D focused C++ tests:

- `test_runtime_base`
- `test_model_runner_decode_stream`
- `test_staged_decode_metadata`
- `test_staged_prefill_metadata`
- `test_model_runner_prefill_chunk_stream`
- `test_gpu_worker`
```

把 Python integration 小节中的重点验证命令替换为：

````md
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
````

- [ ] **Step 2: 跑完整的 C++ 验证矩阵**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
```

Expected:

```text
100% tests passed, 0 tests failed
```

- [ ] **Step 3: 跑 Phase 5D 关键 Python integration 回归**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

Expected:

```text
test_chunked_prefill_integration.py::test_chunked_prefill_matches_reference PASSED
test_gpuworker_metadata_trace_integration.py::test_gpuworker_metadata_trace_exposes_transfer_stats PASSED
test_predicted_decode_trace_integration.py::test_predicted_decode_trace_matches_actual PASSED
test_continuous_batching_mixed_requests.py::test_continuous_batching_mixed_requests_match_independent_reference PASSED
test_paged_block_boundary_integration.py::test_paged_block_boundary_growth PASSED
```

- [ ] **Step 4: 记录任务完成状态**

Run:

```powershell
Test-Path .git
```

Expected:

```text
False
```

如果返回 `True`，再执行：

```powershell
git add mytrue_vllm/README.md
git commit -m "docs: record phase 5d paged chunked-prefill boundary"
```

## Verification Matrix

按下面顺序做最终验收：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

最终验收标准：

- `GPUWorker` prefill 路径已经调用 `MaterializeStagedPrefillMetadata(...)`
- `GPUWorker` 对 `request_slot / sequence_id / chunk_start / chunk_end` 做 staged-vs-entry 一致性校验
- `ModelRunner -> QwenModel` 拥有 `RunPrefillChunk(..., cudaStream_t, ...)` / `ForwardPrefillChunkArgmax(..., cudaStream_t, ...)`
- chunked-prefill 内部逐 token 调用的 decode-side CUDA-backed linear/GEMM 子链路显式归属 `compute_stream_`
- `prompt_token_ids` 仍然来自 `PrefillExecutionEntry`
- `LLMEngine` 外部调用语义不变
- `ForwardPrefillArgmax(...)`、`DecoderLayer::ForwardPrefill(...)`、`DecoderLayer::ForwardPrefillPaged(...)` 与 `ContinuousKVCache` prefill 路径不变
- `Phase 5C` 的 decode-only internal stream-aware 不退化
- 全量 C++ 测试通过，关键 Python integration 通过

## Self-Review

**1. Spec coverage**

- 目标 “让 paged chunked-prefill 真正消费 staged prefill metadata”：
  - Task 1 新增 `staged_prefill_metadata`
  - Task 3 把它接入 `GPUWorker`
- 目标 “让 chunked-prefill 内部逐 token decode 路径显式归属 compute_stream_”：
  - Task 2 新增 `RunPrefillChunk(..., compute_stream, ...)`
  - Task 3 让 `GPUWorker` 调用 stream-aware prefill-chunk 入口
- 目标 “保持 `LLMEngine`、full prefill、continuous backend 不变”：
  - File Map 的 `Explicitly Do Not Modify` 已显式锁定边界
  - Task 4 README 也会把边界写清楚

**2. Placeholder scan**

- 本计划不包含占位词或“后续再补”式描述
- 每个 Task 都给出了精确文件路径、具体代码块、运行命令与预期结果
- 每个 Task 的 Commit 步骤都明确处理了当前无 `.git/` 的情况

**3. Type consistency**

- `MaterializeStagedPrefillMetadata(...)` 在头文件、实现文件、`GPUWorker` 调用处统一使用签名：
  - `const PrefillDeviceMetadataView&`
  - `std::int32_t prefill_entry_count`
  - `cudaStream_t stream`
- `RunPrefillChunk(...)` 在 `ModelRunner` 中统一使用签名：
  - `(prompt_token_ids, start, end, cudaStream_t compute_stream, sequence_id)`
- `ForwardPrefillChunkArgmax(...)` 在 `QwenModel` 中统一使用签名：
  - `(prompt_token_ids, start, end, KVCacheBackend&, cudaStream_t compute_stream, sequence_id)`
- `ForwardDecodeArgmax(...)` 的 predicted-path stream-aware 重载统一使用签名：
  - `(token_id, position, KVCacheBackend&, cudaStream_t compute_stream, sequence_id)`
