# Phase 6B Single-Request Full-Prefill Staged Metadata Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改动 scheduler / `GPUWorker` 多请求主路径的前提下，把 single-request paged full prefill 接入 staged prefill metadata 语义，并让这条链具备可测试的 metadata transfer observability。

**Architecture:** 本阶段不重写 full prefill 的数学执行主链，也不把它并入 `GPUWorker::ExecuteIteration(...)`。实现上只新增一个 single-request full-prefill execution context，给 `ExecutionMetadataArena` 增加对应的 prefill-only staging overload，再让 `ModelRunner::RunPrefill(prompt_token_ids, sequence_id)` 走 `metadata_stream_ -> metadata_ready_event_ -> compute_stream_ -> MaterializeStagedPrefillMetadata(...) -> direct full-prefill execute body` 这条窄执行链。显式 `RunPrefill(..., cudaStream_t, ...)` 保持 direct path，用来充当对照基线。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, `pytest`, `uv`, existing `ExecutionMetadataArena`, `MaterializeStagedPrefillMetadata(...)`, `ModelRunner`, `QwenModel`, `PagedKVCache`

---

> 约束说明 1：当前工作区没有 `.git`。如果执行时 `Test-Path .git` 仍然返回 `False`，则跳过每个 Task 里的 Commit 步骤。  
> 约束说明 2：所有 Python 命令继续使用 `uv`，不要使用系统 `python` / `pip`。  
> 约束说明 3：本阶段只覆盖 `single-request paged full prefill staged metadata`，不扩展到 `Scheduler`、`BatchMetadata`、`PredictedDecodeBatchMetadata`、`GPUWorker::ExecuteIteration(...)`、`token packing`、`CUDA Graph`、`device-native prefill kernel`。  
> 约束说明 4：本阶段不修改 `QwenModel::ForwardPrefillArgmax(...)` 的数学语义，也不修改 `embedding.cu`、`rmsnorm.cu`、`dense_attention.cu`、`PagedKVCache::WriteToken(...)`。  

## File Map

### Create

- `mytrue_vllm/include/runtime/full_prefill_execution_context.h`
  - 定义 single-request full-prefill host metadata buffer、execution context、builder 和 validation / serialized-bytes 规则。
- `mytrue_vllm/src/runtime/full_prefill_execution_context.cpp`
  - 实现 single-request full-prefill execution context 的构建、校验和 metadata byte 统计。

### Modify

- `mytrue_vllm/CMakeLists.txt`
  - 把 `full_prefill_execution_context.cpp` 链接到会编译 `model_runner.cpp` 或直接测试 metadata arena 的目标里。
- `mytrue_vllm/include/runtime/execution_metadata_arena.h`
  - 为 single-request full-prefill context 增加 `Stage(...)` overload。
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
  - 复用现有 `StageVector(...)` 路径，只发布 prefill device view，不发布 decode device view。
- `mytrue_vllm/include/runtime/model_runner.h`
  - 增加 full-prefill staged trace 结构、trace accessor、metadata stream / event / arena 成员，以及 direct execute helper 声明。
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 让 owned `RunPrefill(prompt_token_ids, sequence_id)` 走 staged prefill metadata 链；让显式 `RunPrefill(..., cudaStream_t, ...)` 保持 direct path。
- `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
  - 补 single-request full-prefill context 的 prefill-only staging 单测。
- `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`
  - 把现有 full-prefill stream regression 扩展成 staged metadata ownership regression。
- `mytrue_vllm/README.md`
  - 记录 Phase 6B 边界、focused C++ checks，以及“这仍然不是 full device-native prefill”的结论。

### Explicitly Do Not Modify

- `mytrue_vllm/src/runtime/gpu_worker.cpp`
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- `mytrue_vllm/src/runtime/batch_metadata.cpp`
- `mytrue_vllm/src/runtime/predicted_decode_metadata.cpp`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/main.cpp`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`

## Task 1: Write the Failing Regression for Owned Full-Prefill Staged Metadata

**Files:**
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`

- [ ] **Step 1: 先把现有 full-prefill stream regression 改成“direct path vs owned staged path”的失败测试**

把 `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp` 里的 owned-path 断言扩成下面这组检查：

```cpp
    const mytrue_vllm::FullPrefillExecutionTrace& baseline_trace =
        baseline_runner.last_full_prefill_trace();
    if (baseline_trace.used_staged_prefill_metadata) {
      throw std::runtime_error("explicit null-stream baseline should stay on direct full-prefill path");
    }
    if (baseline_trace.metadata_transfer.metadata_bytes != 0 ||
        baseline_trace.metadata_transfer.metadata_copy_count != 0 ||
        baseline_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error("direct baseline should not report staged metadata transfer");
    }

    const mytrue_vllm::FullPrefillExecutionTrace& owned_trace =
        owned_runner.last_full_prefill_trace();
    if (!owned_trace.used_staged_prefill_metadata) {
      throw std::runtime_error("default owned full prefill should use staged prefill metadata");
    }
    if (owned_trace.staged_entry_count != 1) {
      throw std::runtime_error("owned full prefill should materialize exactly one staged entry");
    }
    if (owned_trace.request_slot != 0) {
      throw std::runtime_error("owned full prefill should use request slot zero");
    }
    if (owned_trace.sequence_id != owned_sequence_id) {
      throw std::runtime_error("owned full prefill staged sequence id should match");
    }
    if (owned_trace.chunk_start != 0 ||
        owned_trace.chunk_end != static_cast<std::int32_t>(prompt_token_ids.size())) {
      throw std::runtime_error("owned full prefill staged span should cover the whole prompt");
    }
    if (owned_trace.metadata_transfer.metadata_bytes != 4 * sizeof(std::int32_t)) {
      throw std::runtime_error("owned full prefill should stage four int32 metadata arrays");
    }
    if (owned_trace.metadata_transfer.metadata_copy_count != 4) {
      throw std::runtime_error("owned full prefill should copy four metadata arrays");
    }
    if (!owned_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error("first owned full prefill should grow the metadata arena buffers");
    }

    const mytrue_vllm::FullPrefillExecutionTrace& external_trace =
        external_runner.last_full_prefill_trace();
    if (external_trace.used_staged_prefill_metadata) {
      throw std::runtime_error("explicit external-stream full prefill should stay on direct path");
    }
    if (external_trace.metadata_transfer.metadata_bytes != 0 ||
        external_trace.metadata_transfer.metadata_copy_count != 0 ||
        external_trace.metadata_transfer.device_buffer_resized) {
      throw std::runtime_error("explicit external-stream path should not report staged metadata transfer");
    }
```

保留现有 prefill parity、block layout parity 和 post-prefill decode parity 断言不变。这个测试现在应该因为 `FullPrefillExecutionTrace` / `last_full_prefill_trace()` 不存在而编译失败。

- [ ] **Step 2: 只编译这个现有目标，确认红灯确实卡在新 trace 接口缺失**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 编译失败
- 关键错误应落在：
  - `FullPrefillExecutionTrace` 未声明，或
  - `ModelRunner` 没有 `last_full_prefill_trace()` 成员

- [ ] **Step 3: 记录这个红灯，后面所有实现都以这个测试转绿为终点**

把失败命令和第一条关键报错摘录到执行记录里。后面 Task 2 做完之后不要急着关这个测试，要等 Task 3 的 ModelRunner staged orchestration 真正补齐后再转绿。

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp
  git commit -m "test: require staged metadata trace for owned full prefill"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add a Single-Request Full-Prefill Context and Arena Staging Overload

**Files:**
- Create: `mytrue_vllm/include/runtime/full_prefill_execution_context.h`
- Create: `mytrue_vllm/src/runtime/full_prefill_execution_context.cpp`
- Modify: `mytrue_vllm/include/runtime/execution_metadata_arena.h`
- Modify: `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 新建 single-request full-prefill context 头文件**

新建 `mytrue_vllm/include/runtime/full_prefill_execution_context.h`：

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mytrue_vllm {

struct FullPrefillHostMetadataBuffer {
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
  std::vector<std::int32_t> request_slots;
};

struct SingleFullPrefillExecutionContext {
  std::int32_t request_slot = 0;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> prompt_token_ids;
  FullPrefillHostMetadataBuffer prefill_host;

  void Validate() const;
  std::size_t SerializedMetadataBytes() const;
};

SingleFullPrefillExecutionContext BuildSingleFullPrefillExecutionContext(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id,
    std::int32_t request_slot = 0);

}  // namespace mytrue_vllm
```

- [ ] **Step 2: 实现 context builder、Validate 和 SerializedMetadataBytes**

新建 `mytrue_vllm/src/runtime/full_prefill_execution_context.cpp`：

```cpp
#include "runtime/full_prefill_execution_context.h"

#include <stdexcept>

namespace mytrue_vllm {

namespace {

std::size_t SerializedBytesForVector(const std::vector<std::int32_t>& values) {
  return values.size() * sizeof(std::int32_t);
}

}  // namespace

void SingleFullPrefillExecutionContext::Validate() const {
  if (sequence_id < 0) {
    throw std::runtime_error("single full-prefill context requires a non-negative sequence id");
  }
  if (prompt_token_ids.empty()) {
    throw std::runtime_error("single full-prefill context requires non-empty prompt tokens");
  }
  if (request_slot < 0) {
    throw std::runtime_error("single full-prefill context requires a non-negative request slot");
  }
  if (chunk_start != 0) {
    throw std::runtime_error("single full-prefill context must start at token zero");
  }
  if (chunk_end != static_cast<std::int32_t>(prompt_token_ids.size())) {
    throw std::runtime_error("single full-prefill context must cover the whole prompt");
  }
  if (prefill_host.sequence_ids.size() != 1 ||
      prefill_host.chunk_starts.size() != 1 ||
      prefill_host.chunk_ends.size() != 1 ||
      prefill_host.request_slots.size() != 1) {
    throw std::runtime_error("single full-prefill context must publish exactly one staged prefill entry");
  }
  if (prefill_host.sequence_ids[0] != sequence_id ||
      prefill_host.chunk_starts[0] != chunk_start ||
      prefill_host.chunk_ends[0] != chunk_end ||
      prefill_host.request_slots[0] != request_slot) {
    throw std::runtime_error("single full-prefill host metadata must mirror the context fields");
  }
}

std::size_t SingleFullPrefillExecutionContext::SerializedMetadataBytes() const {
  return SerializedBytesForVector(prefill_host.sequence_ids) +
         SerializedBytesForVector(prefill_host.chunk_starts) +
         SerializedBytesForVector(prefill_host.chunk_ends) +
         SerializedBytesForVector(prefill_host.request_slots);
}

SingleFullPrefillExecutionContext BuildSingleFullPrefillExecutionContext(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id,
    std::int32_t request_slot) {
  SingleFullPrefillExecutionContext context;
  context.request_slot = request_slot;
  context.sequence_id = sequence_id;
  context.chunk_start = 0;
  context.chunk_end = static_cast<std::int32_t>(prompt_token_ids.size());
  context.prompt_token_ids = prompt_token_ids;
  context.prefill_host.sequence_ids = {sequence_id};
  context.prefill_host.chunk_starts = {0};
  context.prefill_host.chunk_ends = {context.chunk_end};
  context.prefill_host.request_slots = {request_slot};
  context.Validate();
  return context;
}

}  // namespace mytrue_vllm
```

- [ ] **Step 3: 给 `ExecutionMetadataArena` 增加 single full-prefill context 的 `Stage(...)` overload**

在 `mytrue_vllm/include/runtime/execution_metadata_arena.h` 增加：

```cpp
#include "runtime/full_prefill_execution_context.h"

class ExecutionMetadataArena {
 public:
  const MetadataTransferStats& Stage(
      const BatchExecutionContext& context,
      cudaStream_t stream);
  const MetadataTransferStats& Stage(
      const SingleFullPrefillExecutionContext& context,
      cudaStream_t stream);
```

在 `mytrue_vllm/src/runtime/execution_metadata_arena.cpp` 增加一个只发布 prefill metadata 的 overload：

```cpp
const MetadataTransferStats& ExecutionMetadataArena::Stage(
    const SingleFullPrefillExecutionContext& context,
    cudaStream_t stream) {
  ClearPublishedState();
  context.Validate();

  PrefillDeviceMetadataView prefill_view;
  MetadataTransferStats stats;

  prefill_view.sequence_ids = StageVector(
      context.prefill_host.sequence_ids,
      prefill_sequence_ids_buffer_,
      stats,
      stream);
  prefill_view.chunk_starts = StageVector(
      context.prefill_host.chunk_starts,
      prefill_chunk_starts_buffer_,
      stats,
      stream);
  prefill_view.chunk_ends = StageVector(
      context.prefill_host.chunk_ends,
      prefill_chunk_ends_buffer_,
      stats,
      stream);
  prefill_view.request_slots = StageVector(
      context.prefill_host.request_slots,
      prefill_request_slots_buffer_,
      stats,
      stream);

  prefill_view_ = prefill_view;
  stats_ = stats;
  return stats_;
}
```

注意这里不要发布任何 decode view 指针，`decode_view_` 必须保持清空状态。

- [ ] **Step 4: 给 arena 单测补 single-request prefill-only staging 验证**

在 `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp` 增加：

```cpp
mytrue_vllm::SingleFullPrefillExecutionContext MakeSinglePrefillContext() {
  return mytrue_vllm::BuildSingleFullPrefillExecutionContext({31, 32, 33, 34}, 123, 0);
}
```

并在 `main()` 里新增一段验证：

```cpp
    const mytrue_vllm::SingleFullPrefillExecutionContext single_prefill_context =
        MakeSinglePrefillContext();
    const mytrue_vllm::MetadataTransferStats& single_prefill_stats =
        arena.Stage(single_prefill_context, stream);
    MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (single_prefill_stats.metadata_bytes != single_prefill_context.SerializedMetadataBytes()) {
      throw std::runtime_error("single full-prefill metadata bytes should match serialized size");
    }
    if (single_prefill_stats.metadata_copy_count != 4) {
      throw std::runtime_error("single full-prefill staging should copy four metadata arrays");
    }
    if (arena.decode_view().block_tables != nullptr ||
        arena.decode_view().block_table_indptr != nullptr ||
        arena.decode_view().query_positions != nullptr ||
        arena.decode_view().kv_seq_lens != nullptr ||
        arena.decode_view().sequence_ids != nullptr ||
        arena.decode_view().request_slots != nullptr) {
      throw std::runtime_error("single full-prefill staging should leave decode view cleared");
    }
    if (arena.prefill_view().sequence_ids == nullptr ||
        arena.prefill_view().chunk_starts == nullptr ||
        arena.prefill_view().chunk_ends == nullptr ||
        arena.prefill_view().request_slots == nullptr) {
      throw std::runtime_error("single full-prefill staging should publish all prefill pointers");
    }
```

- [ ] **Step 5: 把新源文件接进相关 CMake 目标**

在 `mytrue_vllm/CMakeLists.txt` 中，把 `src/runtime/full_prefill_execution_context.cpp` 加到下面这些目标的源列表里：

```cmake
qwen_infer
test_model_runner_decode_stream
test_model_runner_prefill_chunk_stream
test_model_runner_full_prefill_stream
test_execution_metadata_arena
test_gpu_worker
```

对 `qwen_infer` 的源列表增加一行：

```cmake
  src/runtime/full_prefill_execution_context.cpp
```

对每个相关测试目标也加同样一行，放在 `src/runtime/execution_metadata_arena.cpp` 或 `src/runtime/model_runner.cpp` 附近，保持运行时源文件聚在一起。

- [ ] **Step 6: 先把 context / arena 单测转绿，确认基础设施单独成立**

运行：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_execution_metadata_arena
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V -R execution_metadata_arena
```

预期：

- `test_execution_metadata_arena` 编译并通过
- `single full-prefill metadata bytes should match serialized size`
- `single full-prefill staging should copy four metadata arrays`

这两类断言都通过

- [ ] **Step 7: 再回看 Task 1 的目标，确认它仍然是红灯，且红灯已经收敛到 `ModelRunner` trace / orchestration 缺失**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream
```

预期：

- 仍然失败
- 失败点不再是 context / arena 缺失，而是 `ModelRunner` 还没有 staged trace surface 或 owned staged path

- [ ] **Step 8: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/full_prefill_execution_context.h mytrue_vllm/src/runtime/full_prefill_execution_context.cpp mytrue_vllm/include/runtime/execution_metadata_arena.h mytrue_vllm/src/runtime/execution_metadata_arena.cpp mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp mytrue_vllm/CMakeLists.txt
  git commit -m "feat: add single full prefill metadata staging context"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Make the Owned ModelRunner Full-Prefill Path Use Staged Metadata

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp`

- [ ] **Step 1: 给 `ModelRunner` 增加 trace surface、metadata stream / event 成员和 direct execute helper**

把 `mytrue_vllm/include/runtime/model_runner.h` 改成下面这组关键声明：

```cpp
#include "runtime/execution_metadata_arena.h"
#include "runtime/full_prefill_execution_context.h"

namespace mytrue_vllm {

struct FullPrefillExecutionTrace {
  bool used_staged_prefill_metadata = false;
  MetadataTransferStats metadata_transfer;
  std::int32_t staged_entry_count = 0;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
};

class ModelRunner {
 public:
  ModelRunner();
  ~ModelRunner();
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;
  ModelRunner(ModelRunner&&) = delete;
  ModelRunner& operator=(ModelRunner&&) = delete;

  // existing public API unchanged ...
  const FullPrefillExecutionTrace& last_full_prefill_trace() const {
    return last_full_prefill_trace_;
  }

 private:
  void ResetFullPrefillTrace();
  ModelStepOutput RunPrefillDirect(
      const std::vector<std::int32_t>& prompt_token_ids,
      cudaStream_t compute_stream,
      std::int32_t sequence_id);

  QwenModel model_;
  std::unique_ptr<KVCacheBackend> kv_cache_;
  ExecutionMetadataArena metadata_arena_;
  cudaStream_t metadata_stream_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  cudaEvent_t metadata_ready_event_ = nullptr;
  FullPrefillExecutionTrace last_full_prefill_trace_;
};
```

- [ ] **Step 2: 在构造 / 析构里把 metadata stream、compute stream、event 的生命周期一次性管好**

把 `mytrue_vllm/src/runtime/model_runner.cpp` 的构造 / 析构改成下面这组结构：

```cpp
ModelRunner::ModelRunner() {
  try {
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream_));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream_));
    MYTRUE_CUDA_CHECK(cudaEventCreateWithFlags(&metadata_ready_event_, cudaEventDisableTiming));
  } catch (...) {
    if (metadata_ready_event_ != nullptr) {
      cudaEventDestroy(metadata_ready_event_);
      metadata_ready_event_ = nullptr;
    }
    if (compute_stream_ != nullptr) {
      cudaStreamDestroy(compute_stream_);
      compute_stream_ = nullptr;
    }
    if (metadata_stream_ != nullptr) {
      cudaStreamDestroy(metadata_stream_);
      metadata_stream_ = nullptr;
    }
    throw;
  }
}

ModelRunner::~ModelRunner() {
  if (metadata_ready_event_ != nullptr) {
    cudaEventDestroy(metadata_ready_event_);
  }
  if (compute_stream_ != nullptr) {
    cudaStreamDestroy(compute_stream_);
  }
  if (metadata_stream_ != nullptr) {
    cudaStreamDestroy(metadata_stream_);
  }
}

void ModelRunner::ResetFullPrefillTrace() {
  last_full_prefill_trace_ = {};
}
```

- [ ] **Step 3: 把显式 stream overload 保持为 direct path，把 owned overload 改成 staged path**

在 `mytrue_vllm/src/runtime/model_runner.cpp` 中，把 prefill 相关实现改成下面这个结构：

```cpp
ModelStepOutput ModelRunner::RunPrefillDirect(
    const std::vector<std::int32_t>& prompt_token_ids,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  return model_.ForwardPrefillArgmax(
      prompt_token_ids,
      GetKVCacheBackend(),
      compute_stream,
      sequence_id);
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    cudaStream_t compute_stream,
    std::int32_t sequence_id) {
  ResetFullPrefillTrace();
  return RunPrefillDirect(prompt_token_ids, compute_stream, sequence_id);
}

ModelStepOutput ModelRunner::RunPrefill(
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t sequence_id) {
  ResetFullPrefillTrace();

  if (dynamic_cast<PagedKVCache*>(&GetKVCacheBackend()) == nullptr) {
    return RunPrefillDirect(prompt_token_ids, compute_stream_, sequence_id);
  }
  if (sequence_id < 0) {
    throw std::runtime_error("owned staged full prefill requires a valid paged sequence id");
  }

  const SingleFullPrefillExecutionContext context =
      BuildSingleFullPrefillExecutionContext(prompt_token_ids, sequence_id, 0);
  last_full_prefill_trace_.metadata_transfer = metadata_arena_.Stage(context, metadata_stream_);

  MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready_event_, metadata_stream_));
  MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0));

  const StagedPrefillExecutionMetadataBatch staged_batch =
      MaterializeStagedPrefillMetadata(metadata_arena_.prefill_view(), 1, compute_stream_);
  if (staged_batch.entries.size() != 1) {
    throw std::runtime_error("owned staged full prefill should materialize exactly one entry");
  }

  const StagedPrefillExecutionMetadataEntry& staged = staged_batch.entries[0];
  if (staged.request_slot != context.request_slot ||
      staged.sequence_id != context.sequence_id ||
      staged.chunk_start != context.chunk_start ||
      staged.chunk_end != context.chunk_end) {
    throw std::runtime_error("materialized staged full prefill entry does not match the built context");
  }

  last_full_prefill_trace_.used_staged_prefill_metadata = true;
  last_full_prefill_trace_.staged_entry_count = 1;
  last_full_prefill_trace_.request_slot = staged.request_slot;
  last_full_prefill_trace_.sequence_id = staged.sequence_id;
  last_full_prefill_trace_.chunk_start = staged.chunk_start;
  last_full_prefill_trace_.chunk_end = staged.chunk_end;

  return RunPrefillDirect(prompt_token_ids, compute_stream_, sequence_id);
}
```

这里有两个非常重要的边界：

- `RunPrefill(prompt_token_ids, cudaStream_t, sequence_id)` 必须继续是 direct path，这样 null-stream baseline 和 external-stream path 才能继续作为对照组。
- 只有默认 owned path `RunPrefill(prompt_token_ids, sequence_id)` 才走 staged metadata ownership。

- [ ] **Step 4: 重新编译并运行 full-prefill stream regression，让它从“纯 stream parity”升级为“staged ownership + parity”都通过**

运行：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_full_prefill_stream test_model_runner_prefill_chunk_stream test_model_runner_decode_stream test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V -R "model_runner_(decode_stream|prefill_chunk_stream|full_prefill_stream)|gpu_worker"
```

预期：

- `test_model_runner_full_prefill_stream` PASS
- `test_model_runner_prefill_chunk_stream` PASS
- `test_model_runner_decode_stream` PASS
- `test_gpu_worker` PASS

其中 `test_model_runner_full_prefill_stream` 应同时验证：

- null-stream baseline direct path
- external-stream direct path
- default owned path staged metadata ownership
- full prefill parity
- post-prefill decode parity

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/tests/cpp/test_model_runner_full_prefill_stream.cpp
  git commit -m "feat: stage owned full prefill metadata in model runner"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Update README and Run the Phase 6B Closeout Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 在 README 里把 Phase 6B 的边界写清楚**

在 `mytrue_vllm/README.md` 的 `Phase 6A boundary:` 后面新增：

```md
Phase 6B boundary:

- the default owned `ModelRunner::RunPrefill(prompt_token_ids, sequence_id)` path now stages a single full-prefill metadata entry through `ExecutionMetadataArena`
- full-prefill staging in this phase only covers control-plane metadata ownership; the mathematical full-prefill path still runs through `ForwardPrefillArgmax(...)`
- explicit `RunPrefill(..., nullptr, ...)` and `RunPrefill(..., external_stream, ...)` remain direct-path baselines for regression coverage
- this is still not full device-native prefill; `prompt_token_ids`, `embedding`, `rmsnorm`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside the staged/device-native scope
```

在测试章节补一组 focused C++ checks：

```md
Phase 6B focused C++ checks:

- `test_execution_metadata_arena`
- `test_model_runner_full_prefill_stream`
- `test_model_runner_prefill_chunk_stream`
- `test_model_runner_decode_stream`
- `test_gpu_worker`
```

不要新增任何声称“single-request full prefill JSON steps 已暴露 metadata stats”的文案，因为这阶段我们没有改 `main.cpp` / `GenerationResult` 输出。

- [ ] **Step 2: 运行 C++ 全量回归，确认 arena overload 和 ModelRunner staged path 都没有破坏已有能力**

运行：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
```

预期：

- C++ 全量 `ctest` PASS

- [ ] **Step 3: 运行 carried-forward Python 集成矩阵，确认 6B 没有让 paged full prefill / chunked prefill / decode 行为回退**

运行：

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_default_paged_backend.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

预期：

- `test_default_paged_backend.py` PASS
- `test_chunked_prefill_integration.py` PASS
- `test_paged_decode_step.py` PASS
- `test_full_prefill_matches_chunked_prefill.py` PASS

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md
  git commit -m "docs: record phase 6b staged prefill boundary"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Spec Coverage Check

- 设计里“single-request full prefill 接入 staged metadata 语义”的核心要求，由 Task 2 的 context + arena overload 和 Task 3 的 owned `ModelRunner::RunPrefill(...)` staged path 共同覆盖。
- 设计里“保持 full prefill 数学执行主链不变”的要求，由 Task 3 明确保留 `RunPrefillDirect(...) -> model_.ForwardPrefillArgmax(...)` 来满足。
- 设计里“不要提前并入 `GPUWorker` / scheduler / batch 主路径”的要求，由 File Map 的 Explicitly Do Not Modify 和 Task 3 的 direct helper / owned orchestration 边界来保证。
- 设计里“metadata transfer stats 要可观测”的要求，由 `FullPrefillExecutionTrace` 和 `test_model_runner_full_prefill_stream.cpp` 的断言覆盖。
- 设计里“仍不是 full device-native prefill”的要求，由 Task 4 的 README 边界文案明确写出。

## Placeholder Scan

- 本计划没有 `TODO`、`TBD`、`implement later`、`类似 Task N` 之类占位项。
- 所有代码步骤都给出了明确的结构、命名、命令和预期红绿灯。
- 计划中用到的新增命名已经统一为：
  - `SingleFullPrefillExecutionContext`
  - `BuildSingleFullPrefillExecutionContext(...)`
  - `FullPrefillExecutionTrace`
  - `last_full_prefill_trace()`
