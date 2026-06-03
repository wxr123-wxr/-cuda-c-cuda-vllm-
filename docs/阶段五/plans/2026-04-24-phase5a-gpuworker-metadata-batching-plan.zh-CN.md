# Phase 5A GPUWorker Metadata Batching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不破坏 Phase 4B 正确性回归的前提下，把当前批处理执行主链路改造成 `LLMEngine -> BatchExecutionContext -> GPUWorker`，并将 decode/prefill 所需 metadata 做成可复用的 host/device batching 传输面。

**Architecture:** `LLMEngine` 继续负责请求生命周期、调度、trace 汇总和结果回写；新增 `BatchExecutionContext` 作为调度层和执行层之间的稳定快照，把 `BatchMetadata` 与 `PredictedDecodeBatchMetadata` 序列化成连续 host buffer。新增 `GPUWorker` 作为单 GPU 执行边界，内部持有 `ModelRunner`、device metadata arena、`metadata_stream`、`compute_stream` 和 `metadata_ready_event`，先用 `cudaMemcpyAsync` 批量下发 metadata，再执行当前逐请求 prefill/decode 循环并返回结构化结果与传输指标。

**Tech Stack:** `C++17`, `CUDA Runtime`, `CMake`, 现有 `ModelRunner/QwenModel/PagedKVCache`, `pytest`, `ctest`

---

> 约束说明 1：当前 [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu) 仍是 CPU-only 实现，`DecodeAttentionMetadata::block_table` 仍由 host pointer 驱动。因此 Phase 5A 的成功标准是“worker 边界成立 + metadata batched H2D 成立 + trace/metric 可观测”，不是“paged attention 已直接消费 device metadata 指针”。
>
> 约束说明 2：当前目录不是 git 仓库。如果后续实现目录仍然没有 `.git/`，可以跳过每个 Task 里的 Commit 步骤，直接进入下一项。

## File Map

### Create

- `mytrue_vllm/include/runtime/batch_execution_context.h`
  - 定义 Phase 5A 的 host 侧执行快照、decode/prefill entry、连续 metadata buffer 和校验接口。
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
  - 从 `IterationPlan + BatchMetadata + PredictedDecodeBatchMetadata + RequestState*` 构造 `BatchExecutionContext`。
- `mytrue_vllm/include/runtime/execution_metadata_arena.h`
  - 定义 device metadata arena、device 侧 view 和 metadata 传输统计。
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
  - 负责 SoA buffer 的容量管理、`cudaMemcpyAsync` staging 和 resize 统计。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 定义 `GPUWorker`、`IterationExecutionResult`、decode/prefill 执行结果结构。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 负责 worker 生命周期、stream/event 管理、metadata H2D、逐 iteration 执行。
- `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
  - 校验 `BatchExecutionContext` 连续化布局、slot 映射和错误处理。
- `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
  - 校验 metadata arena 的 async 拷贝、容量复用和 copy/bytes 统计。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 用 toy Qwen fixture 跑 worker 的 prefill/decode 执行路径和 metadata trace。
- `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
  - 端到端验证 `qwen_infer` 暴露 Phase 5A metadata batching 指标。

### Modify

- `mytrue_vllm/include/runtime/device_buffer.h`
- `mytrue_vllm/src/runtime/device_buffer.cpp`
  - 增加 async copy 与“只增不缩”的 capacity 语义，供 metadata arena 复用。
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 用 `GPUWorker` 替代 batch 路径上的 `ModelRunner` 直接调用；回写 worker 结果到 `BatchGenerationResult`。
- `mytrue_vllm/src/main.cpp`
  - 把 Phase 5A 新 trace 字段写入 `dump-steps-json`。
- `mytrue_vllm/CMakeLists.txt`
  - 注册新 runtime source 和新增 C++ 测试。
- `mytrue_vllm/README.md`
  - 更新当前架构说明、测试命令和 batch output 字段。

## Task 1: Build `BatchExecutionContext`

**Files:**
- Create: `mytrue_vllm/include/runtime/batch_execution_context.h`
- Create: `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- Create: `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 `BatchExecutionContext` 的失败测试**

```cpp
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/predicted_decode_metadata.h"

namespace {

mytrue_vllm::ModelConfig MakeModelConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.intermediate_size = 16;
  cfg.num_hidden_layers = 1;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 2;
  return cfg;
}

mytrue_vllm::RequestState MakeRequestState(
    const std::string& request_id,
    std::int32_t prompt_tokens,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t sequence_id) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids.assign(static_cast<std::size_t>(prompt_tokens), 1);
  request.all_token_ids = request.prompt_token_ids;
  request.num_prompt_tokens = prompt_tokens;
  request.cur_seq_len = prompt_tokens;
  request.max_new_tokens = max_new_tokens;
  return mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      0,
      sequence_id);
}

}  // namespace

int main() {
  mytrue_vllm::PagedKVCache cache;
  cache.Allocate(MakeModelConfig(), 32, 4);

  const std::int32_t decode_sequence_id = cache.CreateSequence();
  const std::int32_t prefill_sequence_id = cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 4; ++idx) {
    cache.AppendTokenSlot(decode_sequence_id);
  }
  cache.AppendTokenSlot(prefill_sequence_id);

  mytrue_vllm::RequestState decode_state =
      MakeRequestState("decode", 3, 2, 0, decode_sequence_id);
  decode_state.request.generated_token_ids.push_back(77);
  decode_state.request.cur_seq_len = 4;
  decode_state.scheduler_state = mytrue_vllm::SchedulerState::kReadyDecode;

  mytrue_vllm::RequestState prefill_state =
      MakeRequestState("prefill", 5, 1, 1, prefill_sequence_id);
  prefill_state.num_prompt_tokens_consumed = 1;
  prefill_state.request.cur_seq_len = 1;
  prefill_state.scheduler_state = mytrue_vllm::SchedulerState::kRunningPrefill;

  mytrue_vllm::IterationPlan plan;
  plan.decode_request_ids = {"decode"};
  plan.prefill_chunks.push_back({"prefill", prefill_sequence_id, 1, 3});
  plan.total_token_count = 3;

  mytrue_vllm::BatchMetadata batch_metadata;
  batch_metadata.Build(
      plan,
      {&decode_state, &prefill_state},
      {
          {decode_sequence_id, cache.SequencePhysicalBlocks(decode_sequence_id)},
          {prefill_sequence_id, cache.SequencePhysicalBlocks(prefill_sequence_id)},
      });

  mytrue_vllm::PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      batch_metadata,
      {{decode_sequence_id, cache.PredictAppendTokenSlot(decode_sequence_id)}});

  const mytrue_vllm::BatchExecutionContext context =
      mytrue_vllm::BuildBatchExecutionContext(
          plan,
          {&decode_state, &prefill_state},
          batch_metadata,
          predicted_metadata);

  if (context.batch_kind != mytrue_vllm::BatchKind::kMixed) {
    throw std::runtime_error("expected mixed batch kind");
  }
  if (context.decode_entries.size() != 1 || context.prefill_entries.size() != 1) {
    throw std::runtime_error("expected one decode entry and one prefill entry");
  }
  if (context.decode_entries[0].request_slot != 0 ||
      context.prefill_entries[0].request_slot != 1) {
    throw std::runtime_error("request slots should follow original request order");
  }
  if (context.decode_entries[0].input_token_id != 77) {
    throw std::runtime_error("decode input token should come from the last generated token");
  }
  if (context.decode_host.block_table_indptr != std::vector<std::int32_t>{0, 2}) {
    throw std::runtime_error("decode indptr should expose one contiguous span");
  }
  if (context.prefill_host.chunk_starts != std::vector<std::int32_t>{1} ||
      context.prefill_host.chunk_ends != std::vector<std::int32_t>{3}) {
    throw std::runtime_error("prefill chunk bounds should be serialized");
  }
  if (context.prefill_entries[0].prompt_token_ids != std::vector<std::int32_t>{1, 1, 1, 1, 1}) {
    throw std::runtime_error("prefill entry should keep the full prompt token vector");
  }
  if (context.SerializedMetadataBytes() == 0) {
    throw std::runtime_error("serialized metadata bytes must be positive");
  }

  bool threw = false;
  try {
    mytrue_vllm::BatchExecutionContext invalid = context;
    invalid.decode_host.request_slots.clear();
    invalid.Validate();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("Validate() should reject inconsistent decode host buffers");
  }

  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R batch_execution_context -V
```

Expected:

```text
The target "test_batch_execution_context" does not exist
```

- [ ] **Step 3: 实现 `BatchExecutionContext` 及其 builder**

`mytrue_vllm/include/runtime/batch_execution_context.h`

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "runtime/batch_metadata.h"
#include "runtime/predicted_decode_metadata.h"

namespace mytrue_vllm {

struct DecodeExecutionEntry {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t input_token_id = -1;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t block_table_begin = 0;
  std::int32_t block_table_end = 0;
  bool reservation_added_block = false;
};

struct PrefillExecutionEntry {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> prompt_token_ids;
};

struct DecodeHostMetadataBuffer {
  std::vector<std::int32_t> block_tables;
  std::vector<std::int32_t> block_table_indptr;
  std::vector<std::int32_t> query_positions;
  std::vector<std::int32_t> kv_seq_lens;
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> request_slots;
};

struct PrefillHostMetadataBuffer {
  std::vector<std::int32_t> sequence_ids;
  std::vector<std::int32_t> chunk_starts;
  std::vector<std::int32_t> chunk_ends;
  std::vector<std::int32_t> request_slots;
};

struct BatchExecutionContext {
  BatchKind batch_kind = BatchKind::kEmpty;
  std::int32_t total_token_count = 0;
  std::vector<DecodeExecutionEntry> decode_entries;
  std::vector<PrefillExecutionEntry> prefill_entries;
  DecodeHostMetadataBuffer decode_host;
  PrefillHostMetadataBuffer prefill_host;

  void Validate() const;
  std::size_t SerializedMetadataBytes() const;
};

BatchExecutionContext BuildBatchExecutionContext(
    const IterationPlan& plan,
    const std::vector<RequestState*>& request_states,
    const BatchMetadata& batch_metadata,
    const PredictedDecodeBatchMetadata& predicted_metadata);

}  // namespace mytrue_vllm
```

`mytrue_vllm/src/runtime/batch_execution_context.cpp`

```cpp
#include "runtime/batch_execution_context.h"

#include <stdexcept>
#include <unordered_map>

namespace mytrue_vllm {

namespace {

std::int32_t FindRequestSlot(
    const std::vector<RequestState*>& request_states,
    const std::string& request_id) {
  for (const RequestState* state : request_states) {
    if (state != nullptr && state->request.request_id == request_id) {
      return state->arrival_order;
    }
  }
  throw std::runtime_error("execution context referenced an unknown request");
}

const RequestState& FindRequestState(
    const std::vector<RequestState*>& request_states,
    const std::string& request_id) {
  for (const RequestState* state : request_states) {
    if (state != nullptr && state->request.request_id == request_id) {
      return *state;
    }
  }
  throw std::runtime_error("execution context referenced an unknown request");
}

}  // namespace

void BatchExecutionContext::Validate() const {
  if (decode_host.block_table_indptr.size() != decode_entries.size() + 1) {
    throw std::runtime_error("decode block_table_indptr size is inconsistent");
  }
  const std::size_t decode_count = decode_entries.size();
  if (decode_host.query_positions.size() != decode_count ||
      decode_host.kv_seq_lens.size() != decode_count ||
      decode_host.sequence_ids.size() != decode_count ||
      decode_host.request_slots.size() != decode_count) {
    throw std::runtime_error("decode host metadata vectors must have the same size");
  }
  const std::size_t prefill_count = prefill_entries.size();
  if (prefill_host.sequence_ids.size() != prefill_count ||
      prefill_host.chunk_starts.size() != prefill_count ||
      prefill_host.chunk_ends.size() != prefill_count ||
      prefill_host.request_slots.size() != prefill_count) {
    throw std::runtime_error("prefill host metadata vectors must have the same size");
  }
}

std::size_t BatchExecutionContext::SerializedMetadataBytes() const {
  return decode_host.block_tables.size() * sizeof(std::int32_t) +
         decode_host.block_table_indptr.size() * sizeof(std::int32_t) +
         decode_host.query_positions.size() * sizeof(std::int32_t) +
         decode_host.kv_seq_lens.size() * sizeof(std::int32_t) +
         decode_host.sequence_ids.size() * sizeof(std::int32_t) +
         decode_host.request_slots.size() * sizeof(std::int32_t) +
         prefill_host.sequence_ids.size() * sizeof(std::int32_t) +
         prefill_host.chunk_starts.size() * sizeof(std::int32_t) +
         prefill_host.chunk_ends.size() * sizeof(std::int32_t) +
         prefill_host.request_slots.size() * sizeof(std::int32_t);
}

BatchExecutionContext BuildBatchExecutionContext(
    const IterationPlan& plan,
    const std::vector<RequestState*>& request_states,
    const BatchMetadata& batch_metadata,
    const PredictedDecodeBatchMetadata& predicted_metadata) {
  BatchExecutionContext context;
  context.batch_kind = batch_metadata.batch_kind();
  context.total_token_count = plan.total_token_count;
  context.decode_host.block_table_indptr.push_back(0);

  const auto& predicted_entries = predicted_metadata.decode_entries();
  for (std::size_t idx = 0; idx < predicted_entries.size(); ++idx) {
    const auto& entry = predicted_entries[idx];
    const RequestState& request_state = FindRequestState(request_states, entry.request_id);
    DecodeExecutionEntry decode_entry;
    decode_entry.request_id = entry.request_id;
    decode_entry.request_slot = FindRequestSlot(request_states, entry.request_id);
    decode_entry.sequence_id = entry.sequence_id;
    decode_entry.input_token_id = request_state.request.generated_token_ids.back();
    decode_entry.query_position = entry.query_position;
    decode_entry.kv_seq_len = entry.kv_seq_len;
    decode_entry.block_table_begin =
        static_cast<std::int32_t>(context.decode_host.block_tables.size());
    context.decode_host.block_tables.insert(
        context.decode_host.block_tables.end(),
        predicted_metadata.block_tables().begin() + entry.block_table_begin,
        predicted_metadata.block_tables().begin() + entry.block_table_end);
    decode_entry.block_table_end =
        static_cast<std::int32_t>(context.decode_host.block_tables.size());
    decode_entry.reservation_added_block = entry.reservation_added_block;
    context.decode_entries.push_back(decode_entry);
    context.decode_host.block_table_indptr.push_back(decode_entry.block_table_end);
    context.decode_host.query_positions.push_back(decode_entry.query_position);
    context.decode_host.kv_seq_lens.push_back(decode_entry.kv_seq_len);
    context.decode_host.sequence_ids.push_back(decode_entry.sequence_id);
    context.decode_host.request_slots.push_back(decode_entry.request_slot);
  }

  for (const auto& entry : batch_metadata.prefill_entries()) {
    const RequestState& request_state = FindRequestState(request_states, entry.request_id);
    PrefillExecutionEntry prefill_entry;
    prefill_entry.request_id = entry.request_id;
    prefill_entry.request_slot = FindRequestSlot(request_states, entry.request_id);
    prefill_entry.sequence_id = entry.sequence_id;
    prefill_entry.chunk_start = entry.chunk_start;
    prefill_entry.chunk_end = entry.chunk_end;
    prefill_entry.prompt_token_ids = request_state.request.prompt_token_ids;
    context.prefill_entries.push_back(prefill_entry);
    context.prefill_host.sequence_ids.push_back(prefill_entry.sequence_id);
    context.prefill_host.chunk_starts.push_back(prefill_entry.chunk_start);
    context.prefill_host.chunk_ends.push_back(prefill_entry.chunk_end);
    context.prefill_host.request_slots.push_back(prefill_entry.request_slot);
  }

  context.Validate();
  return context;
}

}  // namespace mytrue_vllm
```

`mytrue_vllm/CMakeLists.txt`

```cmake
add_executable(
  test_batch_execution_context
  tests/cpp/test_batch_execution_context.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp)
target_link_libraries(test_batch_execution_context PRIVATE mytrue_vllm_common)
add_test(NAME batch_execution_context COMMAND test_batch_execution_context)
set_tests_properties(batch_execution_context PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 4: 重新构建并确认 `BatchExecutionContext` 测试通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R batch_execution_context -V
```

Expected:

```text
1/1 Test #batch_execution_context ... Passed
```

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/runtime/batch_execution_context.h mytrue_vllm/src/runtime/batch_execution_context.cpp mytrue_vllm/tests/cpp/test_batch_execution_context.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add batch execution context"
```

## Task 2: Add async `ExecutionMetadataArena`

**Files:**
- Modify: `mytrue_vllm/include/runtime/device_buffer.h`
- Modify: `mytrue_vllm/src/runtime/device_buffer.cpp`
- Create: `mytrue_vllm/include/runtime/execution_metadata_arena.h`
- Create: `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- Create: `mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 metadata arena 的失败测试**

```cpp
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/cuda_utils.h"
#include "runtime/batch_execution_context.h"
#include "runtime/execution_metadata_arena.h"

int main() {
  mytrue_vllm::BatchExecutionContext context;
  context.batch_kind = mytrue_vllm::BatchKind::kMixed;
  context.total_token_count = 3;
  context.decode_entries.push_back({"decode", 0, 7, 11, 4, 5, 0, 2, true});
  context.prefill_entries.push_back({"prefill", 1, 8, 1, 3, {4, 5, 6, 7}});
  context.decode_host.block_tables = {3, 9};
  context.decode_host.block_table_indptr = {0, 2};
  context.decode_host.query_positions = {4};
  context.decode_host.kv_seq_lens = {5};
  context.decode_host.sequence_ids = {7};
  context.decode_host.request_slots = {0};
  context.prefill_host.sequence_ids = {8};
  context.prefill_host.chunk_starts = {1};
  context.prefill_host.chunk_ends = {3};
  context.prefill_host.request_slots = {1};
  context.Validate();

  cudaStream_t stream = nullptr;
  MYTRUE_CUDA_CHECK(cudaStreamCreate(&stream));

  mytrue_vllm::ExecutionMetadataArena arena;
  const auto first = arena.Stage(context, stream);
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (first.metadata_bytes != context.SerializedMetadataBytes()) {
    throw std::runtime_error("metadata byte accounting is inconsistent");
  }
  if (first.metadata_copy_count != 10) {
    throw std::runtime_error("mixed batch should stage 10 metadata arrays");
  }
  if (!first.device_buffer_resized) {
    throw std::runtime_error("first stage should resize device buffers");
  }

  std::vector<std::int32_t> roundtrip(2, -1);
  arena.decode_block_tables_buffer().CopyToHost(roundtrip.data(), roundtrip.size() * sizeof(std::int32_t));
  if (roundtrip != std::vector<std::int32_t>{3, 9}) {
    throw std::runtime_error("decode block tables should survive H2D staging");
  }

  const auto second = arena.Stage(context, stream);
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(stream));
  MYTRUE_CUDA_CHECK(cudaStreamDestroy(stream));

  if (second.device_buffer_resized) {
    throw std::runtime_error("second stage should reuse the existing capacity");
  }

  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_execution_metadata_arena
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R execution_metadata_arena -V
```

Expected:

```text
The target "test_execution_metadata_arena" does not exist
```

- [ ] **Step 3: 扩展 `DeviceBuffer` 并实现 `ExecutionMetadataArena`**

`mytrue_vllm/include/runtime/device_buffer.h`

```cpp
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace mytrue_vllm {

class DeviceBuffer {
 public:
  void AllocateBytes(std::size_t bytes);
  void ReserveBytes(std::size_t bytes);
  void CopyFromHost(const void* src, std::size_t bytes);
  void CopyFromHostAsync(const void* src, std::size_t bytes, cudaStream_t stream);
  void CopyToHost(void* dst, std::size_t bytes) const;
  void CopyToHostAsync(void* dst, std::size_t bytes, cudaStream_t stream) const;
  void* data();
  const void* data() const;
  std::size_t size_bytes() const;
};

}  // namespace mytrue_vllm
```

`mytrue_vllm/src/runtime/device_buffer.cpp`

```cpp
void DeviceBuffer::ReserveBytes(std::size_t bytes) {
  if (bytes == 0 || size_bytes_ >= bytes) {
    return;
  }
  void* new_ptr = nullptr;
  MYTRUE_CUDA_CHECK(cudaMalloc(&new_ptr, bytes));
  if (ptr_ != nullptr) {
    cudaFree(ptr_);
  }
  ptr_ = new_ptr;
  size_bytes_ = bytes;
}

void DeviceBuffer::CopyFromHostAsync(
    const void* src,
    std::size_t bytes,
    cudaStream_t stream) {
  MYTRUE_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, bytes, cudaMemcpyHostToDevice, stream));
}

void DeviceBuffer::CopyToHostAsync(
    void* dst,
    std::size_t bytes,
    cudaStream_t stream) const {
  MYTRUE_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
}
```

`mytrue_vllm/include/runtime/execution_metadata_arena.h`

```cpp
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "runtime/batch_execution_context.h"
#include "runtime/device_buffer.h"

namespace mytrue_vllm {

struct MetadataTransferStats {
  std::size_t metadata_bytes = 0;
  std::int32_t metadata_copy_count = 0;
  bool device_buffer_resized = false;
};

struct DecodeDeviceMetadataView {
  const std::int32_t* block_tables = nullptr;
  const std::int32_t* block_table_indptr = nullptr;
  const std::int32_t* query_positions = nullptr;
  const std::int32_t* kv_seq_lens = nullptr;
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* request_slots = nullptr;
};

struct PrefillDeviceMetadataView {
  const std::int32_t* sequence_ids = nullptr;
  const std::int32_t* chunk_starts = nullptr;
  const std::int32_t* chunk_ends = nullptr;
  const std::int32_t* request_slots = nullptr;
};

class ExecutionMetadataArena {
 public:
  const MetadataTransferStats& Stage(
      const BatchExecutionContext& context,
      cudaStream_t stream);

  const DecodeDeviceMetadataView& decode_view() const { return decode_view_; }
  const PrefillDeviceMetadataView& prefill_view() const { return prefill_view_; }
  const MetadataTransferStats& stats() const { return stats_; }
  const DeviceBuffer& decode_block_tables_buffer() const { return d_decode_block_tables_; }

 private:
  template <typename T>
  bool StageVector(
      const std::vector<T>& src,
      DeviceBuffer& dst,
      cudaStream_t stream,
      const T** out_ptr);

  MetadataTransferStats stats_;
  DecodeDeviceMetadataView decode_view_;
  PrefillDeviceMetadataView prefill_view_;

  DeviceBuffer d_decode_block_tables_;
  DeviceBuffer d_decode_block_table_indptr_;
  DeviceBuffer d_decode_query_positions_;
  DeviceBuffer d_decode_kv_seq_lens_;
  DeviceBuffer d_decode_sequence_ids_;
  DeviceBuffer d_decode_request_slots_;
  DeviceBuffer d_prefill_sequence_ids_;
  DeviceBuffer d_prefill_chunk_starts_;
  DeviceBuffer d_prefill_chunk_ends_;
  DeviceBuffer d_prefill_request_slots_;
};

}  // namespace mytrue_vllm
```

`mytrue_vllm/src/runtime/execution_metadata_arena.cpp`

```cpp
#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

template <typename T>
bool ExecutionMetadataArena::StageVector(
    const std::vector<T>& src,
    DeviceBuffer& dst,
    cudaStream_t stream,
    const T** out_ptr) {
  if (src.empty()) {
    *out_ptr = nullptr;
    return false;
  }
  const std::size_t bytes = src.size() * sizeof(T);
  const bool resized = dst.size_bytes() < bytes;
  dst.ReserveBytes(bytes);
  dst.CopyFromHostAsync(src.data(), bytes, stream);
  *out_ptr = static_cast<const T*>(dst.data());
  stats_.metadata_bytes += bytes;
  ++stats_.metadata_copy_count;
  return resized;
}

const MetadataTransferStats& ExecutionMetadataArena::Stage(
    const BatchExecutionContext& context,
    cudaStream_t stream) {
  stats_ = {};
  context.Validate();

  auto accumulate_resize = [&](bool resized) {
    stats_.device_buffer_resized = stats_.device_buffer_resized || resized;
  };

  accumulate_resize(StageVector(
      context.decode_host.block_tables,
      d_decode_block_tables_,
      stream,
      &decode_view_.block_tables));
  accumulate_resize(StageVector(
      context.decode_host.block_table_indptr,
      d_decode_block_table_indptr_,
      stream,
      &decode_view_.block_table_indptr));
  accumulate_resize(StageVector(
      context.decode_host.query_positions,
      d_decode_query_positions_,
      stream,
      &decode_view_.query_positions));
  accumulate_resize(StageVector(
      context.decode_host.kv_seq_lens,
      d_decode_kv_seq_lens_,
      stream,
      &decode_view_.kv_seq_lens));
  accumulate_resize(StageVector(
      context.decode_host.sequence_ids,
      d_decode_sequence_ids_,
      stream,
      &decode_view_.sequence_ids));
  accumulate_resize(StageVector(
      context.decode_host.request_slots,
      d_decode_request_slots_,
      stream,
      &decode_view_.request_slots));
  accumulate_resize(StageVector(
      context.prefill_host.sequence_ids,
      d_prefill_sequence_ids_,
      stream,
      &prefill_view_.sequence_ids));
  accumulate_resize(StageVector(
      context.prefill_host.chunk_starts,
      d_prefill_chunk_starts_,
      stream,
      &prefill_view_.chunk_starts));
  accumulate_resize(StageVector(
      context.prefill_host.chunk_ends,
      d_prefill_chunk_ends_,
      stream,
      &prefill_view_.chunk_ends));
  accumulate_resize(StageVector(
      context.prefill_host.request_slots,
      d_prefill_request_slots_,
      stream,
      &prefill_view_.request_slots));

  return stats_;
}

template bool ExecutionMetadataArena::StageVector<std::int32_t>(
    const std::vector<std::int32_t>&,
    DeviceBuffer&,
    cudaStream_t,
    const std::int32_t**);

}  // namespace mytrue_vllm
```

`mytrue_vllm/CMakeLists.txt`

```cmake
add_executable(
  test_execution_metadata_arena
  tests/cpp/test_execution_metadata_arena.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp)
target_link_libraries(test_execution_metadata_arena PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME execution_metadata_arena COMMAND test_execution_metadata_arena)
set_tests_properties(execution_metadata_arena PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 4: 重新构建并确认 arena 测试通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_execution_metadata_arena
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R execution_metadata_arena -V
```

Expected:

```text
1/1 Test #execution_metadata_arena ... Passed
```

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/runtime/device_buffer.h mytrue_vllm/src/runtime/device_buffer.cpp mytrue_vllm/include/runtime/execution_metadata_arena.h mytrue_vllm/src/runtime/execution_metadata_arena.cpp mytrue_vllm/tests/cpp/test_execution_metadata_arena.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add execution metadata arena"
```

## Task 3: Introduce `GPUWorker`

**Files:**
- Create: `mytrue_vllm/include/runtime/gpu_worker.h`
- Create: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Create: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 `GPUWorker` 的失败测试**

```cpp
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/gpu_worker.h"
#include "runtime/predicted_decode_metadata.h"

namespace {

mytrue_vllm::RequestState MakeRequestState(
    const std::string& request_id,
    const std::vector<std::int32_t>& prompt,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t sequence_id) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids = prompt;
  request.all_token_ids = prompt;
  request.num_prompt_tokens = static_cast<std::int32_t>(prompt.size());
  request.cur_seq_len = request.num_prompt_tokens;
  request.max_new_tokens = max_new_tokens;
  return mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      0,
      sequence_id);
}

}  // namespace

int main() {
  mytrue_vllm::GPUWorker worker;
  worker.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
  worker.Prepare(16, mytrue_vllm::KVCacheBackendType::kPaged);

  const std::int32_t sequence_id = worker.CreateSequence();
  mytrue_vllm::RequestState request_state =
      MakeRequestState("toy", {1, 2, 3}, 2, 0, sequence_id);

  mytrue_vllm::IterationPlan prefill_plan;
  prefill_plan.prefill_chunks.push_back({"toy", sequence_id, 0, 3});
  prefill_plan.total_token_count = 3;

  mytrue_vllm::BatchMetadata prefill_batch_metadata;
  prefill_batch_metadata.Build(prefill_plan, {&request_state}, {});

  const mytrue_vllm::BatchExecutionContext prefill_context =
      mytrue_vllm::BuildBatchExecutionContext(
          prefill_plan,
          {&request_state},
          prefill_batch_metadata,
          mytrue_vllm::PredictedDecodeBatchMetadata{});

  const auto prefill_result = worker.ExecuteIteration(prefill_context);
  if (prefill_result.prefill_results.size() != 1) {
    throw std::runtime_error("prefill iteration should return one result");
  }
  if (prefill_result.metadata_transfer.metadata_copy_count != 4) {
    throw std::runtime_error("prefill-only iteration should stage four arrays");
  }

  request_state.request.AppendGeneratedToken(
      prefill_result.prefill_results[0].model_output.argmax_token_id);
  request_state.scheduler_state = mytrue_vllm::SchedulerState::kReadyDecode;

  mytrue_vllm::IterationPlan decode_plan;
  decode_plan.decode_request_ids = {"toy"};
  decode_plan.total_token_count = 1;

  mytrue_vllm::BatchMetadata decode_batch_metadata;
  decode_batch_metadata.Build(
      decode_plan,
      {&request_state},
      {{sequence_id, worker.SequencePhysicalBlocks(sequence_id)}});

  mytrue_vllm::PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      decode_batch_metadata,
      {{sequence_id, worker.PredictAppendTokenSlot(sequence_id)}});

  const mytrue_vllm::BatchExecutionContext decode_context =
      mytrue_vllm::BuildBatchExecutionContext(
          decode_plan,
          {&request_state},
          decode_batch_metadata,
          predicted_metadata);

  const auto decode_result = worker.ExecuteIteration(decode_context);
  if (decode_result.decode_results.size() != 1) {
    throw std::runtime_error("decode iteration should return one result");
  }
  if (!decode_result.decode_results[0].model_output.has_actual_decode_metadata) {
    throw std::runtime_error("decode result should preserve actual metadata");
  }

  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
The target "test_gpu_worker" does not exist
```

- [ ] **Step 3: 实现 `GPUWorker`，把 `ModelRunner` 收进 worker 边界**

`mytrue_vllm/include/runtime/gpu_worker.h`

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/paged_kv_cache.h"
#include "runtime/batch_execution_context.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/model_runner.h"

namespace mytrue_vllm {

struct DecodeExecutionOutput {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  bool reservation_added_block = false;
  ModelStepOutput model_output;
};

struct PrefillExecutionOutput {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> physical_blocks;
  ModelStepOutput model_output;
};

struct IterationExecutionResult {
  BatchKind batch_kind = BatchKind::kEmpty;
  MetadataTransferStats metadata_transfer;
  std::vector<DecodeExecutionOutput> decode_results;
  std::vector<PrefillExecutionOutput> prefill_results;
};

class GPUWorker {
 public:
  GPUWorker();
  ~GPUWorker();

  void LoadModel(const std::string& model_dir);
  void Prepare(std::int32_t max_seq_len, KVCacheBackendType backend_type);
  std::int32_t CreateSequence();
  void ReleaseSequence(std::int32_t sequence_id);
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id);
  std::vector<std::int32_t> SequencePhysicalBlocks(std::int32_t sequence_id);
  std::vector<std::int32_t> PhysicalBlocksForTokenRange(
      std::int32_t sequence_id,
      std::int32_t start,
      std::int32_t end);
  IterationExecutionResult ExecuteIteration(const BatchExecutionContext& context);
  const ModelConfig& config() const { return model_runner_.config(); }

 private:
  ModelRunner model_runner_;
  ExecutionMetadataArena metadata_arena_;
  cudaStream_t metadata_stream_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  cudaEvent_t metadata_ready_event_ = nullptr;
};

}  // namespace mytrue_vllm
```

`mytrue_vllm/src/runtime/gpu_worker.cpp`

```cpp
#include "runtime/gpu_worker.h"

#include "common/cuda_utils.h"
#include "runtime/attention_metadata.h"

namespace mytrue_vllm {

namespace {

DecodeAttentionMetadata MakeDecodeAttentionView(
    const BatchExecutionContext& context,
    const DecodeExecutionEntry& entry) {
  DecodeAttentionMetadata metadata;
  metadata.block_table =
      context.decode_host.block_tables.data() + entry.block_table_begin;
  metadata.num_blocks = entry.block_table_end - entry.block_table_begin;
  metadata.query_position = entry.query_position;
  metadata.kv_seq_len = entry.kv_seq_len;
  return metadata;
}

}  // namespace

GPUWorker::GPUWorker() {
  MYTRUE_CUDA_CHECK(cudaStreamCreate(&metadata_stream_));
  MYTRUE_CUDA_CHECK(cudaStreamCreate(&compute_stream_));
  MYTRUE_CUDA_CHECK(cudaEventCreate(&metadata_ready_event_));
}

GPUWorker::~GPUWorker() {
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

void GPUWorker::LoadModel(const std::string& model_dir) {
  model_runner_.Load(model_dir);
}

void GPUWorker::Prepare(std::int32_t max_seq_len, KVCacheBackendType backend_type) {
  model_runner_.Prepare(max_seq_len, backend_type);
}

std::int32_t GPUWorker::CreateSequence() {
  return model_runner_.CreateSequence();
}

void GPUWorker::ReleaseSequence(std::int32_t sequence_id) {
  model_runner_.ReleaseSequence(sequence_id);
}

PredictedAppendResult GPUWorker::PredictAppendTokenSlot(std::int32_t sequence_id) {
  return model_runner_.PredictAppendTokenSlot(sequence_id);
}

std::vector<std::int32_t> GPUWorker::SequencePhysicalBlocks(std::int32_t sequence_id) {
  return model_runner_.SequencePhysicalBlocks(sequence_id);
}

std::vector<std::int32_t> GPUWorker::PhysicalBlocksForTokenRange(
    std::int32_t sequence_id,
    std::int32_t start,
    std::int32_t end) {
  return model_runner_.PhysicalBlocksForTokenRange(sequence_id, start, end);
}

IterationExecutionResult GPUWorker::ExecuteIteration(const BatchExecutionContext& context) {
  context.Validate();

  IterationExecutionResult result;
  result.batch_kind = context.batch_kind;
  result.metadata_transfer = metadata_arena_.Stage(context, metadata_stream_);
  MYTRUE_CUDA_CHECK(cudaEventRecord(metadata_ready_event_, metadata_stream_));
  MYTRUE_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, metadata_ready_event_, 0));
  MYTRUE_CUDA_CHECK(cudaStreamSynchronize(metadata_stream_));

  for (const auto& decode_entry : context.decode_entries) {
    DecodeExecutionOutput out;
    out.request_id = decode_entry.request_id;
    out.request_slot = decode_entry.request_slot;
    out.sequence_id = decode_entry.sequence_id;
    out.reservation_added_block = decode_entry.reservation_added_block;
    out.model_output = model_runner_.RunDecodeStep(
        decode_entry.input_token_id,
        decode_entry.query_position,
        MakeDecodeAttentionView(context, decode_entry),
        decode_entry.sequence_id);
    result.decode_results.push_back(std::move(out));
  }

  for (const auto& prefill_entry : context.prefill_entries) {
    PrefillExecutionOutput out;
    out.request_id = prefill_entry.request_id;
    out.request_slot = prefill_entry.request_slot;
    out.sequence_id = prefill_entry.sequence_id;
    out.chunk_start = prefill_entry.chunk_start;
    out.chunk_end = prefill_entry.chunk_end;
    out.model_output = model_runner_.RunPrefillChunk(
        prefill_entry.prompt_token_ids,
        prefill_entry.chunk_start,
        prefill_entry.chunk_end,
        prefill_entry.sequence_id);
    out.physical_blocks = model_runner_.PhysicalBlocksForTokenRange(
        prefill_entry.sequence_id,
        prefill_entry.chunk_start,
        prefill_entry.chunk_end);
    result.prefill_results.push_back(std::move(out));
  }

  return result;
}

}  // namespace mytrue_vllm
```

上面的 `GPUWorker` 代码块已经按最终形态展开：decode 直接消费 `input_token_id`，prefill 直接消费 `prompt_token_ids + chunk_start/chunk_end`，实现时不要再回退到依赖 `RequestState` 的隐式取数路径。

```cpp
// DecodeExecutionEntry 新增
std::int32_t input_token_id = -1;

// PrefillExecutionEntry 新增
std::vector<std::int32_t> prompt_token_ids;
```

`mytrue_vllm/CMakeLists.txt`

```cmake
add_executable(
  test_gpu_worker
  tests/cpp/test_gpu_worker.cpp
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
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/model_runner.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/gpu_worker.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(test_gpu_worker PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME gpu_worker COMMAND test_gpu_worker)
set_tests_properties(gpu_worker PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 4: 重新构建并确认 `GPUWorker` 测试通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
1/1 Test #gpu_worker ... Passed
```

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/runtime/gpu_worker.h mytrue_vllm/src/runtime/gpu_worker.cpp mytrue_vllm/tests/cpp/test_gpu_worker.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add gpu worker boundary"
```

## Task 4: Rewire `LLMEngine` and expose Phase 5A trace fields

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`
- Create: `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 先写 Phase 5A integration test**

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
REQUEST_FIXTURE = Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json")


@pytest.mark.integration
def test_gpuworker_metadata_trace_exposes_transfer_stats(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests = json.loads(REQUEST_FIXTURE.read_text(encoding="utf-8"))
    payload = {"requests": []}
    for item in requests["requests"]:
        payload["requests"].append(
            {
                "request_id": item["request_id"],
                "token_ids": [1, 2, 3, 4] if item["request_id"] == "short" else [1] * 12,
                "max_new_tokens": item["max_new_tokens"],
                "arrival_iteration": item.get("arrival_iteration", 0),
            }
        )

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "2",
            "--max-batch-tokens",
            "16",
            "--prefill-chunk-tokens",
            "8",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    iterations = actual["iterations"]
    assert iterations
    assert all("metadata_bytes" in item for item in iterations)
    assert all("metadata_copy_count" in item for item in iterations)
    assert all("decode_request_count" in item for item in iterations)
    assert all("prefill_chunk_count" in item for item in iterations)
    assert any(item["metadata_bytes"] > 0 for item in iterations)
    assert any(item["metadata_copy_count"] >= 4 for item in iterations)
    assert any(item["device_buffer_resized"] for item in iterations)
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
```

Expected:

```text
E   KeyError: 'metadata_bytes'
```

- [ ] **Step 3: 改造 `LLMEngine` 主链路，并把 transfer trace 写进输出**

`mytrue_vllm/include/engine/llm_engine.h`

```cpp
#include "runtime/gpu_worker.h"

struct BatchIterationTrace {
  std::int32_t iteration = 0;
  std::string batch_kind;
  std::vector<std::string> decode_request_ids;
  std::vector<DecodeMetadataTrace> decode_metadata_traces;
  std::vector<PrefillChunkTrace> prefill_chunks;
  std::vector<ReleasedBlocksTrace> released_blocks;
  std::size_t metadata_bytes = 0;
  std::int32_t metadata_copy_count = 0;
  bool device_buffer_resized = false;
  std::int32_t decode_request_count = 0;
  std::int32_t prefill_chunk_count = 0;
  std::int32_t total_token_count = 0;
};

class LLMEngine {
 private:
  std::string model_dir_;
  ModelConfig model_config_;
  std::unique_ptr<GPUWorker> gpu_worker_;
};
```

`mytrue_vllm/src/engine/llm_engine.cpp`

```cpp
void LLMEngine::LoadModel(const std::string& model_dir) {
  model_dir_ = model_dir;
  gpu_worker_ = std::make_unique<GPUWorker>();
  gpu_worker_->LoadModel(model_dir);
  model_config_ = gpu_worker_->config();
}

gpu_worker_->Prepare(TotalReservedTokens(requests), cfg.kv_cache_backend_type);

const std::int32_t sequence_id = gpu_worker_->CreateSequence();

sequence_block_tables.emplace(
    request_state->sequence_id,
    gpu_worker_->SequencePhysicalBlocks(request_state->sequence_id));

decode_predictions.emplace(
    entry.sequence_id,
    gpu_worker_->PredictAppendTokenSlot(entry.sequence_id));

const BatchExecutionContext execution_context =
    BuildBatchExecutionContext(plan, active_requests, batch_metadata, predicted_metadata);
const IterationExecutionResult execution_result =
    gpu_worker_->ExecuteIteration(execution_context);

batch_result.iterations.back().metadata_bytes =
    execution_result.metadata_transfer.metadata_bytes;
batch_result.iterations.back().metadata_copy_count =
    execution_result.metadata_transfer.metadata_copy_count;
batch_result.iterations.back().device_buffer_resized =
    execution_result.metadata_transfer.device_buffer_resized;
batch_result.iterations.back().decode_request_count =
    static_cast<std::int32_t>(execution_result.decode_results.size());
batch_result.iterations.back().prefill_chunk_count =
    static_cast<std::int32_t>(execution_result.prefill_results.size());

for (std::size_t decode_idx = 0; decode_idx < execution_result.decode_results.size(); ++decode_idx) {
  const auto& decode_output = execution_result.decode_results[decode_idx];
  const auto& decode_entry = execution_context.decode_entries[decode_idx];
  RequestState& request_state = request_states.at(static_cast<std::size_t>(decode_output.request_slot));
  RequestGenerationResult& request_result =
      batch_result.requests.at(static_cast<std::size_t>(decode_output.request_slot));

  BatchIterationTrace::DecodeMetadataTrace trace;
  trace.request_id = decode_output.request_id;
  trace.predicted_query_position = decode_entry.query_position;
  trace.predicted_kv_seq_len = decode_entry.kv_seq_len;
  trace.predicted_block_table.assign(
      execution_context.decode_host.block_tables.begin() + decode_entry.block_table_begin,
      execution_context.decode_host.block_tables.begin() + decode_entry.block_table_end);
  trace.actual_query_position = decode_output.model_output.actual_decode_query_position;
  trace.actual_kv_seq_len = decode_output.model_output.actual_decode_kv_seq_len;
  trace.actual_block_table = decode_output.model_output.actual_decode_block_table;
  trace.reservation_added_block = decode_output.reservation_added_block;
  trace.prediction_matches_actual =
      trace.predicted_query_position == trace.actual_query_position &&
      trace.predicted_kv_seq_len == trace.actual_kv_seq_len &&
      trace.predicted_block_table == trace.actual_block_table;
  if (!trace.prediction_matches_actual) {
    throw std::runtime_error("predicted decode metadata does not match actual execution");
  }
  batch_result.iterations.back().decode_metadata_traces.push_back(std::move(trace));

  request_state.request.AppendGeneratedToken(decode_output.model_output.argmax_token_id);
  request_result.generated_token_ids.push_back(decode_output.model_output.argmax_token_id);
  AppendGenerationStep(request_result.steps, "decode", decode_output.model_output);

  if ((cfg.eos_token_id >= 0 &&
       decode_output.model_output.argmax_token_id == cfg.eos_token_id) ||
      request_state.request.num_generated_tokens >= request_state.request.max_new_tokens) {
    finish_request(request_state, batch_result.iterations.back(), sequences_to_release);
  } else {
    request_state.scheduler_state = SchedulerState::kReadyDecode;
  }
}

for (std::size_t prefill_idx = 0; prefill_idx < execution_result.prefill_results.size(); ++prefill_idx) {
  const auto& prefill_output = execution_result.prefill_results[prefill_idx];
  RequestState& request_state =
      request_states.at(static_cast<std::size_t>(prefill_output.request_slot));
  RequestGenerationResult& request_result =
      batch_result.requests.at(static_cast<std::size_t>(prefill_output.request_slot));

  batch_result.iterations.back().prefill_chunks[prefill_idx].physical_blocks =
      prefill_output.physical_blocks;
  request_state.num_prompt_tokens_consumed = prefill_output.chunk_end;
  AppendGenerationStep(request_result.steps, "prefill", prefill_output.model_output);

  if (prefill_output.chunk_end < request_state.request.num_prompt_tokens) {
    request_state.scheduler_state = SchedulerState::kRunningPrefill;
    request_result.steps.back().argmax_token_id = -1;
    continue;
  }

  request_state.request.AppendGeneratedToken(prefill_output.model_output.argmax_token_id);
  request_result.generated_token_ids.push_back(prefill_output.model_output.argmax_token_id);

  if ((cfg.eos_token_id >= 0 &&
       prefill_output.model_output.argmax_token_id == cfg.eos_token_id) ||
      request_state.request.num_generated_tokens >= request_state.request.max_new_tokens) {
    finish_request(request_state, batch_result.iterations.back(), sequences_to_release);
  } else {
    request_state.scheduler_state = SchedulerState::kReadyDecode;
  }
}

for (const std::int32_t sequence_id : sequences_to_release) {
  gpu_worker_->ReleaseSequence(sequence_id);
}
```

`mytrue_vllm/src/main.cpp`

```cpp
ofs << "      \"metadata_bytes\": " << iteration.metadata_bytes << ",\n";
ofs << "      \"metadata_copy_count\": " << iteration.metadata_copy_count << ",\n";
ofs << "      \"device_buffer_resized\": "
    << (iteration.device_buffer_resized ? "true" : "false") << ",\n";
ofs << "      \"decode_request_count\": " << iteration.decode_request_count << ",\n";
ofs << "      \"prefill_chunk_count\": " << iteration.prefill_chunk_count << ",\n";
ofs << "      \"total_token_count\": " << iteration.total_token_count << "\n";
```

`mytrue_vllm/CMakeLists.txt`

```cmake
add_executable(
  qwen_infer
  src/main.cpp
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
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/model_runner.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/gpu_worker.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/engine/llm_engine.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
```

`mytrue_vllm/README.md`

```md
Batch output now includes:

- iteration-level `decode_metadata_traces`
- iteration-level `prefill_chunks`
- iteration-level `released_blocks`
- iteration-level `metadata_bytes`
- iteration-level `metadata_copy_count`
- iteration-level `device_buffer_resized`
- iteration-level `decode_request_count`
- iteration-level `prefill_chunk_count`
```

- [ ] **Step 4: 跑新集成测试 + 关键回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target qwen_infer
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

Expected:

```text
test_gpuworker_metadata_trace_integration.py::test_gpuworker_metadata_trace_exposes_transfer_stats PASSED
test_predicted_decode_trace_integration.py::test_predicted_decode_trace_matches_actual PASSED
test_continuous_batching_mixed_requests.py::test_continuous_batching_mixed_requests_match_independent_reference PASSED
test_request_block_reuse_integration.py::test_finished_request_releases_blocks_for_late_request_reuse PASSED
```

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/engine/llm_engine.h mytrue_vllm/src/engine/llm_engine.cpp mytrue_vllm/src/main.cpp mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py mytrue_vllm/README.md mytrue_vllm/CMakeLists.txt
git commit -m "feat: route batch execution through gpu worker"
```

## Verification Matrix

按以下顺序跑完整验证：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

最终验收标准：

- `LLMEngine` 的 batch 主链路已经从“直接调 `ModelRunner`”迁移到 “build context -> `GPUWorker` execute”。
- decode/prefill 必需 metadata 已经从逻辑对象变成稳定的 SoA host buffer。
- `GPUWorker` 已经拥有长期复用的 device metadata arena、`metadata_stream`、`compute_stream`、`metadata_ready_event`。
- iteration trace 已经暴露 `metadata_bytes / metadata_copy_count / device_buffer_resized / decode_request_count / prefill_chunk_count`。
- Phase 4B 的 predicted-vs-actual 校验仍然成立。

## Self-Review

**1. Spec coverage**

- `GPUWorker` 执行边界：Task 3
- `BatchExecutionContext`：Task 1
- metadata host/device batching：Task 2
- `cudaMemcpyAsync` + trace/metric：Task 2、Task 4
- Phase 4B 回归不退化：Task 4、Verification Matrix

**2. Placeholder scan**

- 本计划不包含 `TODO`、`TBD`、`implement later`
- 每个 Task 都给出准确文件路径、测试命令和目标代码骨架

**3. Type consistency**

- host 执行快照统一用 `BatchExecutionContext`
- device 传输统计统一用 `MetadataTransferStats`
- worker 返回统一用 `IterationExecutionResult`
- engine trace 使用同名字段 `metadata_bytes / metadata_copy_count / device_buffer_resized`

**Residual note**

- 由于当前 [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu) 仍是 CPU-only，本计划把“device metadata 被 kernel 直接消费”明确留到后续阶段；这不是 Phase 5A 的失败，而是当前代码现实约束下的刻意切边。
