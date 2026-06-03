# Phase 5B Device-Backed Decode Metadata Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不重写 `paged_attention.cu` 和不把 `ModelRunner` 全面改成 stream-aware 的前提下，让 decode 执行路径真正依赖已下发的 device metadata，而不再直接读取 `BatchExecutionContext` 的 host-side decode buffer。

**Architecture:** 新增一个很窄的 `staged_decode_metadata` helper，专门把 `ExecutionMetadataArena` 已发布的 `DecodeDeviceMetadataView` 恢复成 host-owned decode metadata。`GPUWorker` 继续负责 metadata staging 与 worker 边界，但 decode 执行时改为先 materialize staged metadata，再调用现有 `ModelRunner::RunDecodeStep(...)`。`LLMEngine`、`QwenModel`、`DecoderLayer` 和 `paged_attention.cu` 只保持现有稳定语义，不在本阶段承担大规模重构。

**Tech Stack:** `C++17`, `CUDA Runtime`, `CMake`, 现有 `ExecutionMetadataArena/GPUWorker/ModelRunner/QwenModel/PagedKVCache`, `ctest`

---

> 约束说明 1：当前 [paged_attention.cu](E:/VLLM_program/vllm/vllm-main/mytrue_vllm/src/kernels/paged_attention.cu) 仍然是 CPU-only，`DecodeAttentionMetadata::block_table` 仍然要求 host pointer。因此 Phase 5B 的完成标准是“device metadata 成为 decode 执行期 source of truth”，不是“kernel 已直接消费 device metadata pointer”。
>
> 约束说明 2：当前目录不是 git 仓库。如果实现时仍然没有 `.git/`，则跳过每个 Task 里的 Commit 步骤，直接进入下一项。
>
> 约束说明 3：单请求 `LLMEngine::Generate()` 路径不在本阶段主改造范围内，任何改动都必须保持其现有行为不退化。

## File Map

### Create

- `mytrue_vllm/include/runtime/staged_decode_metadata.h`
  - 定义从 `DecodeDeviceMetadataView` 恢复 host-owned decode metadata 的数据结构和接口。
- `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
  - 实现 device-to-host materialization、indptr 校验和每个 decode entry 的 block-table 切片恢复。
- `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`
  - 验证 materializer 的正确性、source-of-truth 切换和错误处理。

### Modify

- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 仅做最小必要的 helper 集成声明，不扩张公共 API。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - decode 执行改为消费 materialized staged metadata，不再直接读取 `context.decode_host.*`。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 补强 decode/mixed worker 回归，确保改线后行为不变。
- `mytrue_vllm/CMakeLists.txt`
  - 注册 `staged_decode_metadata` 源文件与新测试 target。
- `mytrue_vllm/README.md`
  - 更新 Phase 5B 边界说明和新增测试命令。

## Task 1: Build `staged_decode_metadata` Materializer

**Files:**
- Create: `mytrue_vllm/include/runtime/staged_decode_metadata.h`
- Create: `mytrue_vllm/src/runtime/staged_decode_metadata.cpp`
- Create: `mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 `staged_decode_metadata` 的失败测试**

`mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp`

```cpp
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/batch_execution_context.h"
#include "runtime/batch_metadata.h"
#include "runtime/execution_metadata_arena.h"
#include "runtime/predicted_decode_metadata.h"
#include "runtime/staged_decode_metadata.h"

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

mytrue_vllm::RequestState MakeDecodeState(
    const std::string& request_id,
    std::int32_t prompt_tokens,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t sequence_id,
    std::int32_t last_generated_token) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids.assign(static_cast<std::size_t>(prompt_tokens), 1);
  request.all_token_ids = request.prompt_token_ids;
  request.num_prompt_tokens = prompt_tokens;
  request.cur_seq_len = prompt_tokens + 1;
  request.max_new_tokens = max_new_tokens;

  mytrue_vllm::RequestState state = mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      0,
      sequence_id);
  state.request.generated_token_ids.push_back(last_generated_token);
  state.scheduler_state = mytrue_vllm::SchedulerState::kReadyDecode;
  return state;
}

mytrue_vllm::BatchExecutionContext MakeDecodeOnlyContext() {
  mytrue_vllm::PagedKVCache cache;
  cache.Allocate(MakeModelConfig(), 64, 4);

  const std::int32_t seq_a = cache.CreateSequence();
  const std::int32_t seq_b = cache.CreateSequence();
  for (std::int32_t i = 0; i < 5; ++i) {
    cache.AppendTokenSlot(seq_a);
  }
  for (std::int32_t i = 0; i < 9; ++i) {
    cache.AppendTokenSlot(seq_b);
  }

  mytrue_vllm::RequestState state_a =
      MakeDecodeState("decode-a", 4, 2, 0, seq_a, 77);
  mytrue_vllm::RequestState state_b =
      MakeDecodeState("decode-b", 8, 2, 1, seq_b, 88);

  mytrue_vllm::IterationPlan plan;
  plan.decode_request_ids = {"decode-a", "decode-b"};
  plan.total_token_count = 2;

  mytrue_vllm::BatchMetadata batch_metadata;
  batch_metadata.Build(
      plan,
      {&state_a, &state_b},
      {
          {seq_a, cache.SequencePhysicalBlocks(seq_a)},
          {seq_b, cache.SequencePhysicalBlocks(seq_b)},
      });

  mytrue_vllm::PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      batch_metadata,
      {
          {seq_a, cache.PredictAppendTokenSlot(seq_a)},
          {seq_b, cache.PredictAppendTokenSlot(seq_b)},
      });

  return mytrue_vllm::BuildBatchExecutionContext(
      plan,
      {&state_a, &state_b},
      batch_metadata,
      predicted_metadata);
}

}  // namespace

int main() {
  try {
    mytrue_vllm::BatchExecutionContext context = MakeDecodeOnlyContext();
    mytrue_vllm::ExecutionMetadataArena arena;
    arena.Stage(context, nullptr);
    cudaStreamSynchronize(nullptr);

    const auto materialized =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()));

    if (materialized.entries.size() != context.decode_entries.size()) {
      throw std::runtime_error("materialized decode entry count mismatch");
    }

    for (std::size_t idx = 0; idx < materialized.entries.size(); ++idx) {
      const auto& staged = materialized.entries[idx];
      const auto& entry = context.decode_entries[idx];
      const std::vector<std::int32_t> expected_block_table(
          context.decode_host.block_tables.begin() + entry.block_table_begin,
          context.decode_host.block_tables.begin() + entry.block_table_end);
      if (staged.block_table != expected_block_table) {
        throw std::runtime_error("materialized block table mismatch");
      }
      if (staged.query_position != entry.query_position ||
          staged.kv_seq_len != entry.kv_seq_len ||
          staged.sequence_id != entry.sequence_id ||
          staged.request_slot != entry.request_slot) {
        throw std::runtime_error("materialized scalar metadata mismatch");
      }
    }

    const std::vector<std::vector<std::int32_t>> expected_after_stage = {
        materialized.entries[0].block_table,
        materialized.entries[1].block_table,
    };
    std::fill(
        context.decode_host.block_tables.begin(),
        context.decode_host.block_tables.end(),
        -1);
    std::fill(
        context.decode_host.query_positions.begin(),
        context.decode_host.query_positions.end(),
        -1);

    const auto second_pass =
        mytrue_vllm::MaterializeStagedDecodeMetadata(
            arena.decode_view(),
            static_cast<std::int32_t>(context.decode_entries.size()));
    if (second_pass.entries[0].block_table != expected_after_stage[0] ||
        second_pass.entries[1].block_table != expected_after_stage[1]) {
      throw std::runtime_error("materialized metadata should come from staged device buffers");
    }

    bool threw = false;
    try {
      mytrue_vllm::MaterializeStagedDecodeMetadata(arena.decode_view(), -1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("negative decode entry count must be rejected");
    }

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_decode_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R staged_decode_metadata -V
```

Expected:

```text
The target "test_staged_decode_metadata" does not exist
```

- [ ] **Step 3: 定义 `staged_decode_metadata` 接口**

`mytrue_vllm/include/runtime/staged_decode_metadata.h`

```cpp
#pragma once

#include <cstdint>
#include <vector>

#include "runtime/execution_metadata_arena.h"

namespace mytrue_vllm {

struct StagedDecodeExecutionMetadataEntry {
  std::vector<std::int32_t> block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t sequence_id = -1;
  std::int32_t request_slot = -1;
};

struct StagedDecodeExecutionMetadataBatch {
  std::vector<StagedDecodeExecutionMetadataEntry> entries;
};

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count);

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 实现 device-backed decode metadata materializer**

`mytrue_vllm/src/runtime/staged_decode_metadata.cpp`

```cpp
#include "runtime/staged_decode_metadata.h"

#include <stdexcept>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

namespace {

template <typename T>
std::vector<T> CopyDeviceArrayToHost(const T* ptr, std::size_t count) {
  if (count == 0) {
    return {};
  }
  if (ptr == nullptr) {
    throw std::runtime_error("staged decode metadata pointer is null");
  }

  std::vector<T> out(count);
  MYTRUE_CUDA_CHECK(
      cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

void ValidateBlockTableIndptr(
    const std::vector<std::int32_t>& indptr,
    std::int32_t decode_entry_count) {
  if (indptr.size() != static_cast<std::size_t>(decode_entry_count + 1)) {
    throw std::runtime_error("decode block_table_indptr size mismatch");
  }
  if (indptr.front() != 0) {
    throw std::runtime_error("decode block_table_indptr must start at 0");
  }
  for (std::size_t idx = 1; idx < indptr.size(); ++idx) {
    if (indptr[idx] < indptr[idx - 1]) {
      throw std::runtime_error("decode block_table_indptr must be non-decreasing");
    }
  }
}

}  // namespace

StagedDecodeExecutionMetadataBatch MaterializeStagedDecodeMetadata(
    const DecodeDeviceMetadataView& decode_view,
    std::int32_t decode_entry_count) {
  if (decode_entry_count < 0) {
    throw std::runtime_error("decode entry count must be non-negative");
  }

  StagedDecodeExecutionMetadataBatch batch;
  batch.entries.resize(static_cast<std::size_t>(decode_entry_count));
  if (decode_entry_count == 0) {
    return batch;
  }

  const std::vector<std::int32_t> indptr = CopyDeviceArrayToHost(
      decode_view.block_table_indptr,
      static_cast<std::size_t>(decode_entry_count + 1));
  ValidateBlockTableIndptr(indptr, decode_entry_count);

  const std::size_t total_block_table_values =
      static_cast<std::size_t>(indptr.back());
  const std::vector<std::int32_t> block_tables = CopyDeviceArrayToHost(
      decode_view.block_tables,
      total_block_table_values);
  const std::vector<std::int32_t> query_positions = CopyDeviceArrayToHost(
      decode_view.query_positions,
      static_cast<std::size_t>(decode_entry_count));
  const std::vector<std::int32_t> kv_seq_lens = CopyDeviceArrayToHost(
      decode_view.kv_seq_lens,
      static_cast<std::size_t>(decode_entry_count));
  const std::vector<std::int32_t> sequence_ids = CopyDeviceArrayToHost(
      decode_view.sequence_ids,
      static_cast<std::size_t>(decode_entry_count));
  const std::vector<std::int32_t> request_slots = CopyDeviceArrayToHost(
      decode_view.request_slots,
      static_cast<std::size_t>(decode_entry_count));

  for (std::int32_t idx = 0; idx < decode_entry_count; ++idx) {
    const std::int32_t begin = indptr[static_cast<std::size_t>(idx)];
    const std::int32_t end = indptr[static_cast<std::size_t>(idx + 1)];
    if (begin < 0 || end < begin ||
        static_cast<std::size_t>(end) > block_tables.size()) {
      throw std::runtime_error("decode block table span is out of range");
    }
    if (kv_seq_lens[static_cast<std::size_t>(idx)] <= 0) {
      throw std::runtime_error("decode kv seq len must be positive");
    }

    StagedDecodeExecutionMetadataEntry& entry =
        batch.entries[static_cast<std::size_t>(idx)];
    entry.block_table.assign(
        block_tables.begin() + begin,
        block_tables.begin() + end);
    entry.query_position = query_positions[static_cast<std::size_t>(idx)];
    entry.kv_seq_len = kv_seq_lens[static_cast<std::size_t>(idx)];
    entry.sequence_id = sequence_ids[static_cast<std::size_t>(idx)];
    entry.request_slot = request_slots[static_cast<std::size_t>(idx)];
  }

  return batch;
}

}  // namespace mytrue_vllm
```

- [ ] **Step 5: 注册新测试 target**

`mytrue_vllm/CMakeLists.txt`

```cmake
add_executable(
  test_staged_decode_metadata
  tests/cpp/test_staged_decode_metadata.cpp
  src/model/model_config.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp)
target_link_libraries(
  test_staged_decode_metadata
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME staged_decode_metadata COMMAND test_staged_decode_metadata)
set_tests_properties(
  staged_decode_metadata
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

- [ ] **Step 6: 重新构建并确认测试通过**

Run:

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_staged_decode_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R staged_decode_metadata -V
```

Expected:

```text
1/1 Test #staged_decode_metadata ... Passed
```

- [ ] **Step 7: Commit**

```powershell
git add mytrue_vllm/include/runtime/staged_decode_metadata.h mytrue_vllm/src/runtime/staged_decode_metadata.cpp mytrue_vllm/tests/cpp/test_staged_decode_metadata.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add staged decode metadata materializer"
```

## Task 2: Rewire `GPUWorker` Decode Execution to Staged Metadata

**Files:**
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先补强 `GPUWorker` 回归测试**

`mytrue_vllm/tests/cpp/test_gpu_worker.cpp`

在现有 prefill-only / decode-only / mixed 测试基础上，补上更强的 decode identity 断言：

```cpp
    if (decode_result.decode_results[0].request_slot != 0) {
      throw std::runtime_error("decode result should preserve the staged request slot");
    }
    if (decode_result.decode_results[0].sequence_id != sequence_id) {
      throw std::runtime_error("decode result should preserve the staged sequence id");
    }

    if (mixed_result.decode_results[0].request_slot != 0 ||
        mixed_result.prefill_results[0].request_slot != 1) {
      throw std::runtime_error("mixed iteration should preserve staged request-slot mapping");
    }
    if (mixed_result.decode_results[0].sequence_id != sequence_id ||
        mixed_result.prefill_results[0].sequence_id != mixed_prefill_sequence_id) {
      throw std::runtime_error("mixed iteration should preserve staged sequence ids");
    }
```

这样即使 `GPUWorker` 从 staged metadata 恢复 `request_slot / sequence_id`，worker 输出契约也必须保持稳定。

- [ ] **Step 2: 运行测试基线**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
```

Expected:

```text
1/1 Test #gpu_worker ... Passed
```

- [ ] **Step 3: 在 `GPUWorker` 中切换 decode metadata source of truth**

`mytrue_vllm/src/runtime/gpu_worker.cpp`

```cpp
#include "runtime/staged_decode_metadata.h"
```

在 `ExecuteIteration(...)` 中，把 decode 路径改成：

```cpp
  const StagedDecodeExecutionMetadataBatch staged_decode_batch =
      MaterializeStagedDecodeMetadata(
          metadata_arena_.decode_view(),
          static_cast<std::int32_t>(context.decode_entries.size()));
  if (staged_decode_batch.entries.size() != context.decode_entries.size()) {
    throw std::runtime_error("staged decode metadata count does not match execution context");
  }

  result.decode_results.reserve(context.decode_entries.size());
  for (std::size_t decode_idx = 0; decode_idx < context.decode_entries.size(); ++decode_idx) {
    const DecodeExecutionEntry& entry = context.decode_entries[decode_idx];
    const StagedDecodeExecutionMetadataEntry& staged =
        staged_decode_batch.entries[decode_idx];

    if (staged.request_slot != entry.request_slot ||
        staged.sequence_id != entry.sequence_id) {
      throw std::runtime_error("staged decode metadata does not match execution entry identity");
    }

    DecodeAttentionMetadata attention_metadata;
    attention_metadata.block_table = staged.block_table.data();
    attention_metadata.num_blocks = static_cast<std::int32_t>(staged.block_table.size());
    attention_metadata.query_position = staged.query_position;
    attention_metadata.kv_seq_len = staged.kv_seq_len;

    DecodeExecutionOutput decode_output;
    decode_output.request_id = entry.request_id;
    decode_output.request_slot = staged.request_slot;
    decode_output.sequence_id = staged.sequence_id;
    decode_output.reservation_added_block = entry.reservation_added_block;
    decode_output.model_output = model_runner_.RunDecodeStep(
        entry.input_token_id,
        staged.query_position,
        attention_metadata,
        staged.sequence_id);
    result.decode_results.push_back(std::move(decode_output));
  }
```

关键要求：

- 不能再从 `context.decode_host.block_tables` 构造 `DecodeAttentionMetadata`
- 允许继续从 `context.decode_entries[decode_idx]` 读取 `request_id / input_token_id / reservation_added_block`
- `request_slot / sequence_id / query_position / kv_seq_len / block_table` 的执行期真值来自 staged metadata

- [ ] **Step 4: 如需最小声明补充，更新头文件**

如果 `gpu_worker.h` 需要额外 include 或私有 helper 声明，仅加入最小必要改动，例如：

```cpp
#include "runtime/staged_decode_metadata.h"
```

如果实现不需要头文件变更，则保持 `gpu_worker.h` 不动，不要为了形式添加无用成员。

- [ ] **Step 5: 重建并确认 worker 回归通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R gpu_worker -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_execution_metadata_arena
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R execution_metadata_arena -V
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -R batch_execution_context -V
```

Expected:

```text
gpu_worker ... Passed
execution_metadata_arena ... Passed
batch_execution_context ... Passed
```

- [ ] **Step 6: Commit**

```powershell
git add mytrue_vllm/include/runtime/gpu_worker.h mytrue_vllm/src/runtime/gpu_worker.cpp mytrue_vllm/tests/cpp/test_gpu_worker.cpp
git commit -m "feat: make gpu worker consume staged decode metadata"
```

## Task 3: Document Phase 5B Boundary and Run the Full Verification Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/CMakeLists.txt` (only if Task 1 wiring still needs cleanup)

- [ ] **Step 1: 更新 README 的 Phase 5B 边界说明**

`mytrue_vllm/README.md`

在 batch output 说明下方加入：

```md
Current Phase 5B note:

- decode execution no longer reads `BatchExecutionContext.decode_host` directly for runtime metadata
- `GPUWorker` first materializes decode metadata from staged device buffers before invoking the current model path
- `metadata_bytes`, `metadata_copy_count`, and `device_buffer_resized` still describe staging work; they do not yet mean that `paged_attention.cu` directly consumes device metadata pointers
```

并在 “Key paged integration tests” 一节继续保留：

```md
- `test_gpuworker_metadata_trace_integration.py`
- `test_predicted_decode_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
- `test_request_block_reuse_integration.py`
- `test_paged_block_boundary_integration.py`
```

- [ ] **Step 2: 重新配置并跑完整 C++ 验证**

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

- [ ] **Step 3: 跑 Phase 5B 关键 Python integration 回归**

Run:

```powershell
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

Expected:

```text
test_gpuworker_metadata_trace_integration.py::test_gpuworker_metadata_trace_exposes_transfer_stats PASSED
test_predicted_decode_trace_integration.py::test_predicted_decode_trace_matches_actual PASSED
test_continuous_batching_mixed_requests.py::test_continuous_batching_mixed_requests_match_independent_reference PASSED
test_request_block_reuse_integration.py::test_finished_request_releases_blocks_for_late_request_reuse PASSED
test_paged_block_boundary_integration.py::test_paged_block_boundary_growth PASSED
```

- [ ] **Step 4: Commit**

```powershell
git add mytrue_vllm/README.md mytrue_vllm/CMakeLists.txt
git commit -m "docs: record phase 5b device-backed decode boundary"
```

## Verification Matrix

按以下顺序完成最终验证：

```powershell
uv tool run --from cmake cmake -S mytrue_vllm -B mytrue_vllm/build
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -C Release -V
$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

最终验收标准：

- `GPUWorker` decode 执行时不再直接从 `execution_context.decode_host` 读取 `block_table / query_position / kv_seq_len`
- `staged_decode_metadata` 能从 `ExecutionMetadataArena` 已发布的 device metadata 中恢复正确的 decode metadata
- 在 stage 完成后，即使原始 host-side decode metadata 被破坏，materializer 仍能恢复正确 block table
- Phase 5A/4B 的 trace 和 mixed workload correctness 回归保持通过
- 本阶段不需要证明 `paged_attention.cu` 已直接消费 device metadata pointer

## Self-Review

**1. Spec coverage**

- decode execution source-of-truth 从 `context.decode_host` 切换到 staged device metadata：Task 1、Task 2
- 不重写 `paged_attention.cu`、不全面改造 `ModelRunner`：Task 2 约束与 File Map
- README 明确 Phase 5B 只是 device-backed materialization，不夸大为 kernel 直接消费：Task 3
- 现有 worker / engine / integration correctness 回归不退化：Task 2、Task 3、Verification Matrix

**2. Placeholder scan**

- 本计划不包含 `TODO / TBD / implement later`
- 每个 Task 都给出了具体文件路径、代码片段、命令和预期结果

**3. Type consistency**

- device 视图统一使用 `DecodeDeviceMetadataView`
- materializer 输出统一使用 `StagedDecodeExecutionMetadataBatch`
- worker 执行结果仍统一使用 `IterationExecutionResult`
- trace 与验证命令沿用现有 `Phase 5A` 字段命名，不新增不必要别名
