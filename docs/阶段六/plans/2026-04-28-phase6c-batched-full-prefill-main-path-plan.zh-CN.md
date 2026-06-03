# Phase 6C Batched Full-Prefill Main-Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不重写 scheduler、`BatchMetadata` 和 metadata staging plane 的前提下，让 batch 主路径在某个 prefill span 恰好覆盖整段 prompt 时走 full-prefill 执行路径，并把这类执行以可测试的 mode / count trace 形式暴露出来。

**Architecture:** Phase 6C 不改变 scheduler 如何切 chunk，也不改变 `ExecutionMetadataArena` 的 staged prefill metadata 结构；它只在 `BuildBatchExecutionContext(...)` 这一层推导每个 prefill entry 是 `full` 还是 `chunked`，然后让 `GPUWorker::ExecuteIteration(...)` 根据这个 mode 在 `RunPrefill(...)` 和 `RunPrefillChunk(...)` 之间分发。现有对外 JSON 里的 `prefill_chunks` 字段名保留不变，但每个 entry 新增 `prefill_mode`，iteration 顶层新增 `full_prefill_count` / `chunked_prefill_count`，从而把“整段 prompt 已经进入 batch 主链”这件事变成可观测事实。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, `pytest`, `uv`, existing `GPUWorker`, `BatchExecutionContext`, `LLMEngine`, `ModelRunner`, `ExecutionMetadataArena`, `PagedKVCache`

---

> 约束说明 1：当前工作区没有 `.git`。如果执行时 `Test-Path .git` 仍然返回 `False`，则跳过每个 Task 里的 Commit 步骤。  
> 约束说明 2：所有 Python 命令继续使用 `uv`，不要使用系统 `python` / `pip`。  
> 约束说明 3：本阶段只覆盖 “batch 主路径里的 full-prefill dispatch + observability”，不扩展到 `token packing`、`Scheduler` admission 策略重写、`BatchMetadata` staged schema 扩张、`CUDA Graph`、`device-native prefill kernel`、`Llama` 支持。  
> 约束说明 4：本阶段不修改 `QwenModel::ForwardPrefillArgmax(...)`、`ForwardPrefillChunkArgmax(...)` 的数学语义；`embedding.cu`、`rmsnorm.cu`、`dense_attention.cu`、`paged_attention.cu`、`PagedKVCache::WriteToken(...)` 也不在范围内。  
> 约束说明 5：`prefill_chunks` 这个 JSON 字段名为了兼容现有脚本与测试保留不变；Phase 6C 只是在这个数组里的每个 entry 上增加 `prefill_mode`，而不是重命名成新字段。  

## File Map

### Create

- `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`
  - 新增只聚焦 “batch 主路径中 full-prefill 与 chunked-prefill 被区分并追踪” 的 Python integration test。

### Modify

- `mytrue_vllm/include/runtime/batch_execution_context.h`
  - 新增 `PrefillExecutionMode` 枚举；给 `PrefillExecutionEntry` 增加 `prefill_mode` 字段；声明 mode stringify helper。
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
  - 在 `BuildBatchExecutionContext(...)` 内根据 `chunk_start/chunk_end/prompt_token_ids.size()/num_prompt_tokens_consumed` 推导 `prefill_mode`；在 `Validate()` 里校验 mode 与 span 一致。
- `mytrue_vllm/include/runtime/gpu_worker.h`
  - 给 `PrefillExecutionOutput` 增加 `prefill_mode` 字段。
- `mytrue_vllm/src/runtime/gpu_worker.cpp`
  - 让 prefill loop 按 `prefill_mode` 分发到 `RunPrefill(...)` 或 `RunPrefillChunk(...)`；保留 staged metadata identity 校验和 physical block trace。
- `mytrue_vllm/include/engine/llm_engine.h`
  - 给 `BatchIterationTrace::PrefillChunkTrace` 增加 `prefill_mode`；给 `BatchIterationTrace` 增加 `full_prefill_count` / `chunked_prefill_count`。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 把 worker 返回的 `prefill_mode` 写入 trace，并统计 full/chunked prefill 次数。
- `mytrue_vllm/src/main.cpp`
  - 把 `prefill_mode`、`full_prefill_count`、`chunked_prefill_count` 写入 batch `dump-steps-json`。
- `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
  - 补 mode 推导与 validation regression。
- `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 补 batch full-prefill dispatch regression，确认 whole-prompt prefill 走 full path、continuation prefill 走 chunked path。
- `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
  - 在不破坏现有 metadata stats 断言的前提下，补字段存在性检查，确保新 trace 字段稳定落盘。
- `mytrue_vllm/README.md`
  - 记录 Phase 6C 边界、focused checks 和“这仍不是 full device-native prefill / token packing”的结论。
- `mytrue_vllm/docs/README.md`
  - 把阶段六设计/计划入口加入统一文档索引。

### Explicitly Do Not Modify

- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/include/engine/scheduler.h`
- `mytrue_vllm/src/runtime/batch_metadata.cpp`
- `mytrue_vllm/include/runtime/batch_metadata.h`
- `mytrue_vllm/src/runtime/execution_metadata_arena.cpp`
- `mytrue_vllm/include/runtime/execution_metadata_arena.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`

## Task 1: Write the Failing Regressions for Batched Full-Prefill Mode Inference

**Files:**
- Modify: `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`

- [ ] **Step 1: 先在 `test_batch_execution_context.cpp` 里把 full/chunked mode 推导写成失败测试**

在 `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp` 现有 mixed / prefill case 后面补一个新的 full-prefill case，并在已有 chunked case 上补 mode 断言：

```cpp
  if (context.prefill_entries[0].prefill_mode !=
      mytrue_vllm::PrefillExecutionMode::kChunked) {
    throw std::runtime_error("continued prefill span should stay chunked");
  }

  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();

    RequestState full_prefill_state = MakeRequestState(
        "prefill-full",
        {61, 62, 63, 64},
        2,
        0,
        0,
        sequence_id);

    IterationPlan full_plan;
    PrefillChunk whole_prompt_span;
    whole_prompt_span.request_id = "prefill-full";
    whole_prompt_span.sequence_id = sequence_id;
    whole_prompt_span.chunk_start = 0;
    whole_prompt_span.chunk_end = 4;
    full_plan.prefill_chunks.push_back(whole_prompt_span);
    full_plan.total_token_count = 4;

    BatchMetadata full_metadata;
    full_metadata.Build(
        full_plan,
        {&full_prefill_state},
        BuildBlockTables(cache, {sequence_id}));

    PredictedDecodeBatchMetadata empty_predicted_metadata;
    const BatchExecutionContext full_context = BuildBatchExecutionContext(
        full_plan,
        {&full_prefill_state},
        full_metadata,
        empty_predicted_metadata);

    if (full_context.prefill_entries.size() != 1) {
      throw std::runtime_error("full-prefill case should produce exactly one prefill entry");
    }
    if (full_context.prefill_entries[0].prefill_mode !=
        mytrue_vllm::PrefillExecutionMode::kFullPrompt) {
      throw std::runtime_error("whole-prompt prefill span should be marked as full-prefill");
    }
  }
```

这一步现在应当编译失败，因为 `PrefillExecutionMode` 和 `prefill_mode` 字段还不存在。

- [ ] **Step 2: 再在 `test_gpu_worker.cpp` 里把“worker 必须按 mode 分发”的断言补进去**

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 现有 prefill-only case 上补下面两段断言：

```cpp
    if (prefill_result.prefill_results[0].prefill_mode !=
        mytrue_vllm::PrefillExecutionMode::kFullPrompt) {
      throw std::runtime_error(
          "whole-prompt prefill scheduled through GPUWorker should use full-prefill mode");
    }
```

然后在后面再补一个 continuation prefill case：

```cpp
    const std::int32_t continued_sequence_id = worker.CreateSequence();
    RequestState continued_state =
        MakeRequestState("req-continued", {5, 6, 7, 8, 9}, 2, 1, 0, continued_sequence_id);
    continued_state.num_prompt_tokens_consumed = 2;
    continued_state.request.cur_seq_len = 2;
    continued_state.scheduler_state = SchedulerState::kRunningPrefill;

    IterationPlan continued_plan;
    continued_plan.prefill_chunks.push_back({"req-continued", continued_sequence_id, 2, 5});
    continued_plan.total_token_count = 3;

    BatchMetadata continued_metadata;
    continued_metadata.Build(
        continued_plan,
        {&continued_state},
        BuildBlockTables(worker, {continued_sequence_id}));

    const BatchExecutionContext continued_context = BuildBatchExecutionContext(
        continued_plan,
        {&continued_state},
        continued_metadata,
        empty_predicted_metadata);
    const IterationExecutionResult continued_result =
        worker.ExecuteIteration(continued_context);

    if (continued_result.prefill_results[0].prefill_mode !=
        mytrue_vllm::PrefillExecutionMode::kChunked) {
      throw std::runtime_error(
          "continued prefill scheduled through GPUWorker should stay chunked");
    }
```

这里同样故意引用还不存在的 `prefill_mode` 字段，让红灯先亮起来。

- [ ] **Step 3: 只编译这两个目标，确认红灯确实卡在新增的 mode API 缺失上**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
```

Expected:

- 编译失败
- 关键报错应落在：
  - `PrefillExecutionMode` 未声明，或
  - `PrefillExecutionEntry` / `PrefillExecutionOutput` 没有 `prefill_mode`

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/tests/cpp/test_batch_execution_context.cpp `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp
  git commit -m "test: require batched full-prefill mode inference"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add a Prefill Execution Mode to the Batch Execution Context

**Files:**
- Modify: `mytrue_vllm/include/runtime/batch_execution_context.h`
- Modify: `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`

- [ ] **Step 1: 在头文件里声明 `PrefillExecutionMode`，并把 mode 挂到 `PrefillExecutionEntry` 上**

把 `mytrue_vllm/include/runtime/batch_execution_context.h` 改成下面这个形状：

```cpp
enum class PrefillExecutionMode : std::int32_t {
  kChunked = 0,
  kFullPrompt = 1,
};

std::string ToString(PrefillExecutionMode mode);

struct PrefillExecutionEntry {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::vector<std::int32_t> prompt_token_ids;
  PrefillExecutionMode prefill_mode = PrefillExecutionMode::kChunked;
};
```

不要往 `PrefillHostMetadataBuffer` 里加新数组；Phase 6C 的 mode 只是 host-side orchestration 信息，不进入 staged metadata schema。

- [ ] **Step 2: 在 `Validate()` 里补 mode 与 span 的一致性校验**

在 `mytrue_vllm/src/runtime/batch_execution_context.cpp` 的 `BatchExecutionContext::Validate()` prefill 部分补这段逻辑：

```cpp
  for (std::size_t idx = 0; idx < prefill_size; ++idx) {
    const PrefillExecutionEntry& entry = prefill_entries[idx];
    if (entry.prompt_token_ids.empty()) {
      throw std::runtime_error("prefill entry must preserve the full prompt tokens");
    }
    if (entry.chunk_start < 0 ||
        entry.chunk_end <= entry.chunk_start ||
        entry.chunk_end >
            static_cast<std::int32_t>(entry.prompt_token_ids.size())) {
      throw std::runtime_error("prefill entry chunk span is out of prompt bounds");
    }

    const bool covers_whole_prompt =
        entry.chunk_start == 0 &&
        entry.chunk_end == static_cast<std::int32_t>(entry.prompt_token_ids.size());
    const PrefillExecutionMode expected_mode =
        covers_whole_prompt ? PrefillExecutionMode::kFullPrompt
                            : PrefillExecutionMode::kChunked;
    if (entry.prefill_mode != expected_mode) {
      throw std::runtime_error("prefill entry mode does not match the scheduled prompt span");
    }
  }
```

这里故意把规则写得很窄：Phase 6C 只要 span 覆盖整个 prompt，就把它视为 full-prefill；其余都保持 chunked。

- [ ] **Step 3: 在 `BuildBatchExecutionContext(...)` 里推导 full/chunked mode**

在同一个 `.cpp` 文件里构造 `PrefillExecutionEntry` 时补这一段：

```cpp
    const bool is_full_prompt_span =
        request_state.num_prompt_tokens_consumed == 0 &&
        prefill_entry.chunk_start == 0 &&
        prefill_entry.chunk_end ==
            static_cast<std::int32_t>(request_state.request.prompt_token_ids.size());

    entry.prefill_mode = is_full_prompt_span
        ? PrefillExecutionMode::kFullPrompt
        : PrefillExecutionMode::kChunked;
```

注意这里不要改 `BatchMetadata`：mode 推导只依赖现有 `request_state` 和 span，没必要让 metadata plane 额外背一个字段。

- [ ] **Step 4: 跑 `test_batch_execution_context`，确认 context 推导和 validation 转绿**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_batch_execution_context"
```

Expected:

- 编译通过
- `test_batch_execution_context` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/batch_execution_context.h `
          mytrue_vllm/src/runtime/batch_execution_context.cpp `
          mytrue_vllm/tests/cpp/test_batch_execution_context.cpp
  git commit -m "feat: infer batched full-prefill execution mode"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Dispatch Full-Prefill Inside `GPUWorker` and Expose Trace Fields

**Files:**
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
- Create: `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`

- [ ] **Step 1: 先把 Python integration test 写出来，让新 trace 字段先以红灯形式锁定**

新建 `mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_batched_full_prefill_and_chunked_prefill_are_traced_separately(
    tmp_path: Path,
) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "short", "token_ids": [1, 2, 3, 4], "max_new_tokens": 2},
                    {"request_id": "long", "token_ids": [1] * 12, "max_new_tokens": 2},
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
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
    first_iteration = actual["iterations"][0]
    assert first_iteration["batch_kind"] == "prefill-only"
    assert first_iteration["prefill_chunk_count"] == 2
    assert first_iteration["full_prefill_count"] == 1
    assert first_iteration["chunked_prefill_count"] == 1

    traces = {item["request_id"]: item for item in first_iteration["prefill_chunks"]}
    assert traces["short"]["prefill_mode"] == "full"
    assert traces["short"]["chunk_start"] == 0
    assert traces["short"]["chunk_end"] == 4
    assert traces["long"]["prefill_mode"] == "chunked"
    assert traces["long"]["chunk_start"] == 0
    assert traces["long"]["chunk_end"] == 8
```

另外在 `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py` 末尾补下面几条字段存在性断言：

```python
    assert all("full_prefill_count" in item for item in iterations)
    assert all("chunked_prefill_count" in item for item in iterations)
    assert all("prefill_mode" in chunk for item in iterations for chunk in item["prefill_chunks"])
    assert all(
        item["full_prefill_count"] + item["chunked_prefill_count"] == item["prefill_chunk_count"]
        for item in iterations
    )
```

这一步先把 JSON 契约写死，哪怕现在还跑不过也没关系。

- [ ] **Step 2: 先跑新 Python test，确认它因为 trace 字段缺失或 mode 未分流而失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
```

Expected:

- FAIL
- 失败原因应是：
  - `full_prefill_count` / `chunked_prefill_count` / `prefill_mode` 字段缺失，或
  - `short` 请求仍被当作 chunked prefill 处理

- [ ] **Step 3: 给 `PrefillExecutionOutput` 和 `GPUWorker` 补 mode 分发**

先改 `mytrue_vllm/include/runtime/gpu_worker.h`：

```cpp
struct PrefillExecutionOutput {
  std::string request_id;
  std::int32_t request_slot = -1;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  PrefillExecutionMode prefill_mode = PrefillExecutionMode::kChunked;
  std::vector<std::int32_t> physical_blocks;
  ModelStepOutput model_output;
};
```

再改 `mytrue_vllm/src/runtime/gpu_worker.cpp` 的 prefill loop：

```cpp
    PrefillExecutionOutput prefill_output;
    prefill_output.request_id = entry.request_id;
    prefill_output.request_slot = staged.request_slot;
    prefill_output.sequence_id = staged.sequence_id;
    prefill_output.chunk_start = staged.chunk_start;
    prefill_output.chunk_end = staged.chunk_end;
    prefill_output.prefill_mode = entry.prefill_mode;

    if (entry.prefill_mode == PrefillExecutionMode::kFullPrompt) {
      prefill_output.model_output = model_runner_.RunPrefill(
          entry.prompt_token_ids,
          compute_stream_,
          staged.sequence_id);
    } else {
      prefill_output.model_output = model_runner_.RunPrefillChunk(
          entry.prompt_token_ids,
          staged.chunk_start,
          staged.chunk_end,
          compute_stream_,
          staged.sequence_id);
    }

    prefill_output.physical_blocks = PhysicalBlocksForTokenRange(
        staged.sequence_id,
        staged.chunk_start,
        staged.chunk_end);
```

不要把 `GPUWorker` 改成调用 owned `RunPrefill(prompt_token_ids, sequence_id)` overload；这里必须继续走 external-stream direct path，避免在 batch path 内重复 staging metadata。

- [ ] **Step 4: 把 `prefill_mode` 和 full/chunked count 贯穿到 `LLMEngine` trace 与 CLI JSON**

先改 `mytrue_vllm/include/engine/llm_engine.h`：

```cpp
  struct PrefillChunkTrace {
    std::string request_id;
    std::string prefill_mode;
    std::int32_t chunk_start = 0;
    std::int32_t chunk_end = 0;
    std::vector<std::int32_t> physical_blocks;
  };

  std::int32_t full_prefill_count = 0;
  std::int32_t chunked_prefill_count = 0;
```

再改 `mytrue_vllm/src/engine/llm_engine.cpp` 的 prefill result loop：

```cpp
      trace.prefill_mode = ToString(prefill_output.prefill_mode);
      if (prefill_output.prefill_mode == PrefillExecutionMode::kFullPrompt) {
        ++iteration_trace.full_prefill_count;
      } else {
        ++iteration_trace.chunked_prefill_count;
      }
```

最后改 `mytrue_vllm/src/main.cpp` 的 batch JSON writer：

```cpp
      ofs << "          \"prefill_mode\": \"" << chunk.prefill_mode << "\",\n";
      ofs << "          \"chunk_start\": " << chunk.chunk_start << ",\n";
```

以及 iteration 顶层：

```cpp
    ofs << "      \"full_prefill_count\": " << iteration.full_prefill_count << ",\n";
    ofs << "      \"chunked_prefill_count\": " << iteration.chunked_prefill_count << ",\n";
    ofs << "      \"prefill_chunk_count\": " << iteration.prefill_chunk_count << ",\n";
```

这里保持 `prefill_chunk_count` 不重命名；Phase 6C 的目标是兼容扩展，而不是打断已有脚本。

- [ ] **Step 5: 跑 C++ focused tests，确认 worker 分发与 trace 收口都通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_gpu_worker
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_gpu_worker|test_batch_execution_context"
```

Expected:

- `test_gpu_worker` PASS
- `test_batch_execution_context` 继续 PASS

- [ ] **Step 6: 跑 Python integration tests，确认新 JSON 契约转绿且旧 metadata trace 不回退**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- 新增的 `test_batched_full_prefill_path_integration.py` PASS
- 旧的 metadata trace / mixed workload integration 都继续 PASS

- [ ] **Step 7: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/gpu_worker.h `
          mytrue_vllm/src/runtime/gpu_worker.cpp `
          mytrue_vllm/include/engine/llm_engine.h `
          mytrue_vllm/src/engine/llm_engine.cpp `
          mytrue_vllm/src/main.cpp `
          mytrue_vllm/tests/cpp/test_gpu_worker.cpp `
          mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py `
          mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py
  git commit -m "feat: route batched whole-prompt prefill through full path"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Update README, Refresh Doc Index, and Run the Phase 6C Closeout Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`

- [ ] **Step 1: 在 README 里把 Phase 6C 的边界写清楚**

在 `mytrue_vllm/README.md` 的 `Phase 6B boundary:` 后面新增：

```text
Phase 6C boundary:

- `BuildBatchExecutionContext(...)` now classifies each staged prefill span as `full` or `chunked` without changing scheduler chunk sizing or the staged metadata schema.
- `GPUWorker::ExecuteIteration(...)` now dispatches whole-prompt prefill spans through `RunPrefill(..., compute_stream_, sequence_id)` and keeps partial / continued spans on `RunPrefillChunk(...)`.
- batch `dump-steps-json` keeps the historical `prefill_chunks` array name, but each entry now exposes `prefill_mode`, and each iteration exposes `full_prefill_count` plus `chunked_prefill_count`.
- this is still not token packing or full device-native prefill; `prompt_token_ids`, `embedding`, `rmsnorm`, `dense attention`, and `PagedKVCache::WriteToken(...)` remain outside the staged/device-native scope.
```

然后在测试章节补充：

```text
Phase 6C focused C++ checks:

- `test_batch_execution_context`
- `test_gpu_worker`

Phase 6C focused Python checks:

- `test_batched_full_prefill_path_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
- `test_continuous_batching_mixed_requests.py`
```

- [ ] **Step 2: 更新 `docs/README.md`，把阶段六计划入口接进去**

把 `mytrue_vllm/docs/README.md` 的目录结构补成至少下面这样：

```markdown
- `阶段五/`
  - `designs/`: GPUWorker Metadata Batching / Device-Backed Decode Metadata / Stream-Aware 设计文档
  - `plans/`: 阶段五实现计划
- `阶段六/`
  - `designs/`: Full-Prefill 相关设计文档
  - `plans/`: 阶段六实现计划
  - `summaries/`: 阶段六阶段总结
```

并在快速入口里新增：

```markdown
- [阶段六设计（6A）](./阶段六/designs/2026-04-27-phase6a-paged-full-prefill-internal-stream-aware-design.zh-CN.md)
- [阶段六设计（6B）](./阶段六/designs/2026-04-28-phase6b-single-request-full-prefill-staged-metadata-design.zh-CN.md)
- [阶段六计划（6A）](./阶段六/plans/2026-04-27-phase6a-paged-full-prefill-internal-stream-aware-plan.zh-CN.md)
- [阶段六计划（6B）](./阶段六/plans/2026-04-28-phase6b-single-request-full-prefill-staged-metadata-plan.zh-CN.md)
- [阶段六计划（6C）](./阶段六/plans/2026-04-28-phase6c-batched-full-prefill-main-path-plan.zh-CN.md)
```

- [ ] **Step 3: 跑 Phase 6C closeout matrix，确认 full-prefill batch main-path 接入没有把前面阶段打回去**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_batch_execution_context|test_gpu_worker|test_model_runner_full_prefill_stream|test_model_runner_prefill_chunk_stream|test_model_runner_decode_stream"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_full_prefill_matches_chunked_prefill.py -v -m integration
```

Expected:

- focused C++ tests 全部 PASS
- Phase 6C 新增 integration PASS
- 既有 paged full prefill / chunked prefill / mixed workload 行为都不回退

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md `
          mytrue_vllm/docs/阶段六/plans/2026-04-28-phase6c-batched-full-prefill-main-path-plan.zh-CN.md
  git commit -m "docs: record phase 6c batched full-prefill plan"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Self-Review

- 这份计划只覆盖 “batch 主路径里 whole-prompt prefill 的 dispatch + trace 收口”，没有把 `token packing`、`CUDA Graph`、`profile / benchmark`、`Llama` 支持混进来。
- 计划里的新增命名统一为：
  - `PrefillExecutionMode`
  - `prefill_mode`
  - `full_prefill_count`
  - `chunked_prefill_count`
- 计划明确保持以下边界不变：
  - scheduler 仍只产出 span，不产出新的 prefill mode 字段
  - staged metadata schema 不扩张
  - `prefill_chunks` JSON 名称保留
- 计划里没有 `TODO`、`TBD`、`implement later`、`类似 Task N` 之类占位项。

