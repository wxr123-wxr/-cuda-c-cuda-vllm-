# Phase 7A Token Packing Shape Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改 `QwenModel` 数学语义、不引入 fused kernel 的前提下，把 packed-prefill group 作为 batch 主链中的一等公民契约引入系统，并通过 trace / JSON / 测试稳定暴露出来。

**Architecture:** 本阶段只建立 `Scheduler -> BatchMetadata -> BatchExecutionContext -> LLMEngine trace -> JSON` 的 packed-prefill 形状，不立即改变 `GPUWorker` 的逐条 prefill 执行方式。`prefill_chunks` 继续保留为 legacy flattened view，新的 `packed_prefill_groups` 负责表达无 padding 的 packed token 布局，为下一阶段真实性能优化铺路。

**Tech Stack:** `C++17`, `CUDA Runtime`, `cuBLAS`, `CMake`, `ctest`, `pytest`, `uv`, existing `Scheduler`, `BatchMetadata`, `BatchExecutionContext`, `GPUWorker`, `LLMEngine`

---

> 约束说明 1：当前工作区没有 `.git`。如执行时 `Test-Path .git` 仍返回 `False`，则跳过每个 Task 里的 Commit 步骤。  
> 约束说明 2：本阶段不修改 `QwenModel`、`DecoderLayer`、`embedding.cu`、`rmsnorm.cu`、`dense_attention.cu`、`paged_attention.cu` 的数学或 kernel 语义。  
> 约束说明 3：本阶段不是 fused multi-request prefill phase；`GPUWorker` 仍可保持 flat `prefill_entries` 的串行 correctness-first 执行。  
> 约束说明 4：`prefill_chunks` JSON 字段名继续保留，新的 packed 视图以补充字段形式暴露，不能破坏现有脚本。  

## File Map

### Create

- `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`
  - 新增 packed-prefill trace 的 Python 集成回归。

### Modify

- `mytrue_vllm/include/engine/scheduler.h`
  - 新增 `PackedPrefillSegment`、`PackedPrefillGroup`，并将其接入 `IterationPlan`。
- `mytrue_vllm/src/engine/scheduler.cpp`
  - 生成 packed-prefill group，保持 `prefill_chunks` 为 flattened legacy view。
- `mytrue_vllm/include/runtime/batch_metadata.h`
  - 新增 packed-prefill group 边界 getter 与存储字段。
- `mytrue_vllm/src/runtime/batch_metadata.cpp`
  - 根据 `IterationPlan.packed_prefill_groups` 构造 group indptr / packed token indptr。
- `mytrue_vllm/include/runtime/batch_execution_context.h`
  - 新增 packed-prefill execution group host-side 视图。
- `mytrue_vllm/src/runtime/batch_execution_context.cpp`
  - 构建并校验 packed-prefill execution group。
- `mytrue_vllm/include/engine/llm_engine.h`
  - 新增 packed-prefill group trace 与 iteration 级 packed 统计字段。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 把 `IterationPlan.packed_prefill_groups` 映射到 `BatchIterationTrace`。
- `mytrue_vllm/src/main.cpp`
  - 将 packed-prefill group trace 写入 batch `dump-steps-json`。
- `mytrue_vllm/tests/cpp/test_scheduler.cpp`
  - 新增 scheduler packed group 形成回归。
- `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`
  - 新增 metadata packed group 边界回归。
- `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
  - 新增 execution context packed group 校验回归。
- `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
  - 新增 packed-prefill group 字段存在性与一致性断言。
- `mytrue_vllm/README.md`
  - 记录 Phase 7A 边界与 focused checks。
- `mytrue_vllm/docs/README.md`
  - 补齐阶段七设计 / 计划入口。

### Explicitly Do Not Modify

- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/kernels/embedding.cu`
- `mytrue_vllm/src/kernels/rmsnorm.cu`
- `mytrue_vllm/src/kernels/dense_attention.cu`
- `mytrue_vllm/src/kernels/paged_attention.cu`

## Task 1: Write the Failing Regressions for Packed-Prefill Shape

**Files:**
- Modify: `mytrue_vllm/tests/cpp/test_scheduler.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`
- Create: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`

- [ ] **Step 1: 在 `test_scheduler.cpp` 里先把 packed-prefill group 的红灯写出来**

在 `mytrue_vllm/tests/cpp/test_scheduler.cpp` 末尾追加下面这个 case：

```cpp
  {
    RequestState short_prefill =
        MakeRequestState("prefill-short", {61, 62}, 1, 0, 0, 400);
    RequestState long_prefill =
        MakeRequestState("prefill-long", {71, 72, 73}, 1, 1, 0, 401);

    SchedulerConfig cfg;
    cfg.max_running_requests = 2;
    cfg.max_batch_tokens = 5;
    cfg.prefill_chunk_tokens = 5;
    Scheduler scheduler(cfg);

    std::vector<RequestState*> requests{&short_prefill, &long_prefill};
    const IterationPlan plan = scheduler.BuildIterationPlan(requests);

    if (plan.prefill_chunks.size() != 2) {
      throw std::runtime_error("expected two flat prefill chunks before packing");
    }
    if (plan.packed_prefill_groups.size() != 1) {
      throw std::runtime_error("two prefill chunks in one iteration should form one packed group");
    }

    const auto& group = plan.packed_prefill_groups[0];
    if (group.packed_token_count != 5 || group.segments.size() != 2) {
      throw std::runtime_error("packed group should preserve summed token count without padding");
    }
    if (group.segments[0].request_id != "prefill-short" ||
        group.segments[0].packed_token_begin != 0 ||
        group.segments[0].packed_token_end != 2) {
      throw std::runtime_error("first packed segment offset is incorrect");
    }
    if (group.segments[1].request_id != "prefill-long" ||
        group.segments[1].packed_token_begin != 2 ||
        group.segments[1].packed_token_end != 5) {
      throw std::runtime_error("second packed segment offset is incorrect");
    }
  }
```

- [ ] **Step 2: 在 `test_batch_metadata.cpp` 里补 packed group 边界断言**

在现有 prefill-only case 后追加下面这段：

```cpp
  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t first_sequence_id = cache.CreateSequence();
    const std::int32_t second_sequence_id = cache.CreateSequence();

    RequestState first_prefill =
        MakeRequestState("pack-a", 2, 1, 0, 0, first_sequence_id);
    RequestState second_prefill =
        MakeRequestState("pack-b", 3, 1, 1, 0, second_sequence_id);

    IterationPlan plan;
    PrefillChunk first_chunk;
    first_chunk.request_id = "pack-a";
    first_chunk.sequence_id = first_sequence_id;
    first_chunk.chunk_start = 0;
    first_chunk.chunk_end = 2;
    plan.prefill_chunks.push_back(first_chunk);

    PrefillChunk second_chunk;
    second_chunk.request_id = "pack-b";
    second_chunk.sequence_id = second_sequence_id;
    second_chunk.chunk_start = 0;
    second_chunk.chunk_end = 3;
    plan.prefill_chunks.push_back(second_chunk);

    plan.total_token_count = 5;

    BatchMetadata metadata;
    metadata.Build(
        plan,
        {&first_prefill, &second_prefill},
        BuildBlockTables(cache, {first_sequence_id, second_sequence_id}));

    if (metadata.prefill_group_indptr() != std::vector<std::int32_t>({0, 2})) {
      throw std::runtime_error("packed prefill group entry boundaries are incorrect");
    }
    if (metadata.prefill_packed_token_indptr() != std::vector<std::int32_t>({0, 5})) {
      throw std::runtime_error("packed prefill token boundaries are incorrect");
    }
  }
```

- [ ] **Step 3: 新建 Python 集成测试，先把 JSON 契约红灯写出来**

创建 `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_packed_prefill_trace_exposes_group_shape(tmp_path: Path) -> None:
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
    assert first_iteration["packed_prefill_group_count"] == 1
    assert first_iteration["packed_prefill_segment_count"] == 2
    assert len(first_iteration["packed_prefill_groups"]) == 1
    assert first_iteration["packed_prefill_groups"][0]["packed_token_count"] == 12
    assert [segment["request_id"] for segment in first_iteration["packed_prefill_groups"][0]["segments"]] == ["short", "long"]
```

- [ ] **Step 4: 跑红灯，确认失败点真的是 packed API / JSON 字段尚不存在**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_scheduler
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_metadata
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
```

Expected:

- C++ 编译失败，报错落在 `packed_prefill_groups`、`prefill_group_indptr()` 或 `prefill_packed_token_indptr()` 不存在
- 或 Python 测试失败，报错落在 `packed_prefill_group_count` / `packed_prefill_groups` 字段缺失

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/tests/cpp/test_scheduler.cpp `
          mytrue_vllm/tests/cpp/test_batch_metadata.cpp `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py
  git commit -m "test: require packed prefill shape traces"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 2: Add Packed-Prefill Groups to the Scheduler and Batch Metadata

**Files:**
- Modify: `mytrue_vllm/include/engine/scheduler.h`
- Modify: `mytrue_vllm/src/engine/scheduler.cpp`
- Modify: `mytrue_vllm/include/runtime/batch_metadata.h`
- Modify: `mytrue_vllm/src/runtime/batch_metadata.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_scheduler.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`

- [ ] **Step 1: 在 `scheduler.h` 中把 packed 结构声明出来**

把 `mytrue_vllm/include/engine/scheduler.h` 改成下面这个形状：

```cpp
struct PackedPrefillSegment {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t chunk_start = 0;
  std::int32_t chunk_end = 0;
  std::int32_t packed_token_begin = 0;
  std::int32_t packed_token_end = 0;
};

struct PackedPrefillGroup {
  std::vector<PackedPrefillSegment> segments;
  std::int32_t packed_token_count = 0;
};

struct IterationPlan {
  std::vector<std::string> decode_request_ids;
  std::vector<PrefillChunk> prefill_chunks;
  std::vector<PackedPrefillGroup> packed_prefill_groups;
  std::int32_t total_token_count = 0;
};
```

- [ ] **Step 2: 在 `scheduler.cpp` 里把 flat prefill chunk 组装成一个 packed group**

在 `mytrue_vllm/src/engine/scheduler.cpp` 里新增 helper：

```cpp
namespace {

std::vector<PackedPrefillGroup> BuildPackedPrefillGroups(
    const std::vector<PrefillChunk>& prefill_chunks) {
  if (prefill_chunks.empty()) {
    return {};
  }

  PackedPrefillGroup group;
  std::int32_t packed_cursor = 0;
  for (const PrefillChunk& chunk : prefill_chunks) {
    PackedPrefillSegment segment;
    segment.request_id = chunk.request_id;
    segment.sequence_id = chunk.sequence_id;
    segment.chunk_start = chunk.chunk_start;
    segment.chunk_end = chunk.chunk_end;
    segment.packed_token_begin = packed_cursor;
    packed_cursor += chunk.chunk_end - chunk.chunk_start;
    segment.packed_token_end = packed_cursor;
    group.segments.push_back(std::move(segment));
  }
  group.packed_token_count = packed_cursor;
  return {std::move(group)};
}

}  // namespace
```

然后在 `BuildIterationPlan(...)` 末尾补：

```cpp
  plan.packed_prefill_groups = BuildPackedPrefillGroups(plan.prefill_chunks);
  return plan;
```

- [ ] **Step 3: 在 `batch_metadata` 里保留 packed group 边界信息**

把 `mytrue_vllm/include/runtime/batch_metadata.h` 增补为：

```cpp
  const std::vector<std::int32_t>& prefill_group_indptr() const;
  const std::vector<std::int32_t>& prefill_packed_token_indptr() const;

 private:
  std::vector<std::int32_t> prefill_group_indptr_;
  std::vector<std::int32_t> prefill_packed_token_indptr_;
```

并在 `mytrue_vllm/src/runtime/batch_metadata.cpp` 的 `Build(...)` 里补：

```cpp
  prefill_group_indptr_.push_back(0);
  prefill_packed_token_indptr_.push_back(0);
  for (const PackedPrefillGroup& group : plan.packed_prefill_groups) {
    prefill_group_indptr_.push_back(
        prefill_group_indptr_.back() +
        static_cast<std::int32_t>(group.segments.size()));
    prefill_packed_token_indptr_.push_back(
        prefill_packed_token_indptr_.back() + group.packed_token_count);
  }
```

同时在 `Reset()` 里清空，并补上 getter 实现。

- [ ] **Step 4: 跑 focused C++ tests，确认 packed plan / metadata 已转绿**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_scheduler
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata"
```

Expected:

- `scheduler` PASS
- `batch_metadata` PASS

- [ ] **Step 5: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/engine/scheduler.h `
          mytrue_vllm/src/engine/scheduler.cpp `
          mytrue_vllm/include/runtime/batch_metadata.h `
          mytrue_vllm/src/runtime/batch_metadata.cpp `
          mytrue_vllm/tests/cpp/test_scheduler.cpp `
          mytrue_vllm/tests/cpp/test_batch_metadata.cpp
  git commit -m "feat: add packed prefill groups to scheduler metadata"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 3: Thread Packed Shape Through Execution Context, Engine Trace, and JSON

**Files:**
- Modify: `mytrue_vllm/include/runtime/batch_execution_context.h`
- Modify: `mytrue_vllm/src/runtime/batch_execution_context.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp`
- Modify: `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py`
- Modify: `mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py`

- [ ] **Step 1: 在 execution context 里加 packed group host-side 视图**

把 `mytrue_vllm/include/runtime/batch_execution_context.h` 增补为：

```cpp
struct PackedPrefillExecutionGroup {
  std::int32_t entry_begin = 0;
  std::int32_t entry_end = 0;
  std::int32_t packed_token_begin = 0;
  std::int32_t packed_token_end = 0;
};

struct PackedPrefillHostMetadataBuffer {
  std::vector<std::int32_t> group_indptr;
  std::vector<std::int32_t> packed_token_indptr;
};

struct BatchExecutionContext {
  BatchKind batch_kind = BatchKind::kEmpty;
  std::int32_t total_token_count = 0;
  std::vector<DecodeExecutionEntry> decode_entries;
  std::vector<PrefillExecutionEntry> prefill_entries;
  std::vector<PackedPrefillExecutionGroup> packed_prefill_groups;
  DecodeHostMetadataBuffer decode_host;
  PrefillHostMetadataBuffer prefill_host;
  PackedPrefillHostMetadataBuffer packed_prefill_host;
```

- [ ] **Step 2: 在 `BuildBatchExecutionContext(...)` / `Validate()` 里构造并校验这些边界**

在 `mytrue_vllm/src/runtime/batch_execution_context.cpp` 里补下面这段构造逻辑：

```cpp
  context.packed_prefill_host.group_indptr = batch_metadata.prefill_group_indptr();
  context.packed_prefill_host.packed_token_indptr =
      batch_metadata.prefill_packed_token_indptr();

  for (std::size_t idx = 1; idx < context.packed_prefill_host.group_indptr.size(); ++idx) {
    PackedPrefillExecutionGroup group;
    group.entry_begin = context.packed_prefill_host.group_indptr[idx - 1];
    group.entry_end = context.packed_prefill_host.group_indptr[idx];
    group.packed_token_begin = context.packed_prefill_host.packed_token_indptr[idx - 1];
    group.packed_token_end = context.packed_prefill_host.packed_token_indptr[idx];
    context.packed_prefill_groups.push_back(group);
  }
```

并在 `Validate()` 里补：

```cpp
  if (packed_prefill_host.group_indptr.empty() != packed_prefill_groups.empty()) {
    throw std::runtime_error("packed prefill group metadata is internally inconsistent");
  }
  if (!packed_prefill_host.group_indptr.empty() &&
      packed_prefill_host.group_indptr.front() != 0) {
    throw std::runtime_error("packed prefill group indptr must start at zero");
  }
```

- [ ] **Step 3: 在 engine trace / JSON 里把 packed group 暴露出来**

把 `mytrue_vllm/include/engine/llm_engine.h` 增补为：

```cpp
  struct PackedPrefillSegmentTrace {
    std::string request_id;
    std::int32_t chunk_start = 0;
    std::int32_t chunk_end = 0;
    std::int32_t packed_token_begin = 0;
    std::int32_t packed_token_end = 0;
  };

  struct PackedPrefillGroupTrace {
    std::int32_t packed_token_count = 0;
    std::vector<PackedPrefillSegmentTrace> segments;
  };

  std::int32_t packed_prefill_group_count = 0;
  std::int32_t packed_prefill_segment_count = 0;
  std::vector<PackedPrefillGroupTrace> packed_prefill_groups;
```

然后在 `mytrue_vllm/src/engine/llm_engine.cpp` 里，在 prefill trace 初始化之后补：

```cpp
    iteration_trace.packed_prefill_group_count =
        static_cast<std::int32_t>(plan.packed_prefill_groups.size());
    for (const auto& group : plan.packed_prefill_groups) {
      BatchIterationTrace::PackedPrefillGroupTrace trace_group;
      trace_group.packed_token_count = group.packed_token_count;
      iteration_trace.packed_prefill_segment_count +=
          static_cast<std::int32_t>(group.segments.size());
      for (const auto& segment : group.segments) {
        BatchIterationTrace::PackedPrefillSegmentTrace trace_segment;
        trace_segment.request_id = segment.request_id;
        trace_segment.chunk_start = segment.chunk_start;
        trace_segment.chunk_end = segment.chunk_end;
        trace_segment.packed_token_begin = segment.packed_token_begin;
        trace_segment.packed_token_end = segment.packed_token_end;
        trace_group.segments.push_back(std::move(trace_segment));
      }
      iteration_trace.packed_prefill_groups.push_back(std::move(trace_group));
    }
```

最后在 `mytrue_vllm/src/main.cpp` 的 batch JSON writer 里写出：

```cpp
    ofs << "      \"packed_prefill_group_count\": " << iteration.packed_prefill_group_count << ",\n";
    ofs << "      \"packed_prefill_segment_count\": " << iteration.packed_prefill_segment_count << ",\n";
    ofs << "      \"packed_prefill_groups\": [\n";
```

每个 group 再输出：

```cpp
        {
          "packed_token_count": 12,
          "segments": [
            {
              "request_id": "short",
              "chunk_start": 0,
              "chunk_end": 4,
              "packed_token_begin": 0,
              "packed_token_end": 4
            }
          ]
        }
```

- [ ] **Step 4: 补齐 C++ / Python 回归，确认 packed 形状被稳定贯穿**

在 `mytrue_vllm/tests/cpp/test_batch_execution_context.cpp` 增加：

```cpp
    if (context.packed_prefill_groups.size() != 1) {
      throw std::runtime_error("full packed-prefill case should expose one packed group");
    }
    if (context.packed_prefill_groups[0].entry_begin != 0 ||
        context.packed_prefill_groups[0].entry_end != 1 ||
        context.packed_prefill_groups[0].packed_token_begin != 0 ||
        context.packed_prefill_groups[0].packed_token_end != 4) {
      throw std::runtime_error("packed prefill group boundaries are inconsistent");
    }
```

在 `mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py` 末尾补：

```python
    assert all("packed_prefill_group_count" in item for item in iterations)
    assert all("packed_prefill_segment_count" in item for item in iterations)
    assert all("packed_prefill_groups" in item for item in iterations)
    assert all(
        item["packed_prefill_segment_count"]
        == sum(len(group["segments"]) for group in item["packed_prefill_groups"])
        for item in iterations
    )
```

- [ ] **Step 5: 跑 focused tests，确认 packed shape 贯穿成功**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_execution_context
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "test_batch_execution_context|scheduler|batch_metadata"
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
```

Expected:

- `test_batch_execution_context` PASS
- `scheduler` PASS
- `batch_metadata` PASS
- 两个 Python integration PASS

- [ ] **Step 6: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/include/runtime/batch_execution_context.h `
          mytrue_vllm/src/runtime/batch_execution_context.cpp `
          mytrue_vllm/include/engine/llm_engine.h `
          mytrue_vllm/src/engine/llm_engine.cpp `
          mytrue_vllm/src/main.cpp `
          mytrue_vllm/tests/cpp/test_batch_execution_context.cpp `
          mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py `
          mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py
  git commit -m "feat: expose packed prefill group traces"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Task 4: Update Docs and Run the Phase 7A Closeout Matrix

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`

- [ ] **Step 1: 在 `README.md` 里写清楚 Phase 7A 的边界**

在现有 Phase 6C boundary 后新增：

```text
Phase 7A boundary:

- batch iteration planning now exposes `packed_prefill_groups` as a host-side packing shape, while keeping `prefill_chunks` as the flattened compatibility view.
- `BatchMetadata`, `BatchExecutionContext`, and batch `dump-steps-json` now preserve packed-prefill group boundaries and packed token offsets.
- `GPUWorker` still executes prefill spans through the existing per-entry correctness-first path; this phase does not introduce fused multi-request prefill kernels.
- this is still not true CUDA-side token packing or device-native packed prefill execution; model math and kernels remain unchanged in this phase.
```

并补 focused checks：

```text
Phase 7A focused C++ checks:

- `scheduler`
- `batch_metadata`
- `test_batch_execution_context`

Phase 7A focused Python checks:

- `test_packed_prefill_trace_integration.py`
- `test_gpuworker_metadata_trace_integration.py`
```

- [ ] **Step 2: 在 `docs/README.md` 里补齐阶段七入口**

把目录结构补成：

```markdown
- `阶段七/`
  - `designs/`: 阶段七 7A Token Packing Shape 设计文档
  - `plans/`: 阶段七 7A 实现计划
  - `summaries/`: 阶段七总结
```

并在快速入口里新增：

```markdown
- [阶段七设计（7A）](./阶段七/designs/2026-04-29-phase7a-token-packing-shape-design.zh-CN.md)
- [阶段七计划（7A）](./阶段七/plans/2026-04-29-phase7a-token-packing-shape-plan.zh-CN.md)
```

- [ ] **Step 3: 跑 Phase 7A closeout matrix**

Run:

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "scheduler|batch_metadata|test_batch_execution_context|test_gpu_worker|llm_engine_batch"

$env:UV_OFFLINE='1'
$env:MYTRUE_VLLM_HF_REFERENCE_DEVICE='cpu'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_packed_prefill_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_gpuworker_metadata_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_batched_full_prefill_path_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

Expected:

- focused C++ tests PASS
- packed-prefill trace integration PASS
- carried-forward mixed workload / full-prefill / block reuse regressions继续 PASS

- [ ] **Step 4: Commit**

```powershell
if (Test-Path .git) {
  git add mytrue_vllm/README.md `
          mytrue_vllm/docs/README.md
  git commit -m "docs: record phase 7a token packing shape plan"
} else {
  Write-Host "Skip commit: .git not present"
}
```

## Self-Review

- 本计划明确把 Phase 7 拆成更小的 7A 子阶段，只做 packed-prefill shape 与 observability，不把 fused kernel、device-native prefill、profiling 数字和 Llama 支持混进来。
- 计划始终保留 `prefill_chunks` 为兼容视图，避免一次性打断现有 batch 主链与脚本。
- 计划中的 packed 相关命名统一为：
  - `PackedPrefillSegment`
  - `PackedPrefillGroup`
  - `packed_prefill_groups`
  - `packed_prefill_group_count`
  - `packed_prefill_segment_count`
- 本计划没有使用 `TODO`、`TBD` 或“类似 Task N”这类占位语句。
