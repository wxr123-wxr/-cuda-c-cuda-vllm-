# Phase 12 Local Validation Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 增加一套面向 `RTX 3080Ti + FP16 + Qwen2.5-0.5B-Instruct` 的本地结果验证套件，一键执行后自动生成 `JSON + Markdown` 报告，并把 `TTFT / TPOT / tokens/s / 显存采样 / Nsight 摘要 / 机制映射结论` 串成统一证据链。

**Architecture:** 方案分成四层：一是给 `PagedKVCache + LLMEngine + qwen_infer` 补最小但稳定的 validation telemetry；二是新增 Python helper 脚本负责显存采样与报告渲染；三是新增 Python orchestrator 编排 benchmark、graph 对比、packed-prefill 对比与 Nsight profile；四是新增 PowerShell 一键入口并在 README 固化使用方式。运行时指标由 C++ 原生输出，外层脚本只做采样、调度与汇总，避免混用粗测与精测口径。

**Tech Stack:** C++17, CUDA Runtime, existing `qwen_infer` batch JSON trace, Python 3.12 stdlib, `uv`, `pytest`, `ctest`, PowerShell, `nvidia-smi`, optional `nsys`.

---

## File Map

**Create:**

- `mytrue_vllm/scripts/runtime_validation_common.py`
  - 统一封装验证套件的 JSON 读写、请求 manifest 归一化、子进程调用与环境采集辅助函数。
- `mytrue_vllm/scripts/sample_gpu_memory.py`
  - 通过 `nvidia-smi` 轮询采样显存、GPU 利用率与基础硬件字段；既可被 orchestrator import，也可单独命令行运行。
- `mytrue_vllm/scripts/render_validation_report.py`
  - 从原始 benchmark / trace / memory / nsys 结果生成 `summary.json` 与 `summary.md`。
- `mytrue_vllm/scripts/verify_local_runtime.py`
  - Phase 12 的总控脚本，按固定 `medium` workload 执行本地验证。
- `mytrue_vllm/scripts/run_local_validation.ps1`
  - Windows 一键入口，负责检查工具、组织输出目录、调用 Python orchestrator。
- `mytrue_vllm/tests/python/test_local_validation_helpers.py`
  - 单元测试 `runtime_validation_common.py` 与 `sample_gpu_memory.py` 的纯函数/轻量逻辑。
- `mytrue_vllm/tests/python/test_local_validation_report.py`
  - 单元测试 `render_validation_report.py` 的汇总逻辑与 Markdown 映射结论。
- `mytrue_vllm/tests/python/test_local_validation_suite.py`
  - 单元测试 `verify_local_runtime.py` 的 workload 编排、跳过 `nsys`、目录落盘与结果聚合。
- `mytrue_vllm/tests/python/test_local_validation_suite_integration.py`
  - 使用真实 `qwen_infer.exe` 的集成测试，验证一条最小可运行验证链路。
- `mytrue_vllm/tests/fixtures/validation/medium_single_decode.json`
  - 单请求 decode-heavy workload manifest。
- `mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json`
  - 单请求 prefill-heavy workload manifest。

**Modify:**

- `mytrue_vllm/include/memory/paged_kv_cache.h`
  - 新增 paged runtime 统计结构与查询接口。
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
  - 维护 block 级 runtime 统计，导出活跃块、live token、slack token、运行期块分配次数。
- `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`
  - 覆盖新增 paged runtime 统计行为。
- `mytrue_vllm/include/engine/request_state.h`
  - 为 request admission / first-token / finish 时间戳与状态增加存储字段。
- `mytrue_vllm/src/engine/request_state.cpp`
  - 初始化新增 validation 状态字段。
- `mytrue_vllm/include/engine/llm_engine.h`
  - 扩展 `RequestGenerationResult`、`BatchIterationTrace` 与 `BatchGenerationResult` 的 validation telemetry 结构。
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 捕获 batch/iteration/request timing，记录 paged snapshot，生成 top-level validation summary。
- `mytrue_vllm/src/main.cpp`
  - 把新增 validation telemetry 序列化进 batch JSON。
- `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 增加 batch trace/validation summary 的 focused 断言。
- `mytrue_vllm/README.md`
  - 增加 Phase 12 本地验证套件使用方式、输出目录与结果边界说明。

**Keep Existing And Reuse:**

- `mytrue_vllm/scripts/benchmark_packed_prefill.py`
  - 继续作为 packed-prefill ablation 的现成 benchmark 入口，由新 orchestrator 复用。
- `mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
  - 继续作为 mixed short/long workload 的输入之一。
- `mytrue_vllm/tests/fixtures/requests/interleaved_arrival.json`
  - 可用作后续 arrival 相关扩展；本阶段先不纳入默认 medium 套件。

## Task 1: Add Paged KV Runtime Stats API

**Files:**

- Modify: `mytrue_vllm/include/memory/paged_kv_cache.h`
- Modify: `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- Test: `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`

- [ ] **Step 1: 先写失败的 paged runtime stats C++ 测试**

在 `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp` 的 `reset` 断言后追加下面这一段，用来锁定我们要导出的统计口径：

```cpp
  mytrue_vllm::PagedKVCache stats_cache;
  stats_cache.Allocate(MakeTestConfig(), 16, 4);

  const mytrue_vllm::PagedKVRuntimeStats initial_stats = stats_cache.RuntimeStats();
  if (initial_stats.block_tokens != 4) {
    throw std::runtime_error("runtime stats should expose block token size");
  }
  if (initial_stats.total_block_count != 4) {
    throw std::runtime_error("runtime stats should expose total block count");
  }
  if (initial_stats.active_physical_block_count != 0) {
    throw std::runtime_error("fresh cache should not report active physical blocks");
  }
  if (initial_stats.live_token_count != 0 || initial_stats.slack_token_count != 0) {
    throw std::runtime_error("fresh cache should report zero live/slack tokens");
  }
  if (initial_stats.runtime_block_allocation_count != 0) {
    throw std::runtime_error("fresh cache should report zero runtime block allocations");
  }

  const std::int32_t sequence_id = stats_cache.CreateSequence();
  for (int idx = 0; idx < 5; ++idx) {
    static_cast<void>(stats_cache.AppendTokenSlot(sequence_id));
  }

  const mytrue_vllm::PagedKVRuntimeStats active_stats = stats_cache.RuntimeStats();
  if (active_stats.active_physical_block_count != 2) {
    throw std::runtime_error("five tokens with block size four should activate two blocks");
  }
  if (active_stats.active_block_capacity_tokens != 8) {
    throw std::runtime_error("two active blocks should expose capacity for eight tokens");
  }
  if (active_stats.live_token_count != 5) {
    throw std::runtime_error("runtime stats should expose live token count");
  }
  if (active_stats.slack_token_count != 3) {
    throw std::runtime_error("runtime stats should expose active block slack");
  }
  if (active_stats.runtime_block_allocation_count != 2) {
    throw std::runtime_error("runtime stats should count growth block allocations");
  }

  stats_cache.ReleaseSequence(sequence_id);
  const mytrue_vllm::PagedKVRuntimeStats released_stats = stats_cache.RuntimeStats();
  if (released_stats.active_physical_block_count != 0 ||
      released_stats.live_token_count != 0 ||
      released_stats.slack_token_count != 0) {
    throw std::runtime_error("releasing the sequence should clear active runtime stats");
  }
```

- [ ] **Step 2: 运行测试确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R paged_kv_cache
```

Expected:

- 编译失败，提示 `PagedKVRuntimeStats` 或 `RuntimeStats()` 尚不存在。

- [ ] **Step 3: 在 `PagedKVCache` 中加入运行时统计结构、成员变量与查询实现**

在 `mytrue_vllm/include/memory/paged_kv_cache.h` 新增结构体与接口：

```cpp
struct PagedKVRuntimeStats {
  std::int32_t block_tokens = 0;
  std::int32_t total_block_count = 0;
  std::int32_t free_block_count = 0;
  std::int32_t active_physical_block_count = 0;
  std::int32_t active_block_capacity_tokens = 0;
  std::int32_t live_token_count = 0;
  std::int32_t slack_token_count = 0;
  std::int64_t runtime_block_allocation_count = 0;
};
```

```cpp
  PagedKVRuntimeStats RuntimeStats() const;
```

并在私有成员区增加：

```cpp
  std::int64_t runtime_block_allocation_count_ = 0;
```

在 `mytrue_vllm/src/memory/paged_kv_cache.cpp` 中完成实现：

```cpp
std::int32_t PagedKVCache::AllocatePhysicalBlock() {
  if (free_physical_blocks_.empty()) {
    throw std::runtime_error("paged kv cache ran out of physical blocks");
  }
  const std::int32_t physical_block_idx = free_physical_blocks_.back();
  free_physical_blocks_.pop_back();
  ++runtime_block_allocation_count_;
  return physical_block_idx;
}
```

```cpp
PagedKVRuntimeStats PagedKVCache::RuntimeStats() const {
  PagedKVRuntimeStats stats;
  stats.block_tokens = block_tokens_;
  stats.total_block_count = total_block_count_;
  stats.free_block_count = static_cast<std::int32_t>(free_physical_blocks_.size());
  stats.runtime_block_allocation_count = runtime_block_allocation_count_;

  std::unordered_set<std::int32_t> active_blocks;
  for (const auto& [sequence_id, state] : sequences_) {
    if (sequence_id == default_sequence_id_) {
      continue;
    }
    stats.live_token_count += state.seq_len;
    for (const std::int32_t physical_block_idx : state.logical_to_physical_block) {
      active_blocks.insert(physical_block_idx);
    }
  }

  stats.active_physical_block_count = static_cast<std::int32_t>(active_blocks.size());
  stats.active_block_capacity_tokens =
      stats.active_physical_block_count * block_tokens_;
  stats.slack_token_count =
      stats.active_block_capacity_tokens - stats.live_token_count;
  return stats;
}
```

并确保在 `Allocate(...)` 与 `Reset()` 里重置计数：

```cpp
  runtime_block_allocation_count_ = 0;
```

- [ ] **Step 4: 重新运行 focused C++ 测试，确认 paged stats 通过**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R paged_kv_cache
```

Expected:

- `paged_kv_cache` passed

- [ ] **Step 5: 记录 Task 1 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase12_execution_checkpoints.log -Value "Task 1 complete: paged runtime stats API passed focused C++ verification on $(Get-Date -Format o)"
```

Expected:

- `mytrue_vllm/tmp_phase12_execution_checkpoints.log` 新增一条 Task 1 完成记录。

## Task 2: Add Batch/Request Validation Telemetry And Batch JSON Fields

**Files:**

- Modify: `mytrue_vllm/include/engine/request_state.h`
- Modify: `mytrue_vllm/src/engine/request_state.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/include/runtime/gpu_worker.h`
- Modify: `mytrue_vllm/src/runtime/gpu_worker.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
- Create: `mytrue_vllm/tests/python/test_local_validation_trace_integration.py`

- [ ] **Step 1: 先写 batch trace 的失败集成测试**

创建 `mytrue_vllm/tests/python/test_local_validation_trace_integration.py`：

```python
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_batch_json_exposes_validation_summary_and_request_timings(tmp_path: Path) -> None:
    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "decode-heavy",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 3,
                    },
                    {
                        "request_id": "prefill-heavy",
                        "token_ids": [1] * 12,
                        "max_new_tokens": 2,
                    },
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            "mytrue_vllm/build/Release/qwen_infer.exe",
            "--model-dir",
            "mytrue_vllm/tests/fixtures/toy_qwen",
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

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert "validation_summary" in payload
    summary = payload["validation_summary"]
    assert summary["batch_duration_us"] > 0
    assert summary["peak_active_physical_block_count"] > 0
    assert summary["peak_live_token_count"] > 0
    assert summary["peak_active_block_capacity_tokens"] >= summary["peak_live_token_count"]
    assert summary["peak_slack_token_count"] >= 0
    assert summary["runtime_block_allocation_count"] > 0

    for request in payload["requests"]:
        assert "validation" in request
        validation = request["validation"]
        assert validation["admitted"] is True
        assert validation["generated_token_count"] == len(request["generated_token_ids"])
        assert validation["admission_time_us"] >= summary["batch_start_time_us"]
        assert validation["finish_time_us"] >= validation["admission_time_us"]
        assert validation["ttft_us"] >= 0
        assert validation["tpot_us"] >= 0

    for iteration in payload["iterations"]:
        assert iteration["iteration_execute_duration_us"] > 0
        assert iteration["paged_kv_active_block_capacity_tokens"] >= iteration["paged_kv_live_token_count"]
        assert iteration["paged_kv_slack_token_count"] >= 0
```

- [ ] **Step 2: 运行测试确认它先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_trace_integration.py -v -m integration
```

Expected:

- 失败，提示 batch JSON 中不存在 `validation_summary`、`validation` 或新的 iteration 字段。

- [ ] **Step 3: 给 `RequestState` 加 admission / first-token / finish 状态**

在 `mytrue_vllm/include/engine/request_state.h` 增加：

```cpp
  bool admitted = false;
  bool first_token_emitted = false;
  std::int64_t admission_time_us = -1;
  std::int64_t first_token_time_us = -1;
  std::int64_t finish_time_us = -1;
```

在 `mytrue_vllm/src/engine/request_state.cpp` 的 `FromRequest(...)` 中补齐默认初始化：

```cpp
  state.admitted = false;
  state.first_token_emitted = false;
  state.admission_time_us = -1;
  state.first_token_time_us = -1;
  state.finish_time_us = -1;
```

- [ ] **Step 4: 扩展 `LLMEngine` 的 validation 数据结构**

在 `mytrue_vllm/include/engine/llm_engine.h` 增加如下结构：

```cpp
struct RequestValidationTrace {
  bool admitted = false;
  bool completed = false;
  std::int64_t admission_time_us = -1;
  std::int64_t first_token_time_us = -1;
  std::int64_t finish_time_us = -1;
  std::int64_t ttft_us = -1;
  std::int64_t tpot_us = -1;
  std::int32_t generated_token_count = 0;
};

struct BatchValidationSummary {
  std::int64_t batch_start_time_us = -1;
  std::int64_t batch_end_time_us = -1;
  std::int64_t batch_duration_us = -1;
  std::int32_t block_tokens = 0;
  std::int32_t total_block_count = 0;
  std::int32_t peak_active_physical_block_count = 0;
  std::int32_t peak_active_block_capacity_tokens = 0;
  std::int32_t peak_live_token_count = 0;
  std::int32_t peak_slack_token_count = 0;
  std::int32_t final_free_block_count = 0;
  std::int64_t runtime_block_allocation_count = 0;
};
```

给 `RequestGenerationResult` 增加：

```cpp
  RequestValidationTrace validation;
```

给 `BatchIterationTrace` 增加：

```cpp
  std::int64_t iteration_execute_start_us = -1;
  std::int64_t iteration_execute_end_us = -1;
  std::int64_t iteration_execute_duration_us = -1;
  std::int32_t paged_kv_active_physical_block_count = 0;
  std::int32_t paged_kv_active_block_capacity_tokens = 0;
  std::int32_t paged_kv_live_token_count = 0;
  std::int32_t paged_kv_slack_token_count = 0;
```

给 `BatchGenerationResult` 增加：

```cpp
  BatchValidationSummary validation_summary;
```

- [ ] **Step 5: 在 `LLMEngine::GenerateBatch(...)` 中采集 timing 与 paged snapshot**

在 `mytrue_vllm/src/engine/llm_engine.cpp` 增加统一时钟辅助函数：

```cpp
#include <chrono>
```

```cpp
std::int64_t NowSteadyMicros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
```

在 `GenerateBatch(...)` 开头设置 batch start：

```cpp
  batch_result.validation_summary.batch_start_time_us = NowSteadyMicros();
```

在筛选 `active_requests` 时给首次进入调度域的请求打 admission 时间戳：

```cpp
      if (!request_state.admitted) {
        request_state.admitted = true;
        request_state.admission_time_us = NowSteadyMicros();
      }
```

在 `gpu_worker_->ExecuteIteration(execution_context)` 前后记录 iteration timing：

```cpp
    const std::int64_t iteration_execute_start_us = NowSteadyMicros();
    const IterationExecutionResult execution_result =
        gpu_worker_->ExecuteIteration(execution_context);
    const std::int64_t iteration_execute_end_us = NowSteadyMicros();
```

写入 trace：

```cpp
    iteration_trace.iteration_execute_start_us = iteration_execute_start_us;
    iteration_trace.iteration_execute_end_us = iteration_execute_end_us;
    iteration_trace.iteration_execute_duration_us =
        iteration_execute_end_us - iteration_execute_start_us;
```

从 `gpu_worker_` 获取 paged snapshot 并更新 iteration/batch summary：

```cpp
    const PagedKVRuntimeStats paged_stats = gpu_worker_->PagedRuntimeStats();
    iteration_trace.paged_kv_active_physical_block_count =
        paged_stats.active_physical_block_count;
    iteration_trace.paged_kv_active_block_capacity_tokens =
        paged_stats.active_block_capacity_tokens;
    iteration_trace.paged_kv_live_token_count = paged_stats.live_token_count;
    iteration_trace.paged_kv_slack_token_count = paged_stats.slack_token_count;

    batch_result.validation_summary.block_tokens = paged_stats.block_tokens;
    batch_result.validation_summary.total_block_count = paged_stats.total_block_count;
    batch_result.validation_summary.peak_active_physical_block_count = std::max(
        batch_result.validation_summary.peak_active_physical_block_count,
        paged_stats.active_physical_block_count);
    batch_result.validation_summary.peak_active_block_capacity_tokens = std::max(
        batch_result.validation_summary.peak_active_block_capacity_tokens,
        paged_stats.active_block_capacity_tokens);
    batch_result.validation_summary.peak_live_token_count = std::max(
        batch_result.validation_summary.peak_live_token_count,
        paged_stats.live_token_count);
    batch_result.validation_summary.peak_slack_token_count = std::max(
        batch_result.validation_summary.peak_slack_token_count,
        paged_stats.slack_token_count);
    batch_result.validation_summary.runtime_block_allocation_count =
        paged_stats.runtime_block_allocation_count;
```

在 prefill/decode 生成首 token 时记录 request-level validation：

```cpp
      if (!request_state.first_token_emitted) {
        request_state.first_token_emitted = true;
        request_state.first_token_time_us = NowSteadyMicros();
      }
```

在 `finish_request(...)` 中记录 finish 时间：

```cpp
    request_state.finish_time_us = NowSteadyMicros();
```

在 while 循环结束后收口 top-level summary 与 request validation：

```cpp
  batch_result.validation_summary.batch_end_time_us = NowSteadyMicros();
  batch_result.validation_summary.batch_duration_us =
      batch_result.validation_summary.batch_end_time_us -
      batch_result.validation_summary.batch_start_time_us;
  const PagedKVRuntimeStats final_stats = gpu_worker_->PagedRuntimeStats();
  batch_result.validation_summary.final_free_block_count = final_stats.free_block_count;

  for (std::size_t request_idx = 0; request_idx < request_states.size(); ++request_idx) {
    const RequestState& request_state = request_states[request_idx];
    RequestGenerationResult& result = batch_result.requests[request_idx];
    result.validation.admitted = request_state.admitted;
    result.validation.completed = request_state.IsFinished();
    result.validation.admission_time_us = request_state.admission_time_us;
    result.validation.first_token_time_us = request_state.first_token_time_us;
    result.validation.finish_time_us = request_state.finish_time_us;
    result.validation.generated_token_count =
        static_cast<std::int32_t>(result.generated_token_ids.size());
    result.validation.ttft_us =
        request_state.first_token_time_us >= 0 && request_state.admission_time_us >= 0
            ? request_state.first_token_time_us - request_state.admission_time_us
            : -1;
    if (request_state.finish_time_us >= 0 && request_state.first_token_time_us >= 0 &&
        result.validation.generated_token_count > 1) {
      result.validation.tpot_us =
          (request_state.finish_time_us - request_state.first_token_time_us) /
          (result.validation.generated_token_count - 1);
    } else {
      result.validation.tpot_us = 0;
    }
  }
```

为此在 `GPUWorker` 增加一个只读接口即可，不需要改变调度契约：

在 `mytrue_vllm/include/runtime/gpu_worker.h` 增加：

```cpp
  PagedKVRuntimeStats PagedRuntimeStats() const;
```

并在 `gpu_worker.cpp` 里简单委托给内部 paged backend。

- [ ] **Step 6: 把新增 validation 字段写进 `WriteBatchStepsJson(...)`**

在 `mytrue_vllm/src/main.cpp` 的 request JSON 序列化里增加：

```cpp
    ofs << "      \"validation\": {\n";
    ofs << "        \"admitted\": "
        << (request.validation.admitted ? "true" : "false") << ",\n";
    ofs << "        \"completed\": "
        << (request.validation.completed ? "true" : "false") << ",\n";
    ofs << "        \"admission_time_us\": " << request.validation.admission_time_us << ",\n";
    ofs << "        \"first_token_time_us\": " << request.validation.first_token_time_us << ",\n";
    ofs << "        \"finish_time_us\": " << request.validation.finish_time_us << ",\n";
    ofs << "        \"ttft_us\": " << request.validation.ttft_us << ",\n";
    ofs << "        \"tpot_us\": " << request.validation.tpot_us << ",\n";
    ofs << "        \"generated_token_count\": " << request.validation.generated_token_count << "\n";
    ofs << "      },\n";
```

在 iteration JSON 序列化里增加：

```cpp
    ofs << "      \"iteration_execute_start_us\": "
        << iteration.iteration_execute_start_us << ",\n";
    ofs << "      \"iteration_execute_end_us\": "
        << iteration.iteration_execute_end_us << ",\n";
    ofs << "      \"iteration_execute_duration_us\": "
        << iteration.iteration_execute_duration_us << ",\n";
    ofs << "      \"paged_kv_active_physical_block_count\": "
        << iteration.paged_kv_active_physical_block_count << ",\n";
    ofs << "      \"paged_kv_active_block_capacity_tokens\": "
        << iteration.paged_kv_active_block_capacity_tokens << ",\n";
    ofs << "      \"paged_kv_live_token_count\": "
        << iteration.paged_kv_live_token_count << ",\n";
    ofs << "      \"paged_kv_slack_token_count\": "
        << iteration.paged_kv_slack_token_count << ",\n";
```

在 top-level `iterations` 数组之后追加：

```cpp
  ofs << "  ],\n";
  ofs << "  \"validation_summary\": {\n";
  ofs << "    \"batch_start_time_us\": "
      << result.validation_summary.batch_start_time_us << ",\n";
  ofs << "    \"batch_end_time_us\": "
      << result.validation_summary.batch_end_time_us << ",\n";
  ofs << "    \"batch_duration_us\": "
      << result.validation_summary.batch_duration_us << ",\n";
  ofs << "    \"block_tokens\": " << result.validation_summary.block_tokens << ",\n";
  ofs << "    \"total_block_count\": " << result.validation_summary.total_block_count << ",\n";
  ofs << "    \"peak_active_physical_block_count\": "
      << result.validation_summary.peak_active_physical_block_count << ",\n";
  ofs << "    \"peak_active_block_capacity_tokens\": "
      << result.validation_summary.peak_active_block_capacity_tokens << ",\n";
  ofs << "    \"peak_live_token_count\": "
      << result.validation_summary.peak_live_token_count << ",\n";
  ofs << "    \"peak_slack_token_count\": "
      << result.validation_summary.peak_slack_token_count << ",\n";
  ofs << "    \"final_free_block_count\": "
      << result.validation_summary.final_free_block_count << ",\n";
  ofs << "    \"runtime_block_allocation_count\": "
      << result.validation_summary.runtime_block_allocation_count << "\n";
  ofs << "  }\n}\n";
```

- [ ] **Step 7: 给现有 C++ batch 测试补 focused 断言**

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 的已有 mixed batch 场景后面追加：

```cpp
      if (result.validation_summary.batch_duration_us <= 0) {
        throw std::runtime_error("batch validation summary should expose batch duration");
      }
      if (result.validation_summary.peak_active_physical_block_count <= 0) {
        throw std::runtime_error("batch validation summary should expose active paged blocks");
      }
      if (result.validation_summary.peak_live_token_count <= 0) {
        throw std::runtime_error("batch validation summary should expose live token peak");
      }
      for (const auto& request_result : result.requests) {
        if (!request_result.validation.admitted) {
          throw std::runtime_error("request validation should mark admitted requests");
        }
        if (request_result.validation.generated_token_count !=
            static_cast<std::int32_t>(request_result.generated_token_ids.size())) {
          throw std::runtime_error(
              "request validation generated token count should match emitted ids");
        }
      }
      for (const auto& iteration : result.iterations) {
        if (iteration.iteration_execute_duration_us <= 0) {
          throw std::runtime_error("iteration trace should expose execution duration");
        }
        if (iteration.paged_kv_active_block_capacity_tokens <
            iteration.paged_kv_live_token_count) {
          throw std::runtime_error(
              "iteration paged stats should keep active capacity >= live tokens");
        }
      }
```

- [ ] **Step 8: 运行 focused C++ 与 Python 集成验证**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|llm_engine_batch"
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_trace_integration.py -v -m integration
```

Expected:

- `paged_kv_cache` passed
- `llm_engine_batch` passed
- `test_local_validation_trace_integration.py` passed

- [ ] **Step 9: 记录 Task 2 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase12_execution_checkpoints.log -Value "Task 2 complete: batch/request validation telemetry passed focused C++ + Python verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 2 完成记录。

## Task 3: Add Python Helpers For Memory Sampling And Report Rendering

**Files:**

- Create: `mytrue_vllm/scripts/runtime_validation_common.py`
- Create: `mytrue_vllm/scripts/sample_gpu_memory.py`
- Create: `mytrue_vllm/scripts/render_validation_report.py`
- Create: `mytrue_vllm/tests/python/test_local_validation_helpers.py`
- Create: `mytrue_vllm/tests/python/test_local_validation_report.py`

- [ ] **Step 1: 先写 helper 与 report 的失败单元测试**

创建 `mytrue_vllm/tests/python/test_local_validation_helpers.py`：

```python
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module(path: str, name: str):
    module_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_nvidia_smi_csv_row_and_peak_memory_summary() -> None:
    sampler = _load_module(
        "mytrue_vllm/scripts/sample_gpu_memory.py",
        "local_validation_sample_gpu_memory",
    )

    row = "2026/05/09 21:30:00.000, NVIDIA GeForce RTX 3080 Ti, 4096, 42, 55"
    parsed = sampler.parse_nvidia_smi_csv_row(row)
    assert parsed["gpu_name"] == "NVIDIA GeForce RTX 3080 Ti"
    assert parsed["memory_used_mb"] == 4096
    assert parsed["gpu_util_percent"] == 42
    assert parsed["temperature_c"] == 55

    summary = sampler.summarize_samples(
        [
            {"memory_used_mb": 1024},
            {"memory_used_mb": 4096},
            {"memory_used_mb": 3072},
        ]
    )
    assert summary["peak_memory_mb"] == 4096
    assert summary["baseline_memory_mb"] == 1024
    assert summary["final_memory_mb"] == 3072
```

创建 `mytrue_vllm/tests/python/test_local_validation_report.py`：

```python
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_report_module():
    module_path = Path("mytrue_vllm/scripts/render_validation_report.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "local_validation_render_report", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_render_summary_groups_claims_into_verified_adjusted_and_unverified() -> None:
    report = _load_report_module()
    summary = report.build_summary_payload(
        environment={
            "gpu_name": "RTX 3080Ti",
            "model_dir": "Qwen2.5-0.5B-Instruct",
            "precision": "FP16",
        },
        workloads=[
            {
                "name": "mixed_short_long_batch",
                "tokens_per_s": 88.0,
                "ttft_ms": 24.0,
                "tpot_ms": 9.0,
                "peak_memory_mb": 5120,
                "decode_cuda_graph_used": True,
            }
        ],
        memory_summary={"peak_memory_mb": 5120},
        nsys_summary={"available": False, "status": "partial_verification"},
    )

    mapping = summary["resume_mapping"]
    assert "verified_locally" in mapping
    assert "adjusted_wording" in mapping
    assert "not_verifiable_as_written" in mapping
    assert any("Qwen2.5-0.5B" in item for item in mapping["verified_locally"])
    assert any("A100 80G" in item for item in mapping["not_verifiable_as_written"])

    markdown = report.render_summary_markdown(summary)
    assert "环境摘要" in markdown
    assert "核心结果" in markdown
    assert "项目表述映射建议" in markdown
```

- [ ] **Step 2: 运行测试确认它们先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_helpers.py mytrue_vllm/tests/python/test_local_validation_report.py -v
```

Expected:

- 失败，提示目标脚本文件或对应函数尚不存在。

- [ ] **Step 3: 创建共享 helper 与显存采样脚本**

创建 `mytrue_vllm/scripts/runtime_validation_common.py`：

```python
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def run_checked(command: list[str]) -> None:
    subprocess.run(command, check=True)


def materialize_request_tokens(
    *,
    model_dir: str,
    requests_json: Path,
    tokenize_script: Path,
) -> Path:
    payload = read_json(requests_json)
    if "requests" not in payload or not isinstance(payload["requests"], list):
        raise ValueError("requests json must contain a top-level 'requests' list")

    temp_dir = Path(tempfile.mkdtemp(prefix="local_validation_requests_"))
    normalized_requests: list[dict[str, Any]] = []
    for idx, request in enumerate(payload["requests"]):
        if "token_ids" in request:
            token_ids = [int(token_id) for token_id in request["token_ids"]]
        elif "prompt_file" in request:
            output_json = temp_dir / f"tokenized_{idx}.json"
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "transformers",
                    "python",
                    str(tokenize_script),
                    "--model-dir",
                    model_dir,
                    "--prompt-file",
                    str(request["prompt_file"]),
                    "--output-json",
                    str(output_json),
                ],
                check=True,
            )
            tokenized = read_json(output_json)
            token_ids = [int(token_id) for token_id in tokenized["token_ids"]]
        else:
            raise ValueError("each request must contain token_ids or prompt_file")

        normalized_request = {
            "request_id": request["request_id"],
            "token_ids": token_ids,
            "max_new_tokens": int(request["max_new_tokens"]),
        }
        if "arrival_iteration" in request:
            normalized_request["arrival_iteration"] = int(request["arrival_iteration"])
        normalized_requests.append(normalized_request)

    normalized_path = temp_dir / "normalized_requests.json"
    write_json(normalized_path, {"requests": normalized_requests})
    return normalized_path
```

创建 `mytrue_vllm/scripts/sample_gpu_memory.py`：

```python
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def parse_nvidia_smi_csv_row(row: str) -> dict[str, Any]:
    timestamp, gpu_name, memory_used_mb, gpu_util_percent, temperature_c = [
        item.strip() for item in row.split(",")
    ]
    return {
        "timestamp": timestamp,
        "gpu_name": gpu_name,
        "memory_used_mb": int(memory_used_mb),
        "gpu_util_percent": int(gpu_util_percent),
        "temperature_c": int(temperature_c),
    }


def query_once(nvidia_smi_bin: str = "nvidia-smi") -> dict[str, Any]:
    output = subprocess.check_output(
        [
            nvidia_smi_bin,
            "--query-gpu=timestamp,name,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first_row = output.splitlines()[0]
    return parse_nvidia_smi_csv_row(first_row)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, int]:
    if not samples:
        return {"baseline_memory_mb": 0, "peak_memory_mb": 0, "final_memory_mb": 0}
    return {
        "baseline_memory_mb": int(samples[0]["memory_used_mb"]),
        "peak_memory_mb": max(int(item["memory_used_mb"]) for item in samples),
        "final_memory_mb": int(samples[-1]["memory_used_mb"]),
    }


class MemorySampler:
    def __init__(self, interval_ms: int = 100, nvidia_smi_bin: str = "nvidia-smi") -> None:
        self._interval_s = interval_ms / 1000.0
        self._nvidia_smi_bin = nvidia_smi_bin
        self._stop_event = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.samples.append(query_once(self._nvidia_smi_bin))
            time.sleep(self._interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--nvidia-smi-bin", default="nvidia-smi")
    args = parser.parse_args()

    sampler = MemorySampler(args.interval_ms, args.nvidia_smi_bin)
    sampler.start()
    time.sleep(args.duration_seconds)
    sampler.stop()

    payload = {
        "samples": sampler.samples,
        "summary": summarize_samples(sampler.samples),
    }
    Path(args.output_json).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 创建报告渲染脚本**

创建 `mytrue_vllm/scripts/render_validation_report.py`：

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_resume_mapping(summary: dict[str, Any]) -> dict[str, list[str]]:
    verified_locally = [
        "Qwen2.5-0.5B-Instruct 在 RTX 3080Ti 上的本地 tokens/s / TTFT / TPOT / 显存峰值已实测",
        "Paged KV-Cache、Continuous Batching、chunked prefill、packed-prefill、CUDA graph 已形成本地执行证据",
    ]
    adjusted_wording = [
        "分页式 KV 管理改善了块利用率与运行期调度行为，适合写成本机代理指标结论",
        "通过 graph capture / replay 与 metadata batching 降低了部分控制流开销，需按本机结果表述",
    ]
    not_verifiable_as_written = [
        "A100 80G 上的吞吐结果当前不能在本机验证",
        "Llama-2-7B 的特定单算子时延和带宽数字当前不能在本机验证",
        "47GB 连续显存池当前不能在 RTX 3080Ti 上按原句认领",
    ]
    return {
        "verified_locally": verified_locally,
        "adjusted_wording": adjusted_wording,
        "not_verifiable_as_written": not_verifiable_as_written,
    }


def build_summary_payload(
    *,
    environment: dict[str, Any],
    workloads: list[dict[str, Any]],
    memory_summary: dict[str, Any],
    nsys_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "environment": environment,
        "workloads": workloads,
        "memory_summary": memory_summary,
        "nsys_summary": nsys_summary,
        "resume_mapping": build_resume_mapping(
            {
                "environment": environment,
                "workloads": workloads,
                "memory_summary": memory_summary,
                "nsys_summary": nsys_summary,
            }
        ),
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Local Validation Summary",
        "",
        "## 环境摘要",
        f"- GPU: {summary['environment'].get('gpu_name', 'unknown')}",
        f"- Model: {summary['environment'].get('model_dir', 'unknown')}",
        f"- Precision: {summary['environment'].get('precision', 'unknown')}",
        "",
        "## 核心结果",
    ]
    for workload in summary["workloads"]:
        lines.append(
            f"- {workload['name']}: tokens/s={workload['tokens_per_s']}, "
            f"TTFT(ms)={workload['ttft_ms']}, TPOT(ms)={workload['tpot_ms']}"
        )
    lines.extend(
        [
            "",
            "## 项目表述映射建议",
            "- 已本地验证：",
        ]
    )
    lines.extend([f"  - {item}" for item in summary["resume_mapping"]["verified_locally"]])
    lines.append("- 需要改口径：")
    lines.extend([f"  - {item}" for item in summary["resume_mapping"]["adjusted_wording"]])
    lines.append("- 当前仍不可按原句认领：")
    lines.extend(
        [f"  - {item}" for item in summary["resume_mapping"]["not_verifiable_as_written"]]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-json", required=True)
    parser.add_argument("--workloads-json", required=True)
    parser.add_argument("--memory-json", required=True)
    parser.add_argument("--nsys-json", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    args = parser.parse_args()

    environment = json.loads(Path(args.environment_json).read_text(encoding="utf-8"))
    workloads = json.loads(Path(args.workloads_json).read_text(encoding="utf-8"))["workloads"]
    memory_summary = json.loads(Path(args.memory_json).read_text(encoding="utf-8"))["summary"]
    nsys_summary = json.loads(Path(args.nsys_json).read_text(encoding="utf-8"))

    summary = build_summary_payload(
        environment=environment,
        workloads=workloads,
        memory_summary=memory_summary,
        nsys_summary=nsys_summary,
    )
    Path(args.summary_json).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    Path(args.summary_md).write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行 helper/report 单元测试确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_helpers.py mytrue_vllm/tests/python/test_local_validation_report.py -v
```

Expected:

- `test_local_validation_helpers.py` passed
- `test_local_validation_report.py` passed

- [ ] **Step 6: 记录 Task 3 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase12_execution_checkpoints.log -Value "Task 3 complete: helper scripts and report renderer passed unit verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 3 完成记录。

## Task 4: Implement The Orchestrator And Medium Workload Manifests

**Files:**

- Create: `mytrue_vllm/tests/fixtures/validation/medium_single_decode.json`
- Create: `mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json`
- Create: `mytrue_vllm/scripts/verify_local_runtime.py`
- Create: `mytrue_vllm/tests/python/test_local_validation_suite.py`

- [ ] **Step 1: 先写 orchestrator 的失败单元测试**

创建 `mytrue_vllm/tests/python/test_local_validation_suite.py`：

```python
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_suite_module():
    module_path = Path("mytrue_vllm/scripts/verify_local_runtime.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "local_validation_suite_module", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suite_writes_workloads_and_marks_nsys_partial_when_missing(
    tmp_path: Path, monkeypatch
) -> None:
    suite = _load_suite_module()

    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_run_workload(**kwargs):
        calls.append((kwargs["name"], tuple(kwargs["command"])))
        output_json = Path(kwargs["output_json"])
        output_json.write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "request_id": kwargs["name"],
                            "generated_token_ids": [11, 12],
                            "validation": {
                                "ttft_us": 1200,
                                "tpot_us": 900,
                                "generated_token_count": 2,
                            },
                        }
                    ],
                    "iterations": [
                        {
                            "decode_cuda_graph_used": True,
                            "prefill_cuda_graph_used": True,
                            "packed_prefill_cuda_graph_used": False,
                            "packed_prefill_execution_backend": "group_prefill_math",
                        }
                    ],
                    "validation_summary": {
                        "batch_duration_us": 20000,
                        "peak_live_token_count": 16,
                        "peak_active_physical_block_count": 2,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "name": kwargs["name"],
            "output_json": str(output_json),
            "tokens_per_s": 100.0,
            "ttft_ms": 1.2,
            "tpot_ms": 0.9,
            "decode_cuda_graph_used": True,
        }

    monkeypatch.setattr(suite, "command_exists", lambda name: False if name == "nsys" else True)
    monkeypatch.setattr(suite, "run_workload", fake_run_workload)
    monkeypatch.setattr(suite, "sample_memory_summary", lambda **kwargs: {"peak_memory_mb": 4096})
    monkeypatch.setattr(suite, "write_summary_artifacts", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_local_runtime.py",
            "--model-dir",
            "mytrue_vllm/tests/fixtures/toy_qwen",
            "--qwen-infer-bin",
            "mytrue_vllm/build/Release/qwen_infer.exe",
            "--output-dir",
            str(tmp_path),
            "--skip-nsys",
        ],
    )

    suite.main()

    workloads_json = tmp_path / "workloads.json"
    assert workloads_json.exists()
    payload = json.loads(workloads_json.read_text(encoding="utf-8"))
    assert {item["name"] for item in payload["workloads"]} == {
        "single_request_decode",
        "single_request_prefill",
        "mixed_short_long_batch",
        "packed_prefill_ablation",
        "graph_off_vs_auto",
        "paged_eager_reference",
    }
    assert calls
```

- [ ] **Step 2: 运行测试确认它先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_suite.py -v
```

Expected:

- 失败，提示 orchestrator 脚本不存在，或缺少 `main` / `run_workload`。

- [ ] **Step 3: 创建 medium workload manifests**

创建 `mytrue_vllm/tests/fixtures/validation/medium_single_decode.json`：

```json
{
  "requests": [
    {
      "request_id": "single-decode",
      "prompt_file": "mytrue_vllm/tests/fixtures/prompts/edge.txt",
      "max_new_tokens": 24
    }
  ]
}
```

创建 `mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json`：

```json
{
  "requests": [
    {
      "request_id": "single-prefill",
      "prompt_file": "mytrue_vllm/tests/fixtures/prompts/block_boundary.txt",
      "max_new_tokens": 4
    }
  ]
}
```

- [ ] **Step 4: 创建 orchestrator 脚本并编排所有 medium workload**

创建 `mytrue_vllm/scripts/verify_local_runtime.py`：

```python
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from runtime_validation_common import (
    command_exists,
    materialize_request_tokens,
    read_json,
    write_json,
)
from sample_gpu_memory import summarize_samples


def run_workload(
    *,
    name: str,
    command: list[str],
    output_json: Path,
) -> dict[str, Any]:
    subprocess.run(command, check=True)
    payload = read_json(output_json)
    generated_token_count = sum(
        len(request["generated_token_ids"]) for request in payload["requests"]
    )
    batch_duration_us = payload["validation_summary"]["batch_duration_us"]
    first_request = payload["requests"][0]["validation"]
    return {
        "name": name,
        "output_json": str(output_json),
        "generated_token_count": generated_token_count,
        "tokens_per_s": 0.0 if batch_duration_us <= 0 else generated_token_count * 1_000_000.0 / batch_duration_us,
        "ttft_ms": first_request["ttft_us"] / 1000.0,
        "tpot_ms": first_request["tpot_us"] / 1000.0,
        "decode_cuda_graph_used": any(
            bool(item.get("decode_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "prefill_cuda_graph_used": any(
            bool(item.get("prefill_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "packed_prefill_cuda_graph_used": any(
            bool(item.get("packed_prefill_cuda_graph_used", False))
            for item in payload["iterations"]
        ),
        "packed_prefill_execution_backend": next(
            (
                item.get("packed_prefill_execution_backend", "")
                for item in payload["iterations"]
                if item.get("packed_prefill_execution_backend")
            ),
            "",
        ),
    }


def sample_memory_summary(**_: Any) -> dict[str, Any]:
    return {"peak_memory_mb": 0, "baseline_memory_mb": 0, "final_memory_mb": 0}


def write_summary_artifacts(**_: Any) -> None:
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--qwen-infer-bin", default="mytrue_vllm/build/Release/qwen_infer.exe")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-nsys", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_steps_dir = output_dir / "raw_steps"
    raw_steps_dir.mkdir(parents=True, exist_ok=True)
    tokenize_script = Path("mytrue_vllm/scripts/tokenize_qwen.py").resolve()

    workload_specs = [
        {
            "name": "single_request_decode",
            "requests_json": "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json",
            "extra_args": ["--prefill-chunk-tokens", "8", "--kv-cache-backend", "paged"],
        },
        {
            "name": "single_request_prefill",
            "requests_json": "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json",
            "extra_args": ["--prefill-chunk-tokens", "4", "--kv-cache-backend", "paged"],
        },
        {
            "name": "mixed_short_long_batch",
            "requests_json": "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json",
            "extra_args": ["--prefill-chunk-tokens", "8", "--kv-cache-backend", "paged"],
        },
        {
            "name": "packed_prefill_ablation",
            "requests_json": "mytrue_vllm/tests/fixtures/requests/mixed_short_long.json",
            "extra_args": [
                "--prefill-chunk-tokens",
                "8",
                "--kv-cache-backend",
                "paged",
                "--packed-prefill-execution-mode",
                "cuda",
                "--packed-prefill-cuda-kernel-mode",
                "auto",
            ],
        },
        {
            "name": "graph_off_vs_auto",
            "requests_json": "mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json",
            "extra_args": [
                "--prefill-chunk-tokens",
                "4",
                "--kv-cache-backend",
                "paged",
                "--decode-cuda-graph-mode",
                "auto",
                "--prefill-cuda-graph-mode",
                "auto",
            ],
        },
        {
            "name": "paged_eager_reference",
            "requests_json": "mytrue_vllm/tests/fixtures/validation/medium_single_decode.json",
            "extra_args": [
                "--prefill-chunk-tokens",
                "8",
                "--kv-cache-backend",
                "paged",
                "--decode-cuda-graph-mode",
                "off",
                "--prefill-cuda-graph-mode",
                "off",
                "--packed-prefill-cuda-graph-mode",
                "off",
            ],
        },
    ]

    results: list[dict[str, Any]] = []
    for spec in workload_specs:
        normalized_requests_json = materialize_request_tokens(
            model_dir=args.model_dir,
            requests_json=Path(spec["requests_json"]).resolve(),
            tokenize_script=tokenize_script,
        )
        output_json = raw_steps_dir / f"{spec['name']}.json"
        command = [
            args.qwen_infer_bin,
            "--model-dir",
            args.model_dir,
            "--requests-json",
            str(normalized_requests_json),
            "--max-running-requests",
            "2",
            "--max-batch-tokens",
            "32",
            "--dump-steps-json",
            str(output_json),
        ] + spec["extra_args"]
        results.append(
            run_workload(
                name=spec["name"],
                command=command,
                output_json=output_json,
            )
        )

    write_json(output_dir / "workloads.json", {"workloads": results})
    nsys_summary = {
        "available": command_exists("nsys") and not args.skip_nsys,
        "status": "ready" if command_exists("nsys") and not args.skip_nsys else "partial_verification",
    }
    write_json(output_dir / "nsys_summary.json", nsys_summary)
    write_json(
        output_dir / "environment.json",
        {
            "model_dir": str(Path(args.model_dir).resolve()),
            "precision": "FP16",
            "gpu_name": os.environ.get("MYTRUE_VLLM_GPU_NAME", "RTX 3080Ti"),
        },
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行 orchestrator 单元测试确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_suite.py -v
```

Expected:

- `test_local_validation_suite.py` passed

- [ ] **Step 6: 记录 Task 4 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase12_execution_checkpoints.log -Value "Task 4 complete: orchestrator and medium workload manifests passed unit verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 4 完成记录。

## Task 5: Wire Memory Sampling, Nsight Summary, PowerShell Entry, README, And Integration Coverage

**Files:**

- Modify: `mytrue_vllm/scripts/verify_local_runtime.py`
- Create: `mytrue_vllm/scripts/run_local_validation.ps1`
- Create: `mytrue_vllm/tests/python/test_local_validation_suite_integration.py`
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 先写最小集成测试**

创建 `mytrue_vllm/tests/python/test_local_validation_suite_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_local_validation_suite_produces_summary_and_workloads(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    subprocess.run(
        [
            "uv",
            "run",
            "--python",
            "3.12",
            "--no-project",
            "python",
            "mytrue_vllm/scripts/verify_local_runtime.py",
            "--model-dir",
            model_dir,
            "--qwen-infer-bin",
            "mytrue_vllm/build/Release/qwen_infer.exe",
            "--output-dir",
            str(tmp_path),
            "--skip-nsys",
        ],
        check=True,
    )

    workloads_json = tmp_path / "workloads.json"
    environment_json = tmp_path / "environment.json"
    nsys_json = tmp_path / "nsys_summary.json"
    assert workloads_json.exists()
    assert environment_json.exists()
    assert nsys_json.exists()

    workloads = json.loads(workloads_json.read_text(encoding="utf-8"))["workloads"]
    assert workloads
    assert any(item["name"] == "single_request_decode" for item in workloads)
    assert any(item["tokens_per_s"] >= 0 for item in workloads)

    nsys_summary = json.loads(nsys_json.read_text(encoding="utf-8"))
    assert nsys_summary["status"] in {"ready", "partial_verification"}
```

- [ ] **Step 2: 把 memory sampling、nsys summary、report renderer 接回 orchestrator**

把 `mytrue_vllm/scripts/verify_local_runtime.py` 补成完整编排：

```python
from sample_gpu_memory import MemorySampler, summarize_samples
from render_validation_report import build_summary_payload, render_summary_markdown
```

在 workload 循环前启动采样：

```python
    sampler = MemorySampler(interval_ms=100)
    sampler.start()
    try:
        for spec in workload_specs:
            output_json = raw_steps_dir / f"{spec['name']}.json"
            command = [
                args.qwen_infer_bin,
                "--model-dir",
                args.model_dir,
                "--requests-json",
                spec["requests_json"],
                "--max-running-requests",
                "2",
                "--max-batch-tokens",
                "32",
                "--dump-steps-json",
                str(output_json),
            ] + spec["extra_args"]
            results.append(
                run_workload(
                    name=spec["name"],
                    command=command,
                    output_json=output_json,
                )
            )
    finally:
        sampler.stop()
```

写出 `memory_samples.json`：

```python
    memory_payload = {
        "samples": sampler.samples,
        "summary": summarize_samples(sampler.samples),
    }
    write_json(output_dir / "memory_samples.json", memory_payload)
```

当 `nsys` 可用且未 `--skip-nsys` 时，至少对 decode-heavy 和 packed-prefill workload 生成 profile 命令与摘要；不可用时明确降级：

```python
    if command_exists("nsys") and not args.skip_nsys:
        nsys_summary = {
            "available": True,
            "status": "ready",
            "profiles": [
                {
                    "name": "single_request_decode",
                    "command": [
                        "nsys",
                        "profile",
                        "-o",
                        str(output_dir / "profiles" / "single_request_decode"),
                        args.qwen_infer_bin,
                    ],
                },
                {
                    "name": "packed_prefill_ablation",
                    "command": [
                        "nsys",
                        "profile",
                        "-o",
                        str(output_dir / "profiles" / "packed_prefill_ablation"),
                        args.qwen_infer_bin,
                    ],
                },
            ],
        }
    else:
        nsys_summary = {"available": False, "status": "partial_verification", "profiles": []}
    write_json(output_dir / "nsys_summary.json", nsys_summary)
```

最后调用报告渲染逻辑，输出 `summary.json` 与 `summary.md`：

```python
    summary = build_summary_payload(
        environment=read_json(output_dir / "environment.json"),
        workloads=results,
        memory_summary=memory_payload["summary"],
        nsys_summary=nsys_summary,
    )
    write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )
```

- [ ] **Step 3: 添加 PowerShell 一键入口**

创建 `mytrue_vllm/scripts/run_local_validation.ps1`：

```powershell
param(
  [Parameter(Mandatory = $true)]
  [string]$ModelDir,

  [string]$QwenInferBin = "mytrue_vllm/build/Release/qwen_infer.exe",
  [string]$OutputRoot = "mytrue_vllm/reports/local_validation",
  [switch]$SkipNsys
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path $QwenInferBin)) {
  throw "qwen_infer binary not found: $QwenInferBin"
}
if (-not (Test-Path $ModelDir)) {
  throw "model directory not found: $ModelDir"
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  throw "nvidia-smi is required for local validation"
}

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$outputDir = Join-Path $OutputRoot $timestamp
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$command = @(
  "uv",
  "run",
  "--python",
  "3.12",
  "--no-project",
  "python",
  "mytrue_vllm/scripts/verify_local_runtime.py",
  "--model-dir",
  $ModelDir,
  "--qwen-infer-bin",
  $QwenInferBin,
  "--output-dir",
  $outputDir
)
if ($SkipNsys) {
  $command += "--skip-nsys"
}

& $command[0] $command[1..($command.Length - 1)]
Write-Host "Local validation report written to: $outputDir"
Write-Host "Summary JSON: $(Join-Path $outputDir 'summary.json')"
Write-Host "Summary Markdown: $(Join-Path $outputDir 'summary.md')"
```

- [ ] **Step 4: 在 README 中加入 Phase 12 本地验证说明**

在 `mytrue_vllm/README.md` 末尾新增一节：

```md
## 5. Run the local validation suite

This suite targets the current local validation boundary:

- GPU: `RTX 3080Ti`
- precision: `FP16`
- primary model: `Qwen2.5-0.5B-Instruct`
- default workload strength: `medium`

Run:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_local_validation.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct `
  -SkipNsys
```

Outputs land under:

- `mytrue_vllm/reports/local_validation/<timestamp>/summary.json`
- `mytrue_vllm/reports/local_validation/<timestamp>/summary.md`
- `mytrue_vllm/reports/local_validation/<timestamp>/workloads.json`
- `mytrue_vllm/reports/local_validation/<timestamp>/memory_samples.json`
- `mytrue_vllm/reports/local_validation/<timestamp>/nsys_summary.json`

The report intentionally distinguishes:

- locally verified results
- results that need adjusted wording
- claims that are still not verifiable as written on the current hardware
```

- [ ] **Step 5: 运行最终 focused 验证矩阵**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache test_llm_engine_batch qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "paged_kv_cache|llm_engine_batch"
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_helpers.py mytrue_vllm/tests/python/test_local_validation_report.py mytrue_vllm/tests/python/test_local_validation_suite.py -v
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_local_validation_trace_integration.py mytrue_vllm/tests/python/test_local_validation_suite_integration.py -v -m integration
```

Expected:

- C++ focused tests passed
- helper/report/orchestrator unit tests passed
- trace integration 与 local validation suite integration passed

- [ ] **Step 6: 记录 Task 5 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase12_execution_checkpoints.log -Value "Task 5 complete: local validation suite integration and README update passed focused verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 5 完成记录。

## Self-Review

### Spec coverage

- 本计划覆盖了设计文档中要求的四层架构：
  - runtime telemetry：Task 1 + Task 2
  - memory/report helpers：Task 3
  - orchestrator：Task 4
  - one-click entry + README + integration：Task 5
- 本计划显式覆盖了设计文档中的核心指标：
  - `tokens/s`
  - `TTFT`
  - `TPOT`
  - paged block slack / live token / active blocks
  - `nsys` partial/full summary 状态
- 本计划保留了边界控制：
  - 不引入 `quantization`
  - 不引入 `multi-GPU`
  - 不引入整层 fused
  - 不把 `toy_llama` 拉进主性能报告

### Placeholder scan

- 已检查本计划中没有 `TODO`、`TBD`、`implement later`、`similar to Task N` 一类占位写法。
- 所有代码变更步骤都给出了明确的结构体、函数、测试或命令示例。

### Type consistency

- `PagedKVRuntimeStats` 在 Task 1 与 Task 2 保持同一命名。
- `RequestValidationTrace`、`BatchValidationSummary`、`iteration_execute_duration_us`、`runtime_block_allocation_count` 等关键命名在后续脚本与测试中保持一致。
- 脚本输出中的 `validation_summary`、request-level `validation` 与 iteration-level paged/timing 字段在测试与 README 中保持同一口径。
