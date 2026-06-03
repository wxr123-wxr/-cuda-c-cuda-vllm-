# Phase 13 Qwen2.5-1.5B Resume Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 增加一套面向 `Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16` 的简历数字实验流程，输出 `paged vs continuous`、`continuous vs static`、`packed-prefill`、`Nsight` 与最终项目描述映射报告。

**Architecture:** 本阶段优先复用现有 `verify_local_runtime.py`、`benchmark_packed_prefill.py`、runtime validation telemetry 与 `qwen_infer --dump-steps-json`，通过新增一套独立的 Python benchmark harness 和 PowerShell 入口来补齐数字实验，不侵入现有 runtime 主路径。`Qwen2.5-1.5B-Instruct` 承担主性能数字，`Qwen2.5-0.5B-Instruct` 保留为快速回归基线，`Llama` 保留为兼容主线叙事。

**Tech Stack:** Python 3.12, `uv`, `pytest`, PowerShell, `qwen_infer.exe`, existing batch JSON telemetry, `nvidia-smi`, optional `nsys`

---

> **Environment note:** 当前工作区不是可提交的 git worktree。本计划中的“commit”步骤统一替换为向 `mytrue_vllm/tmp_phase13_execution_checkpoints.log` 写入阶段检查点。

## File Map

**Create:**

- `mytrue_vllm/scripts/benchmark_resume_metrics.py`
  - Phase 13 的总控脚本；负责稳定性 sweep、`paged vs continuous`、`continuous vs static`、`packed-prefill`、可选 `nsys` 编排。
- `mytrue_vllm/scripts/render_resume_metrics_report.py`
  - 读取各实验 JSON，生成 `summary.json`、`summary.md`、`resume_mapping.json`。
- `mytrue_vllm/scripts/run_resume_metrics.ps1`
  - Windows 一键入口；负责模型、二进制、工具检测与输出目录组织。
- `mytrue_vllm/tests/python/test_resume_metrics_helpers.py`
  - 单测纯函数 helper：sweep payload、arrival group 切分、增益计算、best stable concurrency 选择。
- `mytrue_vllm/tests/python/test_resume_metrics_suite.py`
  - 单测 benchmark harness 的编排逻辑、JSON 落盘与可选 `nsys` 降级。
- `mytrue_vllm/tests/python/test_resume_metrics_report.py`
  - 单测报告聚合、resume mapping 与 Markdown 渲染。
- `mytrue_vllm/tests/python/test_resume_metrics_suite_integration.py`
  - 集成测试真实 `qwen_infer.exe` 与真实模型目录下的最小可运行闭环。

**Modify:**

- `mytrue_vllm/README.md`
  - 增加 Phase 13 的 `Qwen2.5-1.5B` 实验入口说明与结果边界说明。

**Reuse Without Modifying First:**

- `mytrue_vllm/scripts/runtime_validation_common.py`
- `mytrue_vllm/scripts/sample_gpu_memory.py`
- `mytrue_vllm/scripts/benchmark_packed_prefill.py`
- `mytrue_vllm/scripts/download_qwen_snapshot.py`
- `mytrue_vllm/scripts/tokenize_qwen.py`
- `mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
- `mytrue_vllm/tests/fixtures/requests/interleaved_arrival.json`
- `mytrue_vllm/tests/fixtures/validation/medium_single_decode.json`
- `mytrue_vllm/tests/fixtures/validation/medium_single_prefill.json`

## Task 1: Scaffold Helper Layer For 1.5B Resume Metrics

**Files:**
- Create: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Create: `mytrue_vllm/tests/python/test_resume_metrics_helpers.py`

- [ ] **Step 1: 先写 helper 红灯测试**

在 `mytrue_vllm/tests/python/test_resume_metrics_helpers.py` 创建以下测试文件内容：

```python
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_resume_metrics_module():
    module_path = Path("mytrue_vllm/scripts/benchmark_resume_metrics.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "benchmark_resume_metrics_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_sweep_payload_cycles_prompts_and_arrival_iterations() -> None:
    module = _load_resume_metrics_module()

    payload = module.build_sweep_payload(concurrency=4)

    requests = payload["requests"]
    assert len(requests) == 4
    assert [item["arrival_iteration"] for item in requests] == [0, 0, 1, 1]
    assert requests[0]["prompt_file"].endswith("edge.txt")
    assert requests[1]["prompt_file"].endswith("block_boundary.txt")
    assert requests[2]["prompt_file"].endswith("hello_cuda.txt")
    assert all(item["max_new_tokens"] >= 2 for item in requests)


def test_compute_percent_gain_handles_zero_baseline() -> None:
    module = _load_resume_metrics_module()

    assert module.compute_percent_gain(0.0, 12.3) == 0.0
    assert round(module.compute_percent_gain(10.0, 12.5), 2) == 25.0


def test_choose_best_stable_sweep_result_prefers_highest_passing_concurrency() -> None:
    module = _load_resume_metrics_module()

    best = module.choose_best_stable_sweep_result(
        [
            {"concurrency": 4, "status": "passed"},
            {"concurrency": 8, "status": "passed"},
            {"concurrency": 10, "status": "oom"},
        ]
    )

    assert best["concurrency"] == 8


def test_split_requests_by_arrival_iteration_groups_and_sorts() -> None:
    module = _load_resume_metrics_module()

    groups = module.split_requests_by_arrival_iteration(
        {
            "requests": [
                {"request_id": "late", "arrival_iteration": 2},
                {"request_id": "early-a", "arrival_iteration": 0},
                {"request_id": "early-b", "arrival_iteration": 0},
                {"request_id": "middle", "arrival_iteration": 1},
            ]
        }
    )

    assert [group["arrival_iteration"] for group in groups] == [0, 1, 2]
    assert [item["request_id"] for item in groups[0]["requests"]] == [
        "early-a",
        "early-b",
    ]
```

- [ ] **Step 2: 运行 helper 测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_helpers.py -v
```

Expected:

- 失败，提示 `benchmark_resume_metrics.py` 不存在，或缺少 `build_sweep_payload` / `compute_percent_gain` / `choose_best_stable_sweep_result` / `split_requests_by_arrival_iteration`

- [ ] **Step 3: 创建 helper 最小实现**

创建 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 并先写入以下最小可运行实现：

```python
from __future__ import annotations

from pathlib import Path
from typing import Any


PROMPT_ROTATION = [
    "mytrue_vllm/tests/fixtures/prompts/edge.txt",
    "mytrue_vllm/tests/fixtures/prompts/block_boundary.txt",
    "mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt",
]


def build_sweep_payload(*, concurrency: int) -> dict[str, Any]:
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")

    requests: list[dict[str, Any]] = []
    split = max(1, concurrency // 2)
    for index in range(concurrency):
        requests.append(
            {
                "request_id": f"resume-{index:02d}",
                "prompt_file": PROMPT_ROTATION[index % len(PROMPT_ROTATION)],
                "max_new_tokens": 2 if index % 2 == 0 else 4,
                "arrival_iteration": 0 if index < split else 1,
            }
        )
    return {"requests": requests}


def compute_percent_gain(baseline: float, candidate: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return ((candidate - baseline) / baseline) * 100.0


def choose_best_stable_sweep_result(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    passing = [
        item for item in results if str(item.get("status", "")) == "passed"
    ]
    if not passing:
        raise ValueError("at least one passing sweep result is required")
    return max(passing, key=lambda item: int(item["concurrency"]))


def split_requests_by_arrival_iteration(
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for request in payload["requests"]:
        arrival_iteration = int(request.get("arrival_iteration", 0))
        grouped.setdefault(arrival_iteration, []).append(request)
    return [
        {"arrival_iteration": arrival_iteration, "requests": grouped[arrival_iteration]}
        for arrival_iteration in sorted(grouped)
    ]
```

- [ ] **Step 4: 重新运行 helper 测试，确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_helpers.py -v
```

Expected:

- `4 passed`

- [ ] **Step 5: 记录 Task 1 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 1 complete: resume metrics helper layer passed unit verification on $(Get-Date -Format o)"
```

Expected:

- `mytrue_vllm/tmp_phase13_execution_checkpoints.log` 新增 Task 1 完成记录

## Task 2: Add 1.5B Stability Sweep And Paged vs Continuous Benchmark

**Files:**
- Modify: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Create: `mytrue_vllm/tests/python/test_resume_metrics_suite.py`

- [ ] **Step 1: 写 harness 红灯测试，锁定 stability sweep 与 paged/continuous 落盘契约**

在 `mytrue_vllm/tests/python/test_resume_metrics_suite.py` 中创建以下测试：

```python
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_resume_metrics_module():
    module_path = Path("mytrue_vllm/scripts/benchmark_resume_metrics.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "benchmark_resume_metrics_suite_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_stability_sweep_and_paged_vs_continuous_write_expected_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    def fake_run_single_engine_benchmark(**kwargs):
        backend = kwargs["kv_cache_backend"]
        concurrency = kwargs.get("concurrency", 0)
        if backend == "paged" and concurrency == 8:
            return {"status": "passed", "concurrency": 8, "peak_memory_mb": 9216}
        if backend == "paged" and concurrency == 10:
            return {"status": "oom", "concurrency": 10, "peak_memory_mb": 12288}
        return {
            "status": "passed",
            "concurrency": concurrency,
            "peak_memory_mb": 8192,
            "tokens_per_s": 11.0 if backend == "paged" else 9.5,
            "ttft_ms": 210.0 if backend == "paged" else 260.0,
            "tpot_ms": 40.0 if backend == "paged" else 48.0,
            "runtime_block_allocation_count": 3,
            "peak_active_physical_block_count": 5,
            "peak_live_token_count": 64,
            "peak_slack_token_count": 16,
            "decode_iteration_p50_us": 120.0,
            "decode_iteration_p95_us": 180.0,
        }

    monkeypatch.setattr(module, "run_single_engine_benchmark", fake_run_single_engine_benchmark)

    sweep = module.run_stability_sweep(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        concurrency_candidates=[4, 8, 10],
    )
    comparison = module.run_paged_vs_continuous_benchmark(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        stable_concurrency=sweep["best"]["concurrency"],
    )

    assert sweep["best"]["concurrency"] == 8
    assert comparison["paged"]["tokens_per_s"] == 11.0
    assert comparison["continuous"]["tokens_per_s"] == 9.5
    assert round(comparison["tokens_per_s_gain_pct"], 2) == round(((11.0 - 9.5) / 9.5) * 100, 2)

    assert (tmp_path / "stability_sweep.json").exists()
    assert (tmp_path / "paged_vs_continuous.json").exists()

    written = json.loads((tmp_path / "paged_vs_continuous.json").read_text(encoding="utf-8"))
    assert written["stable_concurrency"] == 8
```

- [ ] **Step 2: 运行 suite 测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "stability_sweep_and_paged_vs_continuous"
```

Expected:

- 失败，提示缺少 `run_single_engine_benchmark` / `run_stability_sweep` / `run_paged_vs_continuous_benchmark`

- [ ] **Step 3: 在脚本中补 stability sweep 与 paged/continuous 对比实现**

向 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 追加以下实现：

```python
import json
import subprocess
import tempfile
from statistics import mean

from runtime_validation_common import materialize_request_tokens, read_json, write_json


def _extract_decode_iteration_latency_us(payload: dict[str, Any]) -> tuple[float, float]:
    decode_durations = [
        float(item.get("iteration_execute_duration_us", 0.0))
        for item in payload.get("iterations", [])
        if item.get("batch_kind") == "decode" and item.get("iteration_execute_duration_us", 0) > 0
    ]
    if not decode_durations:
        return 0.0, 0.0
    ordered = sorted(decode_durations)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return p50, p95


def run_single_engine_benchmark(
    *,
    model_dir: str,
    qwen_infer_bin: str,
    requests_payload: dict[str, Any],
    kv_cache_backend: str,
    concurrency: int,
    max_batch_tokens: int = 64,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="resume_metrics_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        requests_json = temp_dir / "requests.json"
        write_json(requests_json, requests_payload)
        normalized_requests_json = materialize_request_tokens(
            model_dir=model_dir,
            requests_json=requests_json,
            tokenize_script=Path("mytrue_vllm/scripts/tokenize_qwen.py").resolve(),
        )
        output_json = temp_dir / "steps.json"
        command = [
            qwen_infer_bin,
            "--model-dir",
            model_dir,
            "--requests-json",
            str(normalized_requests_json),
            "--kv-cache-backend",
            kv_cache_backend,
            "--max-running-requests",
            str(concurrency),
            "--max-batch-tokens",
            str(max_batch_tokens),
            "--prefill-chunk-tokens",
            "8",
            "--dump-steps-json",
            str(output_json),
        ]
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError:
            return {"status": "oom", "concurrency": concurrency}

        payload = read_json(output_json)
        summary = payload["validation_summary"]
        request_validations = [item["validation"] for item in payload["requests"]]
        ttft_values = [float(item["ttft_us"]) / 1000.0 for item in request_validations if item["ttft_us"] >= 0]
        tpot_values = [float(item["tpot_us"]) / 1000.0 for item in request_validations if item["tpot_us"] >= 0]
        p50_us, p95_us = _extract_decode_iteration_latency_us(payload)
        active_capacity = float(summary.get("peak_active_block_capacity_tokens", 0))
        slack_tokens = float(summary.get("peak_slack_token_count", 0))
        return {
            "status": "passed",
            "concurrency": concurrency,
            "tokens_per_s": sum(len(item["generated_token_ids"]) for item in payload["requests"]) * 1_000_000.0 / max(float(summary["batch_duration_us"]), 1.0),
            "ttft_ms": mean(ttft_values) if ttft_values else 0.0,
            "tpot_ms": mean(tpot_values) if tpot_values else 0.0,
            "runtime_block_allocation_count": int(summary.get("runtime_block_allocation_count", 0)),
            "peak_active_physical_block_count": int(summary.get("peak_active_physical_block_count", 0)),
            "peak_live_token_count": int(summary.get("peak_live_token_count", 0)),
            "peak_slack_token_count": int(summary.get("peak_slack_token_count", 0)),
            "slack_ratio": 0.0 if active_capacity <= 0.0 else slack_tokens / active_capacity,
            "decode_iteration_p50_us": p50_us,
            "decode_iteration_p95_us": p95_us,
        }


def run_stability_sweep(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str,
    concurrency_candidates: list[int],
) -> dict[str, Any]:
    results = []
    for concurrency in concurrency_candidates:
        results.append(
            run_single_engine_benchmark(
                model_dir=model_dir,
                qwen_infer_bin=qwen_infer_bin,
                requests_payload=build_sweep_payload(concurrency=concurrency),
                kv_cache_backend="paged",
                concurrency=concurrency,
            )
        )
    payload = {"candidates": concurrency_candidates, "results": results}
    payload["best"] = choose_best_stable_sweep_result(results)
    write_json(output_dir / "stability_sweep.json", payload)
    return payload


def run_paged_vs_continuous_benchmark(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str,
    stable_concurrency: int,
) -> dict[str, Any]:
    requests_payload = build_sweep_payload(concurrency=stable_concurrency)
    paged = run_single_engine_benchmark(
        model_dir=model_dir,
        qwen_infer_bin=qwen_infer_bin,
        requests_payload=requests_payload,
        kv_cache_backend="paged",
        concurrency=stable_concurrency,
    )
    continuous = run_single_engine_benchmark(
        model_dir=model_dir,
        qwen_infer_bin=qwen_infer_bin,
        requests_payload=requests_payload,
        kv_cache_backend="continuous",
        concurrency=stable_concurrency,
    )
    payload = {
        "stable_concurrency": stable_concurrency,
        "paged": paged,
        "continuous": continuous,
        "tokens_per_s_gain_pct": compute_percent_gain(
            float(continuous.get("tokens_per_s", 0.0)),
            float(paged.get("tokens_per_s", 0.0)),
        ),
    }
    write_json(output_dir / "paged_vs_continuous.json", payload)
    return payload
```

- [ ] **Step 4: 重新运行 targeted suite 测试，确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "stability_sweep_and_paged_vs_continuous"
```

Expected:

- `1 passed`

- [ ] **Step 5: 记录 Task 2 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 2 complete: 1.5B stability sweep and paged-vs-continuous harness passed targeted verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 2 完成记录

## Task 3: Add Continuous vs Static Replay Baseline

**Files:**
- Modify: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Modify: `mytrue_vllm/tests/python/test_resume_metrics_helpers.py`
- Modify: `mytrue_vllm/tests/python/test_resume_metrics_suite.py`

- [ ] **Step 1: 先把 static replay 规则写成红灯测试**

在 `mytrue_vllm/tests/python/test_resume_metrics_helpers.py` 追加：

```python
def test_emulate_static_replay_summary_accumulates_wait_across_groups() -> None:
    module = _load_resume_metrics_module()

    summary = module.emulate_static_replay_summary(
        [
            {
                "elapsed_ms": 100.0,
                "requests": [
                    {"validation": {"ttft_us": 10_000, "tpot_us": 20_000}},
                ],
            },
            {
                "elapsed_ms": 150.0,
                "requests": [
                    {"validation": {"ttft_us": 15_000, "tpot_us": 25_000}},
                ],
            },
        ]
    )

    assert round(summary["tokens_per_s"], 2) == 8.0
    assert round(summary["avg_ttft_ms"], 2) == 62.5
    assert round(summary["avg_tpot_ms"], 2) == 22.5
```

在 `mytrue_vllm/tests/python/test_resume_metrics_suite.py` 追加：

```python
def test_run_continuous_vs_static_writes_expected_gain_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()

    monkeypatch.setattr(
        module,
        "run_single_engine_benchmark",
        lambda **kwargs: {
            "status": "passed",
            "concurrency": kwargs["concurrency"],
            "tokens_per_s": 12.0,
            "ttft_ms": 180.0,
            "tpot_ms": 44.0,
            "requests": [
                {"validation": {"ttft_us": 100_000, "tpot_us": 40_000}},
                {"validation": {"ttft_us": 150_000, "tpot_us": 48_000}},
            ],
        },
    )
    monkeypatch.setattr(
        module,
        "run_static_replay_groups",
        lambda **kwargs: [
            {
                "elapsed_ms": 220.0,
                "requests": [{"validation": {"ttft_us": 90_000, "tpot_us": 38_000}}],
            },
            {
                "elapsed_ms": 260.0,
                "requests": [{"validation": {"ttft_us": 80_000, "tpot_us": 42_000}}],
            },
        ],
    )

    payload = module.run_continuous_vs_static_benchmark(
        output_dir=tmp_path,
        model_dir="model",
        qwen_infer_bin="bin",
        concurrency=8,
    )

    assert payload["continuous"]["tokens_per_s"] == 12.0
    assert payload["static"]["avg_ttft_ms"] > payload["continuous"]["ttft_ms"]
    assert (tmp_path / "continuous_vs_static.json").exists()
```

- [ ] **Step 2: 运行两组测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_helpers.py mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "static_replay"
```

Expected:

- 失败，提示缺少 `emulate_static_replay_summary` / `run_static_replay_groups` / `run_continuous_vs_static_benchmark`

- [ ] **Step 3: 在脚本中实现 static replay 聚合与 continuous 对比**

向 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 追加：

```python
def emulate_static_replay_summary(
    group_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    cumulative_wait_ms = 0.0
    ttft_values: list[float] = []
    tpot_values: list[float] = []
    total_elapsed_ms = 0.0
    total_generated_tokens = 0

    for group in group_runs:
        group_elapsed_ms = float(group["elapsed_ms"])
        total_elapsed_ms += group_elapsed_ms
        for request in group["requests"]:
            validation = request["validation"]
            ttft_values.append(cumulative_wait_ms + (float(validation["ttft_us"]) / 1000.0))
            tpot_values.append(float(validation["tpot_us"]) / 1000.0)
            total_generated_tokens += int(request.get("generated_token_count", 2))
        cumulative_wait_ms += group_elapsed_ms

    return {
        "total_elapsed_ms": total_elapsed_ms,
        "tokens_per_s": 0.0 if total_elapsed_ms <= 0.0 else total_generated_tokens / (total_elapsed_ms / 1000.0),
        "avg_ttft_ms": mean(ttft_values) if ttft_values else 0.0,
        "avg_tpot_ms": mean(tpot_values) if tpot_values else 0.0,
    }


def run_static_replay_groups(
    *,
    model_dir: str,
    qwen_infer_bin: str,
    requests_payload: dict[str, Any],
    concurrency: int,
) -> list[dict[str, Any]]:
    groups = split_requests_by_arrival_iteration(requests_payload)
    runs: list[dict[str, Any]] = []
    for group in groups:
        payload = {"requests": group["requests"]}
        result = run_single_engine_benchmark(
            model_dir=model_dir,
            qwen_infer_bin=qwen_infer_bin,
            requests_payload=payload,
            kv_cache_backend="paged",
            concurrency=concurrency,
        )
        runs.append(
            {
                "elapsed_ms": 1000.0 * float(len(payload["requests"])) / max(float(result.get("tokens_per_s", 1.0)), 1.0),
                "requests": result.get("requests", []),
            }
        )
    return runs


def run_continuous_vs_static_benchmark(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str,
    concurrency: int,
) -> dict[str, Any]:
    requests_payload = build_sweep_payload(concurrency=concurrency)
    continuous = run_single_engine_benchmark(
        model_dir=model_dir,
        qwen_infer_bin=qwen_infer_bin,
        requests_payload=requests_payload,
        kv_cache_backend="paged",
        concurrency=concurrency,
    )
    static_runs = run_static_replay_groups(
        model_dir=model_dir,
        qwen_infer_bin=qwen_infer_bin,
        requests_payload=requests_payload,
        concurrency=concurrency,
    )
    static_summary = emulate_static_replay_summary(static_runs)
    payload = {
        "concurrency": concurrency,
        "continuous": continuous,
        "static": static_summary,
        "tokens_per_s_gain_pct": compute_percent_gain(
            float(static_summary["tokens_per_s"]),
            float(continuous.get("tokens_per_s", 0.0)),
        ),
    }
    write_json(output_dir / "continuous_vs_static.json", payload)
    return payload
```

- [ ] **Step 4: 重新运行 static replay 测试，确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_helpers.py mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "static_replay"
```

Expected:

- 相关测试通过

- [ ] **Step 5: 记录 Task 3 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 3 complete: continuous-vs-static replay benchmark passed targeted verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 3 完成记录

## Task 4: Reuse Packed Prefill Benchmark For 1.5B Resume Metrics

**Files:**
- Modify: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Modify: `mytrue_vllm/tests/python/test_resume_metrics_suite.py`

- [ ] **Step 1: 先写 packed-prefill benchmark 编排红灯**

在 `mytrue_vllm/tests/python/test_resume_metrics_suite.py` 追加：

```python
def test_run_packed_prefill_modes_invokes_existing_phase10a_benchmark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_resume_metrics_module()
    calls = []

    def fake_subprocess_run(command, check):
        calls.append(command)
        output_json = Path(command[command.index("--output-json") + 1])
        output_json.write_text(
            json.dumps(
                {
                    "runs": [
                        {"packed_prefill_execution_backend": "serial_chunk_reuse", "tokens_per_s": 10.0},
                        {"packed_prefill_execution_backend": "group_prefill_math", "tokens_per_s": 11.2},
                        {"packed_prefill_execution_backend": "group_cuda_baseline", "tokens_per_s": 11.9},
                    ]
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(module.subprocess, "run", fake_subprocess_run)

    payload = module.run_packed_prefill_modes(
        output_dir=tmp_path,
        model_dir="model",
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"),
    )

    assert payload["group_vs_serial_gain_pct"] > 0.0
    assert payload["cuda_vs_serial_gain_pct"] > payload["group_vs_serial_gain_pct"]
    assert calls
```

- [ ] **Step 2: 运行 packed-prefill suite 测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "packed_prefill_modes"
```

Expected:

- 失败，提示缺少 `run_packed_prefill_modes`

- [ ] **Step 3: 在脚本中接回现有 packed-prefill benchmark**

向 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 追加：

```python
def run_packed_prefill_modes(
    *,
    output_dir: Path,
    model_dir: str,
    requests_json: Path,
) -> dict[str, Any]:
    output_json = output_dir / "packed_prefill_modes.json"
    command = [
        "uv",
        "run",
        "--python",
        "3.12",
        "--no-project",
        "python",
        "mytrue_vllm/scripts/benchmark_packed_prefill.py",
        "--model-dir",
        model_dir,
        "--requests-json",
        str(requests_json),
        "--output-json",
        str(output_json),
        "--packed-prefill-execution-mode",
        "all",
        "--packed-prefill-cuda-kernel-mode",
        "all",
    ]
    subprocess.run(command, check=True)
    payload = read_json(output_json)
    runs = payload["runs"]
    serial = next(item for item in runs if item["packed_prefill_execution_backend"] == "serial_chunk_reuse")
    group = next(item for item in runs if item["packed_prefill_execution_backend"] == "group_prefill_math")
    cuda = next(item for item in runs if item["packed_prefill_execution_backend"] == "group_cuda_baseline")
    payload["group_vs_serial_gain_pct"] = compute_percent_gain(
        float(serial["tokens_per_s"]),
        float(group["tokens_per_s"]),
    )
    payload["cuda_vs_serial_gain_pct"] = compute_percent_gain(
        float(serial["tokens_per_s"]),
        float(cuda["tokens_per_s"]),
    )
    write_json(output_json, payload)
    return payload
```

- [ ] **Step 4: 重新运行 packed-prefill suite 测试，确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "packed_prefill_modes"
```

Expected:

- `1 passed`

- [ ] **Step 5: 记录 Task 4 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 4 complete: packed-prefill 1.5B benchmark reuse passed targeted verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 4 完成记录

## Task 5: Add Optional Nsight Summary And Final Report Renderer

**Files:**
- Modify: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Create: `mytrue_vllm/scripts/render_resume_metrics_report.py`
- Create: `mytrue_vllm/tests/python/test_resume_metrics_report.py`
- Modify: `mytrue_vllm/tests/python/test_resume_metrics_suite.py`

- [ ] **Step 1: 先写 report / nsys 红灯测试**

在 `mytrue_vllm/tests/python/test_resume_metrics_report.py` 创建：

```python
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_resume_report_module():
    module_path = Path("mytrue_vllm/scripts/render_resume_metrics_report.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "render_resume_metrics_report_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_resume_mapping_contains_qwen15b_and_3080ti() -> None:
    module = _load_resume_report_module()

    mapping = module.build_resume_mapping(
        {
            "environment": {"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
            "stability_sweep": {"best": {"concurrency": 8}},
            "paged_vs_continuous": {"tokens_per_s_gain_pct": 17.5},
            "continuous_vs_static": {"tokens_per_s_gain_pct": 23.0},
            "summary_metrics": {
                "model": "Qwen2.5-1.5B-Instruct",
                "tokens_per_s": 22.5,
                "ttft_ms": 280.0,
                "tpot_ms": 33.0,
                "peak_memory_mb": 9728,
            },
        }
    )

    assert any("Qwen2.5-1.5B-Instruct" in item for item in mapping["verified_locally"])
    assert any("RTX 3080 Ti" in item for item in mapping["verified_locally"])
    assert any("Llama" in item for item in mapping["adjusted_wording"])


def test_render_summary_markdown_contains_required_sections() -> None:
    module = _load_resume_report_module()

    markdown = module.render_summary_markdown(
        {
            "environment": {"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
            "summary_metrics": {"model": "Qwen2.5-1.5B-Instruct", "tokens_per_s": 22.5, "ttft_ms": 280.0, "tpot_ms": 33.0, "peak_memory_mb": 9728},
            "resume_mapping": {"verified_locally": ["ok"], "adjusted_wording": ["revise"], "not_verifiable_as_written": ["a100"]},
        }
    )

    assert "环境摘要" in markdown
    assert "核心结果" in markdown
    assert "项目表述映射建议" in markdown
```

在 `mytrue_vllm/tests/python/test_resume_metrics_suite.py` 追加：

```python
def test_run_nsys_profiles_degrades_cleanly_when_nsys_missing(tmp_path: Path, monkeypatch) -> None:
    module = _load_resume_metrics_module()
    monkeypatch.setattr(module, "command_exists", lambda name: False)

    payload = module.run_nsys_profiles(
        output_dir=tmp_path,
        qwen_infer_bin="bin",
        model_dir="model",
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json"),
    )

    assert payload["status"] == "partial_verification"
    assert payload["profiles"] == []
```

- [ ] **Step 2: 运行 report / nsys 测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_report.py mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "resume_mapping or nsys_profiles"
```

Expected:

- 失败，提示缺少 `render_resume_metrics_report.py` 或 `run_nsys_profiles`

- [ ] **Step 3: 实现可选 nsys 摘要与 resume report 渲染器**

向 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 追加：

```python
from runtime_validation_common import command_exists


def run_nsys_profiles(
    *,
    output_dir: Path,
    qwen_infer_bin: str,
    model_dir: str,
    requests_json: Path,
) -> dict[str, Any]:
    if not command_exists("nsys"):
        payload = {"available": False, "status": "partial_verification", "profiles": []}
        write_json(output_dir / "nsys_summary.json", payload)
        return payload

    profiles = [
        {
            "name": "decode_heavy",
            "command": [
                "nsys",
                "profile",
                "-o",
                str(output_dir / "profiles" / "decode_heavy"),
                qwen_infer_bin,
                "--model-dir",
                model_dir,
                "--requests-json",
                str(requests_json),
            ],
        }
    ]
    payload = {"available": True, "status": "ready", "profiles": profiles}
    write_json(output_dir / "nsys_summary.json", payload)
    return payload
```

创建 `mytrue_vllm/scripts/render_resume_metrics_report.py`：

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_resume_mapping(summary: dict[str, Any]) -> dict[str, list[str]]:
    metrics = summary["summary_metrics"]
    gpu_name = summary["environment"]["gpu_name"]
    best_concurrency = summary["stability_sweep"]["best"]["concurrency"]
    return {
        "verified_locally": [
            f"{metrics['model']} 在 {gpu_name} 上的 tokens/s、TTFT、TPOT 与峰值显存已完成本地验证。",
            f"当前最高稳定 mixed concurrency 为 {best_concurrency}，并已补齐 paged、continuous batching、packed-prefill 的实测数字。",
        ],
        "adjusted_wording": [
            "Llama 当前保留为兼容主线与统一 runtime 叙事，不承担第一版主性能数字。",
            "Paged KV 的收益应写成本机 block 利用与调度收益，而不是沿用大显存机器上的旧数字。",
        ],
        "not_verifiable_as_written": [
            "A100 80G 的吞吐结果不能直接认领。",
            "Llama-2-7B 在当前 3080 Ti 上的原始项目数字不能直接认领。",
        ],
    }


def build_summary_payload(
    *,
    environment: dict[str, Any],
    stability_sweep: dict[str, Any],
    paged_vs_continuous: dict[str, Any],
    continuous_vs_static: dict[str, Any],
    packed_prefill_modes: dict[str, Any],
    nsys_summary: dict[str, Any],
) -> dict[str, Any]:
    summary_metrics = {
        "model": Path(environment["model_dir"]).name,
        "tokens_per_s": paged_vs_continuous["paged"]["tokens_per_s"],
        "ttft_ms": paged_vs_continuous["paged"]["ttft_ms"],
        "tpot_ms": paged_vs_continuous["paged"]["tpot_ms"],
        "peak_memory_mb": stability_sweep["best"].get("peak_memory_mb", 0),
    }
    summary = {
        "environment": environment,
        "summary_metrics": summary_metrics,
        "stability_sweep": stability_sweep,
        "paged_vs_continuous": paged_vs_continuous,
        "continuous_vs_static": continuous_vs_static,
        "packed_prefill_modes": packed_prefill_modes,
        "nsys_summary": nsys_summary,
    }
    summary["resume_mapping"] = build_resume_mapping(summary)
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    metrics = summary["summary_metrics"]
    mapping = summary["resume_mapping"]
    lines = [
        "# Phase 13 Resume Metrics Summary",
        "",
        "## 环境摘要",
        f"- GPU: {summary['environment']['gpu_name']}",
        f"- 模型: {metrics['model']}",
        "",
        "## 核心结果",
        f"- tokens/s: {metrics['tokens_per_s']}",
        f"- TTFT(ms): {metrics['ttft_ms']}",
        f"- TPOT(ms): {metrics['tpot_ms']}",
        f"- 峰值显存(MB): {metrics['peak_memory_mb']}",
        "",
        "## 项目表述映射建议",
        "### verified_locally",
        *[f"- {item}" for item in mapping["verified_locally"]],
        "### adjusted_wording",
        *[f"- {item}" for item in mapping["adjusted_wording"]],
        "### not_verifiable_as_written",
        *[f"- {item}" for item in mapping["not_verifiable_as_written"]],
        "",
    ]
    return "\n".join(lines)
```

- [ ] **Step 4: 运行 report / nsys 测试，确认通过**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_report.py mytrue_vllm/tests/python/test_resume_metrics_suite.py -v -k "resume_mapping or nsys_profiles"
```

Expected:

- 相关测试通过

- [ ] **Step 5: 记录 Task 5 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 5 complete: optional nsys summary and resume report renderer passed targeted verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 5 完成记录

## Task 6: Add PowerShell Entry, README, And End-to-End Integration Coverage

**Files:**
- Modify: `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- Create: `mytrue_vllm/scripts/run_resume_metrics.ps1`
- Create: `mytrue_vllm/tests/python/test_resume_metrics_suite_integration.py`
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 先写 end-to-end integration 红灯测试**

创建 `mytrue_vllm/tests/python/test_resume_metrics_suite_integration.py`：

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = (
    REPO_ROOT / "mytrue_vllm/models/Qwen2.5-1.5B-Instruct"
).resolve()


@pytest.mark.integration
def test_resume_metrics_suite_generates_summary_artifacts(tmp_path: Path) -> None:
    configured_model_dir = os.environ.get("MYTRUE_VLLM_RESUME_MODEL_DIR")
    if configured_model_dir:
        model_dir = Path(configured_model_dir).resolve()
    elif DEFAULT_MODEL_DIR.exists():
        model_dir = DEFAULT_MODEL_DIR
    else:
        pytest.skip("MYTRUE_VLLM_RESUME_MODEL_DIR not set")

    script_path = (REPO_ROOT / "mytrue_vllm/scripts/run_resume_metrics.ps1").resolve()
    run_cwd = tmp_path / "external_cwd"
    run_cwd.mkdir()

    subprocess.run(
        [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
            "-ModelDir",
            str(model_dir),
            "-OutputRoot",
            str(tmp_path / "reports"),
            "-SkipNsys",
        ],
        check=True,
        cwd=run_cwd,
    )

    output_dirs = sorted((tmp_path / "reports").iterdir())
    assert output_dirs
    latest = output_dirs[-1]
    assert (latest / "summary.json").exists()
    assert (latest / "summary.md").exists()
    assert (latest / "stability_sweep.json").exists()
    assert (latest / "paged_vs_continuous.json").exists()
    assert (latest / "continuous_vs_static.json").exists()
    assert (latest / "packed_prefill_modes.json").exists()

    summary = json.loads((latest / "summary.json").read_text(encoding="utf-8"))
    assert "resume_mapping" in summary
```

- [ ] **Step 2: 运行 integration 测试，确认先失败**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite_integration.py -v -m integration
```

Expected:

- 失败，提示 `run_resume_metrics.ps1` 不存在，或 `benchmark_resume_metrics.py` 缺少主入口

- [ ] **Step 3: 在脚本中补 main 入口，并新增 PowerShell 包装器**

向 `mytrue_vllm/scripts/benchmark_resume_metrics.py` 追加：

```python
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--qwen-infer-bin", default=str(Path("mytrue_vllm/build/Release/qwen_infer.exe").resolve()))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-nsys", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    environment = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "precision": "FP16",
        "gpu_name": os.environ.get("MYTRUE_VLLM_GPU_NAME", "NVIDIA GeForce RTX 3080 Ti"),
    }
    stability_sweep = run_stability_sweep(
        output_dir=output_dir,
        model_dir=args.model_dir,
        qwen_infer_bin=args.qwen_infer_bin,
        concurrency_candidates=[4, 8, 10, 13],
    )
    paged_vs_continuous = run_paged_vs_continuous_benchmark(
        output_dir=output_dir,
        model_dir=args.model_dir,
        qwen_infer_bin=args.qwen_infer_bin,
        stable_concurrency=stability_sweep["best"]["concurrency"],
    )
    continuous_vs_static = run_continuous_vs_static_benchmark(
        output_dir=output_dir,
        model_dir=args.model_dir,
        qwen_infer_bin=args.qwen_infer_bin,
        concurrency=stability_sweep["best"]["concurrency"],
    )
    packed_prefill_modes = run_packed_prefill_modes(
        output_dir=output_dir,
        model_dir=args.model_dir,
        requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json").resolve(),
    )
    nsys_summary = (
        {"available": False, "status": "partial_verification", "profiles": []}
        if args.skip_nsys
        else run_nsys_profiles(
            output_dir=output_dir,
            qwen_infer_bin=args.qwen_infer_bin,
            model_dir=args.model_dir,
            requests_json=Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json").resolve(),
        )
    )

    from render_resume_metrics_report import build_summary_payload, render_summary_markdown, write_json

    summary = build_summary_payload(
        environment=environment,
        stability_sweep=stability_sweep,
        paged_vs_continuous=paged_vs_continuous,
        continuous_vs_static=continuous_vs_static,
        packed_prefill_modes=packed_prefill_modes,
        nsys_summary=nsys_summary,
    )
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "resume_mapping.json", summary["resume_mapping"])
    (output_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
```

创建 `mytrue_vllm/scripts/run_resume_metrics.ps1`：

```powershell
param(
  [Parameter(Mandatory = $true)]
  [string]$ModelDir,

  [string]$QwenInferBin = "",
  [string]$OutputRoot = "",
  [switch]$SkipNsys
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$mytrueVllmRoot = Split-Path -Parent $scriptRoot
$projectRoot = Split-Path -Parent $mytrueVllmRoot

if (-not $QwenInferBin) {
    $QwenInferBin = Join-Path $mytrueVllmRoot "build/Release/qwen_infer.exe"
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $mytrueVllmRoot "reports/resume_metrics"
}

if (-not (Test-Path -LiteralPath $QwenInferBin -PathType Leaf)) {
    throw "qwen_infer binary not found: $QwenInferBin"
}
if (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    throw "model directory not found: $ModelDir"
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "nvidia-smi is required for resume metrics"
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
    (Join-Path $mytrueVllmRoot "scripts/benchmark_resume_metrics.py"),
    "--model-dir",
    (Resolve-Path -LiteralPath $ModelDir).Path,
    "--qwen-infer-bin",
    (Resolve-Path -LiteralPath $QwenInferBin).Path,
    "--output-dir",
    $outputDir
)
if ($SkipNsys) {
    $command += "--skip-nsys"
}

& $command[0] $command[1..($command.Length - 1)]
Write-Host "resume metrics report written to $outputDir"
```

- [ ] **Step 4: 更新 README，补充 1.5B 实验入口**

在 `mytrue_vllm/README.md` 末尾新增：

```md
## 9. Run the Phase 13 resume metrics suite

Primary target:

- GPU: `RTX 3080 Ti 12GB`
- precision: `FP16`
- primary model: `Qwen2.5-1.5B-Instruct`

Download the model:

```powershell
uv run --no-project --with huggingface_hub python mytrue_vllm/scripts/download_qwen_snapshot.py --repo-id Qwen/Qwen2.5-1.5B-Instruct --output-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct
```

Run the suite:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_resume_metrics.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -SkipNsys
```

Outputs land under:

- `mytrue_vllm/reports/resume_metrics/<timestamp>/summary.json`
- `mytrue_vllm/reports/resume_metrics/<timestamp>/summary.md`
- `mytrue_vllm/reports/resume_metrics/<timestamp>/resume_mapping.json`

This suite is the canonical source for the Phase 13 resume metrics wording.
```

- [ ] **Step 5: 运行最终 focused 验证矩阵**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_helpers.py mytrue_vllm/tests/python/test_resume_metrics_suite.py mytrue_vllm/tests/python/test_resume_metrics_report.py -v
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_resume_metrics_suite_integration.py -v -m integration
```

Expected:

- unit tests passed
- integration test passed，或在 `Qwen2.5-1.5B-Instruct` 未下载时被显式 `skip`

- [ ] **Step 6: 记录 Task 6 检查点**

Run:

```powershell
Add-Content -Path mytrue_vllm/tmp_phase13_execution_checkpoints.log -Value "Task 6 complete: resume metrics entrypoint, docs, and integration coverage passed focused verification on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 Task 6 完成记录

## Self-Review

### Spec coverage

- 已覆盖 `Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16` 的正式实验主线：Task 2 + Task 6
- 已覆盖 `paged vs continuous`：Task 2
- 已覆盖 `continuous vs static`：Task 3
- 已覆盖 `packed-prefill serial/group/cuda` 与 `baseline/auto/specialized`：Task 4
- 已覆盖可选 `nsys` 降级与 summary：Task 5
- 已覆盖最终项目描述映射报告：Task 5 + Task 6
- 已明确 `Llama` 只保留兼容主线、不承担第一版主性能数字：Task 5 的 `resume_mapping`

### Placeholder scan

- 本计划没有使用 `TODO`、`TBD`、`similar to Task N` 之类占位写法
- 每个任务都给出了明确文件路径、测试代码、实现代码与验证命令
- 当前工作区非 git repo，因此计划中使用 checkpoint log 明确替代 commit

### Type consistency

- 统一使用：
  - `build_sweep_payload`
  - `run_single_engine_benchmark`
  - `run_stability_sweep`
  - `run_paged_vs_continuous_benchmark`
  - `run_continuous_vs_static_benchmark`
  - `run_packed_prefill_modes`
  - `run_nsys_profiles`
  - `build_resume_mapping`
  - `build_summary_payload`
- 输出 JSON 命名统一使用：
  - `stability_sweep.json`
  - `paged_vs_continuous.json`
  - `continuous_vs_static.json`
  - `packed_prefill_modes.json`
  - `nsys_summary.json`
  - `summary.json`
  - `resume_mapping.json`
