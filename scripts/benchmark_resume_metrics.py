from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import sys
import time
from statistics import mean
from pathlib import Path
from typing import Any

PROMPT_ROTATION = (
    Path("mytrue_vllm/tests/fixtures/prompts/edge.txt"),
    Path("mytrue_vllm/tests/fixtures/prompts/block_boundary.txt"),
    Path("mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt"),
)

SCRIPT_DIR = Path(__file__).resolve().parent
MYTRUE_VLLM_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = MYTRUE_VLLM_ROOT.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from runtime_validation_common import (  # noqa: E402
    materialize_request_tokens,
    read_json,
)
from render_resume_metrics_report import (  # noqa: E402
    build_summary_payload,
    render_summary_markdown,
    write_json,
)
from nsys_profile_utils import (  # noqa: E402
    resolve_nsys_executable,
    run_nsys_profile_capture,
)
from sample_gpu_memory import MemorySampler, summarize_samples  # noqa: E402


def build_sweep_payload(*, concurrency: int) -> dict[str, Any]:
    if concurrency <= 0:
        raise ValueError("concurrency must be greater than zero")

    split_index = (concurrency + 1) // 2
    requests: list[dict[str, Any]] = []
    for index in range(concurrency):
        requests.append(
            {
                "request_id": f"resume-{index:02d}",
                "prompt_file": str(PROMPT_ROTATION[index % len(PROMPT_ROTATION)]),
                "max_new_tokens": 2 if index % 2 == 0 else 4,
                "arrival_iteration": 0 if index < split_index else 1,
            }
        )

    return {"requests": requests}


def _extract_decode_iteration_latency_us(payload: dict[str, Any]) -> tuple[float, float]:
    decode_latencies = [
        float(iteration["iteration_execute_duration_us"])
        for iteration in payload.get("iterations", [])
        if iteration.get("batch_kind") == "decode"
        and float(iteration.get("iteration_execute_duration_us", 0.0)) > 0.0
    ]
    if not decode_latencies:
        return 0.0, 0.0

    ordered = sorted(decode_latencies)
    middle_index = len(ordered) // 2
    p50 = ordered[middle_index]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return p50, p95


def compute_percent_gain(baseline: float, candidate: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return ((candidate - baseline) / baseline) * 100.0


def _normalize_requests_payload_for_materialization(
    requests_payload: dict[str, Any],
) -> dict[str, Any]:
    payload = json.loads(json.dumps(requests_payload))
    for request in payload.get("requests", []):
        prompt_file = request.get("prompt_file")
        if prompt_file:
            prompt_path = Path(str(prompt_file))
            if not prompt_path.is_absolute():
                request["prompt_file"] = str((PROJECT_ROOT / prompt_path).resolve())
    return payload


def _is_probable_oom_error(exc: subprocess.CalledProcessError) -> bool:
    message_parts = [
        str(exc),
        "" if exc.stdout is None else str(exc.stdout),
        "" if exc.stderr is None else str(exc.stderr),
    ]
    combined = " ".join(message_parts).lower()
    markers = (
        "out of memory",
        "cudaerrormemoryallocation",
        "cuda error memory allocation",
        "std::bad_alloc",
        "cudamalloc failed",
        "failed to allocate",
    )
    return any(marker in combined for marker in markers)


def _extract_subprocess_error_text(exc: subprocess.CalledProcessError) -> str:
    if exc.stderr:
        return str(exc.stderr).strip()
    if exc.stdout:
        return str(exc.stdout).strip()
    return str(exc)


def _is_batch_continuous_unsupported_error(
    exc: subprocess.CalledProcessError,
) -> bool:
    return (
        "generatebatch currently requires the paged kv cache backend"
        in _extract_subprocess_error_text(exc).lower()
    )


def run_single_engine_benchmark(
    *,
    model_dir: str,
    qwen_infer_bin: str | Path,
    requests_payload: dict[str, Any],
    kv_cache_backend: str,
    concurrency: int,
    max_batch_tokens: int = 64,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        requests_json = temp_dir / "requests.json"
        write_json(
            requests_json,
            _normalize_requests_payload_for_materialization(requests_payload),
        )
        normalized_requests_json = materialize_request_tokens(
            model_dir=model_dir,
            requests_json=requests_json,
            tokenize_script=(SCRIPT_DIR / "tokenize_qwen.py").resolve(),
        )
        output_json = temp_dir / "dump_steps.json"
        command = [
            str(Path(qwen_infer_bin)),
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

        sampler = MemorySampler(interval_ms=100)
        sampler.start()
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            memory_summary = summarize_samples(sampler.stop())
            if _is_probable_oom_error(exc):
                return {
                    "status": "oom",
                    "concurrency": concurrency,
                    "peak_memory_mb": int(memory_summary.get("peak_memory_mb", 0)),
                }
            raise
        memory_summary = summarize_samples(sampler.stop())

        payload = read_json(output_json)
        summary = payload["validation_summary"]
        request_validations = [
            request["validation"]
            for request in payload.get("requests", [])
            if isinstance(request, dict) and "validation" in request
        ]
        generated_token_count = sum(
            int(validation.get("generated_token_count", 0))
            for validation in request_validations
        )
        batch_duration_us = float(summary.get("batch_duration_us", 0.0))
        ttft_values_ms = [
            float(validation["ttft_us"]) / 1000.0
            for validation in request_validations
            if "ttft_us" in validation
        ]
        tpot_values_ms = [
            float(validation["tpot_us"]) / 1000.0
            for validation in request_validations
            if "tpot_us" in validation
        ]
        decode_iteration_p50_us, decode_iteration_p95_us = (
            _extract_decode_iteration_latency_us(payload)
        )
        active_capacity = float(summary.get("peak_active_block_capacity_tokens", 0.0))
        slack_tokens = float(summary.get("peak_slack_token_count", 0.0))

        return {
            "status": "passed",
            "concurrency": concurrency,
            "elapsed_ms": batch_duration_us / 1000.0,
            "tokens_per_s": (
                generated_token_count * 1_000_000.0 / max(batch_duration_us, 1.0)
            ),
            "ttft_ms": mean(ttft_values_ms) if ttft_values_ms else 0.0,
            "tpot_ms": mean(tpot_values_ms) if tpot_values_ms else 0.0,
            "baseline_memory_mb": int(memory_summary.get("baseline_memory_mb", 0)),
            "peak_memory_mb": int(memory_summary.get("peak_memory_mb", 0)),
            "final_memory_mb": int(memory_summary.get("final_memory_mb", 0)),
            "runtime_block_allocation_count": int(
                summary.get("runtime_block_allocation_count", 0)
            ),
            "peak_active_physical_block_count": int(
                summary.get("peak_active_physical_block_count", 0)
            ),
            "peak_live_token_count": int(summary.get("peak_live_token_count", 0)),
            "peak_slack_token_count": int(summary.get("peak_slack_token_count", 0)),
            "slack_ratio": (
                0.0 if active_capacity <= 0.0 else slack_tokens / active_capacity
            ),
            "decode_iteration_p50_us": decode_iteration_p50_us,
            "decode_iteration_p95_us": decode_iteration_p95_us,
            "requests": payload.get("requests", []),
        }


def run_single_request_regression_benchmark(
    *,
    model_dir: str,
    qwen_infer_bin: str | Path,
    request_payload: dict[str, Any],
    kv_cache_backend: str,
) -> dict[str, Any]:
    request_id = str(request_payload.get("request_id", "proxy-request"))
    max_new_tokens = int(request_payload.get("max_new_tokens", 0))

    with tempfile.TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        requests_json = temp_dir / "requests.json"
        write_json(
            requests_json,
            _normalize_requests_payload_for_materialization(
                {"requests": [request_payload]},
            ),
        )
        normalized_requests_json = materialize_request_tokens(
            model_dir=model_dir,
            requests_json=requests_json,
            tokenize_script=(SCRIPT_DIR / "tokenize_qwen.py").resolve(),
        )
        normalized_requests = read_json(normalized_requests_json).get("requests", [])
        if len(normalized_requests) != 1:
            raise ValueError("single-request regression benchmark expects exactly one request")

        normalized_request = normalized_requests[0]
        token_ids = normalized_request.get("token_ids", [])
        tokens_json = temp_dir / "tokens.json"
        write_json(tokens_json, {"token_ids": token_ids})
        output_json = temp_dir / "dump_steps.json"
        command = [
            str(Path(qwen_infer_bin)),
            "--model-dir",
            model_dir,
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            str(max_new_tokens),
            "--kv-cache-backend",
            kv_cache_backend,
            "--dump-steps-json",
            str(output_json),
        ]

        start_time = time.perf_counter()
        sampler = MemorySampler(interval_ms=100)
        sampler.start()
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            memory_summary = summarize_samples(sampler.stop())
            if _is_probable_oom_error(exc):
                return {
                    "status": "oom",
                    "request_id": request_id,
                    "measurement_scope": "process_wall_time",
                    "peak_memory_mb": int(memory_summary.get("peak_memory_mb", 0)),
                }
            raise
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        memory_summary = summarize_samples(sampler.stop())

        payload = read_json(output_json)
        generated_token_ids = payload.get("generated_token_ids", [])
        steps = payload.get("steps", [])
        generated_token_count = len(generated_token_ids)

        return {
            "status": "passed",
            "request_id": request_id,
            "elapsed_ms": elapsed_ms,
            "tokens_per_s": (
                generated_token_count * 1000.0 / max(elapsed_ms, 1.0)
            ),
            "generated_token_count": generated_token_count,
            "prompt_token_count": len(token_ids),
            "max_new_tokens": max_new_tokens,
            "step_count": len(steps),
            "decode_step_count": sum(
                1 for step in steps if step.get("mode") == "decode"
            ),
            "measurement_scope": "process_wall_time",
            "baseline_memory_mb": int(memory_summary.get("baseline_memory_mb", 0)),
            "peak_memory_mb": int(memory_summary.get("peak_memory_mb", 0)),
            "final_memory_mb": int(memory_summary.get("final_memory_mb", 0)),
        }


def emulate_static_replay_summary(group_runs: list[dict[str, Any]]) -> dict[str, Any]:
    cumulative_wait_ms = 0.0
    total_elapsed_ms = 0.0
    ttft_values_ms: list[float] = []
    tpot_values_ms: list[float] = []
    generated_token_count = 0

    for group_run in group_runs:
        elapsed_ms = float(group_run.get("elapsed_ms", 0.0))
        total_elapsed_ms += elapsed_ms

        for request in group_run.get("requests", []):
            validation = request.get("validation", {})
            if "ttft_us" in validation:
                ttft_values_ms.append(
                    float(validation["ttft_us"]) / 1000.0 + cumulative_wait_ms
                )
            if "tpot_us" in validation:
                tpot_values_ms.append(float(validation["tpot_us"]) / 1000.0)
            generated_token_count += int(validation.get("generated_token_count", 1))

        cumulative_wait_ms += elapsed_ms

    return {
        "total_elapsed_ms": total_elapsed_ms,
        "tokens_per_s": (
            0.0
            if total_elapsed_ms <= 0.0
            else generated_token_count * 1000.0 / total_elapsed_ms
        ),
        "avg_ttft_ms": mean(ttft_values_ms) if ttft_values_ms else 0.0,
        "avg_tpot_ms": mean(tpot_values_ms) if tpot_values_ms else 0.0,
    }


def run_static_replay_groups(
    *,
    model_dir: str,
    qwen_infer_bin: str | Path,
    requests_payload: dict[str, Any],
    concurrency: int,
) -> list[dict[str, Any]]:
    group_runs: list[dict[str, Any]] = []
    for group in split_requests_by_arrival_iteration(requests_payload):
        group_payload = {"requests": group.get("requests", [])}
        result = run_single_engine_benchmark(
            model_dir=model_dir,
            qwen_infer_bin=qwen_infer_bin,
            requests_payload=group_payload,
            kv_cache_backend="paged",
            concurrency=concurrency,
        )
        group_runs.append(
            {
                "arrival_iteration": group["arrival_iteration"],
                "status": result.get("status"),
                "elapsed_ms": float(result.get("elapsed_ms", 0.0)),
                "requests": result.get("requests", []),
            }
        )
    return group_runs


def run_stability_sweep(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str | Path,
    concurrency_candidates: list[int],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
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

    payload = {
        "candidates": concurrency_candidates,
        "results": results,
        "best": choose_best_stable_sweep_result(results),
    }
    write_json(output_dir / "stability_sweep.json", payload)
    return payload


def run_paged_vs_continuous_benchmark(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str | Path,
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
    try:
        continuous = run_single_engine_benchmark(
            model_dir=model_dir,
            qwen_infer_bin=qwen_infer_bin,
            requests_payload=requests_payload,
            kv_cache_backend="continuous",
            concurrency=stable_concurrency,
        )
        payload = {
            "stable_concurrency": stable_concurrency,
            "comparison_mode": "batch_direct",
            "paged": paged,
            "continuous": continuous,
            "tokens_per_s_gain_pct": compute_percent_gain(
                float(continuous.get("tokens_per_s", 0.0)),
                float(paged.get("tokens_per_s", 0.0)),
            ),
        }
    except subprocess.CalledProcessError as exc:
        if not _is_batch_continuous_unsupported_error(exc):
            raise

        proxy_request = requests_payload["requests"][0]
        paged_proxy = run_single_request_regression_benchmark(
            model_dir=model_dir,
            qwen_infer_bin=qwen_infer_bin,
            request_payload=proxy_request,
            kv_cache_backend="paged",
        )
        continuous = run_single_request_regression_benchmark(
            model_dir=model_dir,
            qwen_infer_bin=qwen_infer_bin,
            request_payload=proxy_request,
            kv_cache_backend="continuous",
        )
        payload = {
            "stable_concurrency": stable_concurrency,
            "comparison_mode": "single_request_proxy",
            "fallback_reason": _extract_subprocess_error_text(exc),
            "proxy_request_id": proxy_request["request_id"],
            "paged": paged,
            "paged_proxy": paged_proxy,
            "continuous": continuous,
            "tokens_per_s_gain_pct": compute_percent_gain(
                float(continuous.get("tokens_per_s", 0.0)),
                float(paged_proxy.get("tokens_per_s", 0.0)),
            ),
        }
    write_json(output_dir / "paged_vs_continuous.json", payload)
    return payload


def run_continuous_vs_static_benchmark(
    *,
    output_dir: Path,
    model_dir: str,
    qwen_infer_bin: str | Path,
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
    static_group_runs = run_static_replay_groups(
        model_dir=model_dir,
        qwen_infer_bin=qwen_infer_bin,
        requests_payload=requests_payload,
        concurrency=concurrency,
    )
    static = emulate_static_replay_summary(static_group_runs)
    payload = {
        "concurrency": concurrency,
        "continuous": continuous,
        "static": static,
        "tokens_per_s_gain_pct": compute_percent_gain(
            float(static.get("tokens_per_s", 0.0)),
            float(continuous.get("tokens_per_s", 0.0)),
        ),
    }
    write_json(output_dir / "continuous_vs_static.json", payload)
    return payload


def run_packed_prefill_modes(
    *,
    output_dir: Path,
    model_dir: str,
    requests_json: Path,
    qwen_infer_bin: str | Path | None = None,
) -> dict[str, Any]:
    output_json = output_dir / "packed_prefill_modes.json"
    with tempfile.TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        normalized_requests_json = temp_dir / "requests.json"
        write_json(
            normalized_requests_json,
            _normalize_requests_payload_for_materialization(
                read_json(requests_json),
            ),
        )
        tokenized_requests_json = materialize_request_tokens(
            model_dir=model_dir,
            requests_json=normalized_requests_json,
            tokenize_script=(SCRIPT_DIR / "tokenize_qwen.py").resolve(),
        )

        command = [
            "uv",
            "run",
            "--python",
            "3.12",
            "--no-project",
            "python",
            str((SCRIPT_DIR / "benchmark_packed_prefill.py").resolve()),
            "--model-dir",
            model_dir,
            "--requests-json",
            str(tokenized_requests_json),
            "--output-json",
            str(output_json),
            "--packed-prefill-execution-mode",
            "all",
            "--packed-prefill-cuda-kernel-mode",
            "all",
        ]
        if qwen_infer_bin is not None:
            command.extend(["--qwen-infer-bin", str(Path(qwen_infer_bin).resolve())])
        subprocess.run(command, check=True)

    payload = read_json(output_json)
    runs = payload.get("runs", [])

    def _find_backend_run(backend: str) -> dict[str, Any]:
        for run in runs:
            if run.get("packed_prefill_execution_backend") == backend:
                return run
        raise ValueError(f"missing packed prefill run for backend: {backend}")

    serial = _find_backend_run("serial_chunk_reuse")
    group = _find_backend_run("group_prefill_math")
    cuda = _find_backend_run("group_cuda_baseline")
    payload["group_vs_serial_gain_pct"] = compute_percent_gain(
        float(serial.get("tokens_per_s", 0.0)),
        float(group.get("tokens_per_s", 0.0)),
    )
    payload["cuda_vs_serial_gain_pct"] = compute_percent_gain(
        float(serial.get("tokens_per_s", 0.0)),
        float(cuda.get("tokens_per_s", 0.0)),
    )
    write_json(output_json, payload)
    return payload


def run_nsys_profiles(
    *,
    output_dir: Path,
    qwen_infer_bin: str,
    model_dir: str,
    requests_json: Path,
    nsys_bin: str | Path | None = None,
) -> dict[str, Any]:
    resolved_nsys = resolve_nsys_executable(nsys_bin)
    if resolved_nsys is None:
        payload = {"available": False, "status": "partial_verification", "profiles": []}
        write_json(output_dir / "nsys_summary.json", payload)
        return payload

    try:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            decode_workload_json = (
                MYTRUE_VLLM_ROOT
                / "tests"
                / "fixtures"
                / "validation"
                / "medium_single_decode.json"
            )
            normalized_requests_json = temp_dir / "decode_probe_requests.json"
            write_json(
                normalized_requests_json,
                _normalize_requests_payload_for_materialization(
                    read_json(decode_workload_json),
                ),
            )
            tokenized_requests_json = materialize_request_tokens(
                model_dir=model_dir,
                requests_json=normalized_requests_json,
                tokenize_script=(SCRIPT_DIR / "tokenize_qwen.py").resolve(),
            )
            steps_json = output_dir / "profiles" / "decode_eager_single_request.steps.json"
            profile = run_nsys_profile_capture(
                nsys_bin=resolved_nsys,
                output_dir=output_dir,
                profile_name="decode_eager_single_request",
                application_command=[
                    qwen_infer_bin,
                    "--model-dir",
                    model_dir,
                    "--requests-json",
                    str(tokenized_requests_json),
                    "--max-running-requests",
                    "1",
                    "--max-batch-tokens",
                    "32",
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
                    "--cuda-profiler-range",
                    "generation",
                    "--dump-steps-json",
                    str(steps_json),
                ],
            )
        payload = {
            "available": True,
            "status": "collected",
            "nsys_bin": str(resolved_nsys),
            "profiles": [profile],
        }
    except subprocess.CalledProcessError as exc:
        payload = {
            "available": True,
            "status": "failed",
            "nsys_bin": str(resolved_nsys),
            "profiles": [],
            "error": _extract_subprocess_error_text(exc),
        }
    write_json(output_dir / "nsys_summary.json", payload)
    return payload


def choose_best_stable_sweep_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    passed_results = [result for result in results if result.get("status") == "passed"]
    if not passed_results:
        raise ValueError("no passed sweep results were provided")
    return max(passed_results, key=lambda result: int(result["concurrency"]))


def split_requests_by_arrival_iteration(payload: dict[str, Any]) -> list[dict[str, Any]]:
    requests = payload.get("requests", [])
    grouped_requests: dict[int, list[dict[str, Any]]] = {}

    for request in requests:
        arrival_iteration = int(request.get("arrival_iteration", 0))
        grouped_requests.setdefault(arrival_iteration, []).append(request)

    return [
        {
            "arrival_iteration": arrival_iteration,
            "requests": grouped_requests[arrival_iteration],
        }
        for arrival_iteration in sorted(grouped_requests)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 13 resume metrics suite.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--qwen-infer-bin",
        default=MYTRUE_VLLM_ROOT / "build" / "Release" / "qwen_infer.exe",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-nsys", action="store_true")
    parser.add_argument("--nsys-bin")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    qwen_infer_bin = Path(args.qwen_infer_bin).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    environment = {
        "model_dir": str(model_dir),
        "precision": "FP16",
        "gpu_name": os.environ.get(
            "MYTRUE_VLLM_GPU_NAME", "NVIDIA GeForce RTX 3080 Ti"
        ),
    }

    stability_sweep = run_stability_sweep(
        output_dir=output_dir,
        model_dir=str(model_dir),
        qwen_infer_bin=qwen_infer_bin,
        concurrency_candidates=[4, 8, 10, 13],
    )
    stable_concurrency = int(stability_sweep["best"]["concurrency"])
    requests_json = (
        MYTRUE_VLLM_ROOT / "tests" / "fixtures" / "requests" / "mixed_short_long.json"
    ).resolve()
    paged_vs_continuous = run_paged_vs_continuous_benchmark(
        output_dir=output_dir,
        model_dir=str(model_dir),
        qwen_infer_bin=qwen_infer_bin,
        stable_concurrency=stable_concurrency,
    )
    continuous_vs_static = run_continuous_vs_static_benchmark(
        output_dir=output_dir,
        model_dir=str(model_dir),
        qwen_infer_bin=qwen_infer_bin,
        concurrency=stable_concurrency,
    )
    packed_prefill_modes = run_packed_prefill_modes(
        output_dir=output_dir,
        model_dir=str(model_dir),
        requests_json=requests_json,
        qwen_infer_bin=qwen_infer_bin,
    )
    if args.skip_nsys:
        nsys_summary = {"available": False, "status": "skipped", "profiles": []}
    else:
        nsys_summary = run_nsys_profiles(
            output_dir=output_dir,
            qwen_infer_bin=str(qwen_infer_bin),
            model_dir=str(model_dir),
            requests_json=requests_json,
            nsys_bin=args.nsys_bin,
        )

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
    (output_dir / "summary.md").write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
