from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
MYTRUE_VLLM_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * ratio))
    return round(float(ordered[index]), 3)


def resolve_prompt(entry: dict[str, Any], base_dir: Path) -> str:
    prompt = entry.get("prompt")
    if isinstance(prompt, str) and prompt:
        return prompt

    prompt_file = entry.get("prompt_file")
    if not isinstance(prompt_file, str) or not prompt_file:
        raise ValueError("each workload entry must contain prompt or prompt_file")

    prompt_path = Path(prompt_file)
    if not prompt_path.is_absolute():
        prompt_path = (base_dir / prompt_path).resolve()
    return prompt_path.read_text(encoding="utf-8")


def load_workload(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    requests = payload.get("requests", [])
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(requests):
        if not isinstance(entry, dict):
            raise ValueError(f"workload request at index {index} must be an object")
        normalized.append(
            {
                "request_id": str(entry.get("request_id", f"service-{index:02d}")),
                "prompt": resolve_prompt(entry, path.parent),
                "max_new_tokens": int(entry.get("max_new_tokens", 1)),
                "stream": bool(entry.get("stream", False)),
                "delay_ms": int(entry.get("delay_ms", 0)),
            }
        )
    return normalized


def _post_json(url: str, payload: dict[str, Any], timeout_s: float):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout_s)


def _read_http_error(exc: urllib.error.HTTPError) -> tuple[int, str]:
    body = exc.read().decode("utf-8", errors="replace")
    if not body:
        return int(exc.code), exc.reason
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return int(exc.code), body
    detail = payload.get("detail", body)
    return int(exc.code), str(detail)


def execute_sync_request(
    *,
    base_url: str,
    entry: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "prompt": entry["prompt"],
        "max_new_tokens": entry["max_new_tokens"],
        "stream": False,
        "request_id": entry["request_id"],
    }
    start = time.perf_counter()
    try:
        with _post_json(f"{base_url}/generate", payload, timeout_s) as response:
            status_code = int(getattr(response, "status", 200))
            response_payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        status_code, error_message = _read_http_error(exc)
        return {
            "request_id": entry["request_id"],
            "stream": False,
            "success": False,
            "status_code": status_code,
            "generated_token_ids": [],
            "generated_token_count": 0,
            "text": "",
            "error_message": error_message,
            "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "stream_ttft_ms": None,
        }
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        return {
            "request_id": entry["request_id"],
            "stream": False,
            "success": False,
            "status_code": 0,
            "generated_token_ids": [],
            "generated_token_count": 0,
            "text": "",
            "error_message": str(exc),
            "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "stream_ttft_ms": None,
        }

    generated_token_ids = list(response_payload.get("generated_token_ids", []))
    return {
        "request_id": str(response_payload.get("request_id", entry["request_id"])),
        "stream": False,
        "success": status_code < 400,
        "status_code": status_code,
        "generated_token_ids": generated_token_ids,
        "generated_token_count": len(generated_token_ids),
        "text": str(response_payload.get("text", "")),
        "error_message": None,
        "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
        "stream_ttft_ms": None,
    }


def execute_stream_request(
    *,
    base_url: str,
    entry: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "prompt": entry["prompt"],
        "max_new_tokens": entry["max_new_tokens"],
        "stream": True,
        "request_id": entry["request_id"],
    }
    start = time.perf_counter()
    first_event_time: float | None = None
    generated_token_ids: list[int] = []
    last_payload: dict[str, Any] | None = None
    final_state = "unknown"

    try:
        with _post_json(f"{base_url}/generate", payload, timeout_s) as response:
            status_code = int(getattr(response, "status", 200))
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                content = line[len("data:") :].strip()
                if not content:
                    continue
                try:
                    event_payload = json.loads(content)
                except json.JSONDecodeError:
                    continue
                if first_event_time is None:
                    first_event_time = time.perf_counter()
                last_payload = event_payload
                phase = str(event_payload.get("phase") or event_payload.get("state") or "")
                if phase:
                    final_state = phase
                emitted_token_id = event_payload.get("emitted_token_id")
                if isinstance(emitted_token_id, int) and emitted_token_id >= 0:
                    generated_token_ids.append(emitted_token_id)
    except urllib.error.HTTPError as exc:
        status_code, error_message = _read_http_error(exc)
        return {
            "request_id": entry["request_id"],
            "stream": True,
            "success": False,
            "status_code": status_code,
            "generated_token_ids": [],
            "generated_token_count": 0,
            "text": "",
            "error_message": error_message,
            "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "stream_ttft_ms": None,
        }
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        return {
            "request_id": entry["request_id"],
            "stream": True,
            "success": False,
            "status_code": 0,
            "generated_token_ids": [],
            "generated_token_count": 0,
            "text": "",
            "error_message": str(exc),
            "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "stream_ttft_ms": None,
        }

    success = final_state == "finished"
    error_message: str | None = None
    if not success and last_payload is not None:
        error_message = str(
            last_payload.get("error_message")
            or last_payload.get("finish_reason")
            or final_state
        )

    return {
        "request_id": str(
            (last_payload or {}).get("request_id", entry["request_id"])
        ),
        "stream": True,
        "success": success,
        "status_code": status_code,
        "generated_token_ids": generated_token_ids,
        "generated_token_count": len(generated_token_ids),
        "text": "",
        "error_message": error_message,
        "total_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
        "stream_ttft_ms": (
            None
            if first_event_time is None
            else round((first_event_time - start) * 1000.0, 3)
        ),
    }


def fetch_service_metrics(base_url: str, timeout_s: float) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def _terminal_request_count(metrics: dict[str, Any]) -> int:
    return (
        int(metrics.get("requests_completed", 0))
        + int(metrics.get("requests_failed", 0))
        + int(metrics.get("requests_cancelled", 0))
        + int(metrics.get("requests_timeout", 0))
        + int(metrics.get("requests_rejected", 0))
    )


def fetch_stable_service_metrics(
    *,
    base_url: str,
    timeout_s: float,
    expected_terminal_requests: int,
    settle_timeout_s: float = 2.0,
) -> dict[str, Any]:
    deadline = time.perf_counter() + max(settle_timeout_s, 0.0)
    last_metrics = fetch_service_metrics(base_url, timeout_s)

    while time.perf_counter() <= deadline:
        inflight = int(last_metrics.get("requests_inflight", 0))
        terminal_requests = _terminal_request_count(last_metrics)
        if inflight == 0 and terminal_requests >= expected_terminal_requests:
            return last_metrics
        time.sleep(0.05)
        last_metrics = fetch_service_metrics(base_url, timeout_s)

    return last_metrics


def _execute_entry(
    *,
    base_url: str,
    entry: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    delay_ms = int(entry.get("delay_ms", 0))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)
    if bool(entry.get("stream", False)):
        return execute_stream_request(
            base_url=base_url,
            entry=entry,
            timeout_s=timeout_s,
        )
    return execute_sync_request(
        base_url=base_url,
        entry=entry,
        timeout_s=timeout_s,
    )


def run_workload(
    *,
    base_url: str,
    workload: list[dict[str, Any]],
    timeout_s: float,
) -> tuple[list[dict[str, Any]], float]:
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, len(workload))) as executor:
        futures = [
            executor.submit(
                _execute_entry,
                base_url=base_url,
                entry=entry,
                timeout_s=timeout_s,
            )
            for entry in workload
        ]
        request_results = [future.result() for future in futures]
    total_wall_time_ms = round((time.perf_counter() - start) * 1000.0, 3)
    return request_results, total_wall_time_ms


def summarize_results(
    *,
    request_results: list[dict[str, Any]],
    total_wall_time_ms: float,
) -> dict[str, Any]:
    total_requests = len(request_results)
    succeeded = [item for item in request_results if bool(item.get("success", False))]
    failed = [item for item in request_results if not bool(item.get("success", False))]
    streaming = [item for item in request_results if bool(item.get("stream", False))]
    non_streaming = [item for item in request_results if not bool(item.get("stream", False))]
    total_generated_tokens = sum(
        int(item.get("generated_token_count", 0)) for item in succeeded
    )
    latency_values = [
        float(item.get("total_latency_ms", 0.0)) for item in request_results
    ]
    stream_ttft_values = [
        float(item["stream_ttft_ms"])
        for item in streaming
        if item.get("success") and item.get("stream_ttft_ms") is not None
    ]
    succeeded_count = len(succeeded)

    return {
        "requests_total": total_requests,
        "requests_succeeded": succeeded_count,
        "requests_failed": len(failed),
        "requests_streaming": len(streaming),
        "requests_non_streaming": len(non_streaming),
        "success_rate": (
            0.0 if total_requests == 0 else round(succeeded_count / total_requests, 4)
        ),
        "total_generated_tokens": total_generated_tokens,
        "total_wall_time_ms": round(total_wall_time_ms, 3),
        "request_throughput_rps": (
            0.0
            if total_wall_time_ms <= 0.0
            else round(succeeded_count * 1000.0 / total_wall_time_ms, 3)
        ),
        "output_tokens_per_s": (
            0.0
            if total_wall_time_ms <= 0.0
            else round(total_generated_tokens * 1000.0 / total_wall_time_ms, 3)
        ),
        "latency_ms_p50": _percentile(latency_values, 0.50),
        "latency_ms_p95": _percentile(latency_values, 0.95),
        "stream_ttft_ms_p50": _percentile(stream_ttft_values, 0.50),
        "stream_ttft_ms_p95": _percentile(stream_ttft_values, 0.95),
    }


def write_summary_artifacts(
    *,
    output_dir: Path,
    environment: dict[str, Any],
    workload_summary: dict[str, Any],
    service_metrics: dict[str, Any],
    request_results: list[dict[str, Any]],
) -> None:
    from render_service_benchmark_report import (
        build_summary_payload,
        render_summary_markdown,
        write_json as report_write_json,
    )

    report_write_json(output_dir / "environment.json", environment)
    report_write_json(output_dir / "workload_summary.json", workload_summary)
    summary = build_summary_payload(
        environment=environment,
        workload_summary=workload_summary,
        service_metrics=service_metrics,
        request_results=request_results,
    )
    report_write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(
        render_summary_markdown(summary),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the mytrue_vllm inference service.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--workload-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--gpu-name", default="")
    parser.add_argument("--service-engine-mode", default="resident")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    workload_path = Path(args.workload_json).resolve()
    workload = load_workload(workload_path)
    request_results, total_wall_time_ms = run_workload(
        base_url=args.base_url.rstrip("/"),
        workload=workload,
        timeout_s=args.timeout_s,
    )
    service_metrics = fetch_stable_service_metrics(
        base_url=args.base_url.rstrip("/"),
        timeout_s=args.timeout_s,
        expected_terminal_requests=len(request_results),
    )
    workload_summary = summarize_results(
        request_results=request_results,
        total_wall_time_ms=total_wall_time_ms,
    )

    write_json(output_dir / "workload.json", {"requests": workload})
    write_json(output_dir / "requests.json", {"requests": request_results})
    write_json(output_dir / "service_metrics.json", service_metrics)

    environment = {
        "base_url": args.base_url.rstrip("/"),
        "model_dir": args.model_dir,
        "gpu_name": args.gpu_name or os.environ.get("MYTRUE_VLLM_GPU_NAME", "unknown"),
        "service_engine_mode": args.service_engine_mode,
    }
    write_summary_artifacts(
        output_dir=output_dir,
        environment=environment,
        workload_summary=workload_summary,
        service_metrics=service_metrics,
        request_results=request_results,
    )


if __name__ == "__main__":
    main()
