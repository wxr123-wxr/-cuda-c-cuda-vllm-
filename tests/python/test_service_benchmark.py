from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_service_benchmark_module():
    module_path = Path(
        "mytrue_vllm/scripts/benchmark_inference_service.py"
    ).resolve()
    spec = importlib.util.spec_from_file_location(
        "service_benchmark_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_workload_supports_prompt_and_prompt_file(tmp_path: Path) -> None:
    module = _load_service_benchmark_module()
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("prompt from file", encoding="utf-8")
    workload_json = tmp_path / "workload.json"
    workload_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "inline-0",
                        "prompt": "inline prompt",
                        "max_new_tokens": 2,
                        "stream": False,
                    },
                    {
                        "request_id": "file-0",
                        "prompt_file": str(prompt_file),
                        "max_new_tokens": 3,
                        "stream": True,
                        "delay_ms": 25,
                    },
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    requests = module.load_workload(workload_json)

    assert [item["request_id"] for item in requests] == ["inline-0", "file-0"]
    assert requests[0]["prompt"] == "inline prompt"
    assert requests[1]["prompt"] == "prompt from file"
    assert requests[1]["stream"] is True
    assert requests[1]["delay_ms"] == 25


def test_summarize_results_computes_service_level_percentiles() -> None:
    module = _load_service_benchmark_module()

    summary = module.summarize_results(
        request_results=[
            {
                "request_id": "req-0",
                "stream": False,
                "success": True,
                "generated_token_count": 4,
                "total_latency_ms": 80.0,
                "stream_ttft_ms": None,
            },
            {
                "request_id": "req-1",
                "stream": True,
                "success": True,
                "generated_token_count": 5,
                "total_latency_ms": 120.0,
                "stream_ttft_ms": 30.0,
            },
            {
                "request_id": "req-2",
                "stream": True,
                "success": False,
                "generated_token_count": 0,
                "total_latency_ms": 200.0,
                "stream_ttft_ms": None,
            },
        ],
        total_wall_time_ms=1000.0,
    )

    assert summary["requests_total"] == 3
    assert summary["requests_succeeded"] == 2
    assert summary["requests_failed"] == 1
    assert summary["requests_streaming"] == 2
    assert summary["requests_non_streaming"] == 1
    assert summary["total_generated_tokens"] == 9
    assert summary["request_throughput_rps"] == 2.0
    assert summary["output_tokens_per_s"] == 9.0
    assert summary["latency_ms_p50"] == 120.0
    assert summary["latency_ms_p95"] == 200.0
    assert summary["stream_ttft_ms_p50"] == 30.0
    assert summary["stream_ttft_ms_p95"] == 30.0


def test_execute_sync_request_converts_timeout_into_failed_result(monkeypatch) -> None:
    module = _load_service_benchmark_module()

    def fake_post_json(url: str, payload: dict[str, object], timeout_s: float):
        raise TimeoutError("timed out")

    monkeypatch.setattr(module, "_post_json", fake_post_json)

    result = module.execute_sync_request(
        base_url="http://127.0.0.1:18080",
        entry={
            "request_id": "req-timeout",
            "prompt": "hello",
            "max_new_tokens": 2,
            "stream": False,
        },
        timeout_s=5.0,
    )

    assert result["success"] is False
    assert result["status_code"] == 0
    assert "timed out" in result["error_message"]
    assert result["generated_token_count"] == 0


def test_fetch_stable_service_metrics_waits_for_terminal_snapshot(monkeypatch) -> None:
    module = _load_service_benchmark_module()
    observed_calls: list[int] = []
    snapshots = iter(
        [
            {
                "requests_total": 4,
                "requests_inflight": 4,
                "requests_completed": 0,
                "requests_failed": 0,
                "requests_cancelled": 0,
                "requests_timeout": 0,
                "requests_rejected": 0,
            },
            {
                "requests_total": 4,
                "requests_inflight": 0,
                "requests_completed": 4,
                "requests_failed": 0,
                "requests_cancelled": 0,
                "requests_timeout": 0,
                "requests_rejected": 0,
            },
        ]
    )

    def fake_fetch_service_metrics(base_url: str, timeout_s: float):
        observed_calls.append(1)
        return next(snapshots)

    monkeypatch.setattr(module, "fetch_service_metrics", fake_fetch_service_metrics)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)

    metrics = module.fetch_stable_service_metrics(
        base_url="http://127.0.0.1:18080",
        timeout_s=5.0,
        expected_terminal_requests=4,
        settle_timeout_s=1.0,
    )

    assert metrics["requests_inflight"] == 0
    assert metrics["requests_completed"] == 4
    assert len(observed_calls) == 2


def test_main_writes_requests_service_metrics_and_summary_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_service_benchmark_module()
    report_calls: list[dict[str, object]] = []

    def fake_load_workload(path: Path):
        assert path == (tmp_path / "workload.json")
        return [
            {
                "request_id": "req-0",
                "prompt": "hello",
                "max_new_tokens": 2,
                "stream": False,
                "delay_ms": 0,
            },
            {
                "request_id": "req-1",
                "prompt": "world",
                "max_new_tokens": 3,
                "stream": True,
                "delay_ms": 20,
            },
        ]

    def fake_run_workload(*, base_url: str, workload, timeout_s: float):
        assert base_url == "http://127.0.0.1:18080"
        assert timeout_s == 15.0
        assert [item["request_id"] for item in workload] == ["req-0", "req-1"]
        return (
            [
                {
                    "request_id": "req-0",
                    "stream": False,
                    "success": True,
                    "generated_token_count": 2,
                    "generated_token_ids": [11, 12],
                    "total_latency_ms": 10.0,
                    "stream_ttft_ms": None,
                    "status_code": 200,
                },
                {
                    "request_id": "req-1",
                    "stream": True,
                    "success": True,
                    "generated_token_count": 3,
                    "generated_token_ids": [21, 22, 23],
                    "total_latency_ms": 20.0,
                    "stream_ttft_ms": 8.0,
                    "status_code": 200,
                },
            ],
            200.0,
        )

    def fake_fetch_stable_service_metrics(
        *,
        base_url: str,
        timeout_s: float,
        expected_terminal_requests: int,
        settle_timeout_s: float = 2.0,
    ):
        assert base_url == "http://127.0.0.1:18080"
        assert timeout_s == 15.0
        assert expected_terminal_requests == 2
        assert settle_timeout_s == 2.0
        return {"requests_total": 2, "requests_completed": 2}

    def fake_write_summary_artifacts(**kwargs):
        report_calls.append(kwargs)

    monkeypatch.setattr(module, "load_workload", fake_load_workload)
    monkeypatch.setattr(module, "run_workload", fake_run_workload)
    monkeypatch.setattr(
        module,
        "fetch_stable_service_metrics",
        fake_fetch_stable_service_metrics,
    )
    monkeypatch.setattr(module, "write_summary_artifacts", fake_write_summary_artifacts)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_inference_service.py",
            "--base-url",
            "http://127.0.0.1:18080",
            "--workload-json",
            str(tmp_path / "workload.json"),
            "--output-dir",
            str(tmp_path / "out"),
            "--timeout-s",
            "15",
            "--service-engine-mode",
            "resident",
        ],
    )

    module.main()

    output_dir = tmp_path / "out"
    requests_path = output_dir / "requests.json"
    metrics_path = output_dir / "service_metrics.json"

    assert requests_path.exists()
    assert metrics_path.exists()
    assert json.loads(requests_path.read_text(encoding="utf-8"))["requests"][1][
        "request_id"
    ] == "req-1"
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {
        "requests_total": 2,
        "requests_completed": 2,
    }
    assert report_calls
    assert report_calls[0]["output_dir"] == output_dir
    assert report_calls[0]["environment"]["service_engine_mode"] == "resident"
