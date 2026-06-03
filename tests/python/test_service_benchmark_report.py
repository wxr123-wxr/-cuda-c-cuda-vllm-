from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_service_benchmark_report_module():
    module_path = Path(
        "mytrue_vllm/scripts/render_service_benchmark_report.py"
    ).resolve()
    spec = importlib.util.spec_from_file_location(
        "service_benchmark_report_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_summary_payload_includes_service_and_request_sections() -> None:
    module = _load_service_benchmark_report_module()

    summary = module.build_summary_payload(
        environment={
            "base_url": "http://127.0.0.1:18080",
            "model_dir": "Qwen2.5-1.5B-Instruct",
            "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
            "service_engine_mode": "resident",
        },
        workload_summary={
            "requests_total": 4,
            "requests_succeeded": 4,
            "output_tokens_per_s": 18.0,
            "latency_ms_p50": 80.0,
            "stream_ttft_ms_p50": 25.0,
        },
        service_metrics={"requests_total": 4, "requests_completed": 4},
        request_results=[
            {
                "request_id": "req-0",
                "stream": False,
                "success": True,
                "generated_token_count": 2,
                "total_latency_ms": 60.0,
            }
        ],
    )

    assert set(summary) >= {
        "environment",
        "workload_summary",
        "service_metrics",
        "request_results",
        "resume_mapping",
    }
    assert summary["service_metrics"]["requests_completed"] == 4
    assert summary["request_results"][0]["request_id"] == "req-0"
    assert summary["environment"]["service_engine_mode"] == "resident"


def test_render_summary_markdown_contains_required_sections() -> None:
    module = _load_service_benchmark_report_module()

    markdown = module.render_summary_markdown(
        module.build_summary_payload(
            environment={
                "base_url": "http://127.0.0.1:18080",
                "model_dir": "Qwen2.5-1.5B-Instruct",
                "gpu_name": "NVIDIA GeForce RTX 3080 Ti",
                "service_engine_mode": "resident",
            },
            workload_summary={
                "requests_total": 4,
                "requests_succeeded": 4,
                "request_throughput_rps": 2.0,
                "output_tokens_per_s": 18.0,
                "latency_ms_p50": 80.0,
                "latency_ms_p95": 120.0,
                "stream_ttft_ms_p50": 25.0,
            },
            service_metrics={
                "requests_total": 4,
                "requests_completed": 4,
                "requests_failed": 0,
            },
            request_results=[
                {
                    "request_id": "req-0",
                    "stream": False,
                    "success": True,
                    "generated_token_count": 2,
                    "total_latency_ms": 60.0,
                }
            ],
        )
    )

    assert "环境摘要" in markdown
    assert "服务级核心结果" in markdown
    assert "服务端计数器" in markdown
    assert "请求级摘要" in markdown
    assert "项目表述映射建议" in markdown
    assert "resident" in markdown
