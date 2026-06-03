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


def test_render_summary_markdown_mentions_single_request_proxy_mode_when_present() -> None:
    module = _load_resume_report_module()

    markdown = module.render_summary_markdown(
        {
            "environment": {"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
            "summary_metrics": {
                "model": "Qwen2.5-1.5B-Instruct",
                "tokens_per_s": 22.5,
                "ttft_ms": 280.0,
                "tpot_ms": 33.0,
                "peak_memory_mb": 9728,
            },
            "paged_vs_continuous": {
                "comparison_mode": "single_request_proxy",
                "proxy_request_id": "resume-00",
                "fallback_reason": "GenerateBatch currently requires the paged kv cache backend",
            },
            "resume_mapping": {
                "verified_locally": ["ok"],
                "adjusted_wording": ["revise"],
                "not_verifiable_as_written": ["a100"],
            },
        }
    )

    assert "single_request_proxy" in markdown
    assert "resume-00" in markdown


def test_render_summary_markdown_contains_required_sections() -> None:
    module = _load_resume_report_module()

    markdown = module.render_summary_markdown(
        {
            "environment": {"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
            "summary_metrics": {
                "model": "Qwen2.5-1.5B-Instruct",
                "tokens_per_s": 22.5,
                "ttft_ms": 280.0,
                "tpot_ms": 33.0,
                "peak_memory_mb": 9728,
            },
            "resume_mapping": {
                "verified_locally": ["ok"],
                "adjusted_wording": ["revise"],
                "not_verifiable_as_written": ["a100"],
            },
        }
    )

    assert "\u73af\u5883\u6458\u8981" in markdown
    assert "\u6838\u5fc3\u7ed3\u679c" in markdown
    assert "\u9879\u76ee\u8868\u8ff0\u6620\u5c04\u5efa\u8bae" in markdown


def test_render_summary_markdown_includes_nsys_findings_when_present() -> None:
    module = _load_resume_report_module()

    markdown = module.render_summary_markdown(
        {
            "environment": {"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
            "summary_metrics": {
                "model": "Qwen2.5-1.5B-Instruct",
                "tokens_per_s": 22.5,
                "ttft_ms": 280.0,
                "tpot_ms": 33.0,
                "peak_memory_mb": 9728,
            },
            "nsys_summary": {
                "status": "collected",
                "profiles": [
                    {
                        "name": "decode_eager_single_request",
                        "analysis": {
                            "cuda_api": {
                                "cudaMemcpyAsync": {"time_pct": 84.7},
                            },
                            "cuda_mem_time": {
                                "host_to_device_pct": 97.2,
                            },
                            "kernel_exec": {
                                "launch_bound_examples": [
                                    {
                                        "kernel_name": "tiny_kernel",
                                        "api_to_kernel_ratio": 6.0,
                                    }
                                ]
                            },
                            "osrt": {"available": False, "reason": "empty_or_not_traced"},
                        },
                    }
                ],
            },
            "resume_mapping": {
                "verified_locally": ["ok"],
                "adjusted_wording": ["revise"],
                "not_verifiable_as_written": ["a100"],
            },
        }
    )

    assert "Nsight Systems" in markdown
    assert "cudaMemcpyAsync" in markdown
    assert "84.7" in markdown
    assert "tiny_kernel" in markdown
