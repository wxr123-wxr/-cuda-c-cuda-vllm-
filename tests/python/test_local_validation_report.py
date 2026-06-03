from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_render_validation_report_module():
    module_path = Path("mytrue_vllm/scripts/render_validation_report.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "render_validation_report_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_summary_payload_includes_resume_mapping_groups() -> None:
    render_validation_report = _load_render_validation_report_module()

    payload = render_validation_report.build_summary_payload(
        environment={"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
        workloads={
            "model": "Qwen2.5-0.5B-Instruct",
            "tokens_per_s": 123.4,
            "ttft_ms": 45.6,
            "tpot_ms": 7.8,
        },
        memory={
            "summary": {
                "baseline_memory_mb": 2048,
                "peak_memory_mb": 6144,
                "final_memory_mb": 3072,
            }
        },
        nsys={"cuda_graph_evidence": True},
    )

    resume_mapping = payload["resume_mapping"]

    assert set(resume_mapping) == {
        "verified_locally",
        "adjusted_wording",
        "not_verifiable_as_written",
    }
    assert any("Qwen2.5-0.5B" in item for item in resume_mapping["verified_locally"])
    assert any(
        all(token in item for token in ("123.4", "45.6", "7.8", "6144"))
        for item in resume_mapping["verified_locally"]
    )
    assert any("A100 80G" in item for item in resume_mapping["not_verifiable_as_written"])


def test_render_summary_markdown_contains_required_sections() -> None:
    render_validation_report = _load_render_validation_report_module()

    summary = render_validation_report.build_summary_payload(
        environment={"gpu_name": "NVIDIA GeForce RTX 3080 Ti"},
        workloads={
            "model": "Qwen2.5-0.5B-Instruct",
            "tokens_per_s": 123.4,
            "ttft_ms": 45.6,
            "tpot_ms": 7.8,
        },
        memory={
            "summary": {
                "baseline_memory_mb": 2048,
                "peak_memory_mb": 6144,
                "final_memory_mb": 3072,
            }
        },
        nsys={"cuda_graph_evidence": True},
    )

    markdown = render_validation_report.render_summary_markdown(summary)

    assert "环境摘要" in markdown
    assert "核心结果" in markdown
    assert "项目表述映射建议" in markdown
