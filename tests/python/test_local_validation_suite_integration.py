from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = (
    REPO_ROOT / "mytrue_vllm/models/Qwen2.5-0.5B-Instruct"
).resolve()


@pytest.mark.integration
def test_local_validation_suite_generates_end_to_end_artifacts(
    tmp_path: Path,
) -> None:
    configured_model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if configured_model_dir:
        model_dir = Path(configured_model_dir).resolve()
    elif DEFAULT_MODEL_DIR.exists():
        model_dir = DEFAULT_MODEL_DIR
    else:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    script_path = (REPO_ROOT / "mytrue_vllm/scripts/verify_local_runtime.py").resolve()
    qwen_infer_bin = (REPO_ROOT / "mytrue_vllm/build/Release/qwen_infer.exe").resolve()
    run_cwd = tmp_path / "external_cwd"
    run_cwd.mkdir()

    subprocess.run(
        [
            "uv",
            "run",
            "--python",
            "3.12",
            "--no-project",
            "python",
            str(script_path),
            "--model-dir",
            str(model_dir),
            "--qwen-infer-bin",
            str(qwen_infer_bin),
            "--output-dir",
            str(tmp_path),
            "--skip-nsys",
        ],
        check=True,
        cwd=run_cwd,
    )

    workloads_json = tmp_path / "workloads.json"
    environment_json = tmp_path / "environment.json"
    nsys_json = tmp_path / "nsys_summary.json"
    summary_json = tmp_path / "summary.json"
    summary_md = tmp_path / "summary.md"
    memory_json = tmp_path / "memory_samples.json"

    assert workloads_json.exists()
    assert environment_json.exists()
    assert nsys_json.exists()
    assert summary_json.exists()
    assert summary_md.exists()
    assert memory_json.exists()

    workloads_payload = json.loads(workloads_json.read_text(encoding="utf-8"))
    workloads = workloads_payload["workloads"]
    assert workloads
    assert any(item["name"] == "single_request_decode" for item in workloads)
    assert any(item["tokens_per_s"] >= 0 for item in workloads)

    memory_payload = json.loads(memory_json.read_text(encoding="utf-8"))
    assert "samples" in memory_payload
    assert "summary" in memory_payload

    environment_payload = json.loads(environment_json.read_text(encoding="utf-8"))
    assert environment_payload["gpu_name"]
    if memory_payload["samples"]:
        assert environment_payload["gpu_name"] == memory_payload["samples"][0]["gpu_name"]

    nsys_summary = json.loads(nsys_json.read_text(encoding="utf-8"))
    assert nsys_summary["status"] in {"ready", "partial_verification"}

    summary_payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert "environment" in summary_payload
    assert "resume_mapping" in summary_payload
