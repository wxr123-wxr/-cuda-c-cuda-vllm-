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
