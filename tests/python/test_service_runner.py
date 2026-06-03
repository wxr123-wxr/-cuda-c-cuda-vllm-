from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_run_inference_service_script_help_works() -> None:
    script = Path("mytrue_vllm/scripts/run_inference_service.py").resolve()

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--model-dir" in completed.stdout


def test_run_inference_service_help_mentions_service_engine_mode() -> None:
    script = Path("mytrue_vllm/scripts/run_inference_service.py").resolve()

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--service-engine-mode" in completed.stdout
    assert "oneshot" in completed.stdout
    assert "resident" in completed.stdout
