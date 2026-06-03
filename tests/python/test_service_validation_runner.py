from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_run_inference_service_help_includes_e3_control_flags() -> None:
    script = Path("mytrue_vllm/scripts/run_inference_service.py").resolve()

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--queue-timeout-s" in completed.stdout
    assert "--max-service-requests" in completed.stdout
    assert "--max-prompt-tokens" in completed.stdout


def test_run_service_validation_script_exists_and_mentions_benchmark_entrypoint() -> None:
    script = Path("mytrue_vllm/scripts/run_service_validation.ps1").resolve()

    assert script.exists()
    content = script.read_text(encoding="utf-8")
    assert "benchmark_inference_service.py" in content
    assert "run_inference_service.py" in content
    assert "ServiceEngineMode" in content
    assert "--service-engine-mode" in content
