import json
import subprocess
from pathlib import Path


def test_compare_script_reports_first_mismatch(tmp_path: Path) -> None:
    expected = {
        "steps": [
            {"step": 0, "argmax_token_id": 101},
            {"step": 1, "argmax_token_id": 202},
        ]
    }
    actual = {
        "steps": [
            {"step": 0, "argmax_token_id": 101},
            {"step": 1, "argmax_token_id": 999},
        ]
    }

    expected_path = tmp_path / "expected.json"
    actual_path = tmp_path / "actual.json"
    expected_path.write_text(json.dumps(expected), encoding="utf-8")
    actual_path.write_text(json.dumps(actual), encoding="utf-8")

    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "python",
            "mytrue_vllm/scripts/compare_next_token.py",
            "--expected",
            str(expected_path),
            "--actual",
            str(actual_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "step=1 expected=202 actual=999" in result.stdout
