from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bin_path() -> str:
    return os.environ.get(
        "MYTRUE_VLLM_BIN",
        str(_repo_root() / "build" / "Release" / "qwen_infer.exe"),
    )


def _fixture_dir(tmp_path: Path) -> Path:
    fixture_dir = tmp_path / "toy_llama"
    repo_root = _repo_root()
    subprocess.run(
        [
            "uv",
            "run",
            "--python",
            "3.12",
            "--no-project",
            "--with",
            "numpy",
            "--with",
            "torch",
            "--with",
            "safetensors",
            "python",
            str(repo_root / "scripts" / "create_toy_llama_fixture.py"),
            "--output-dir",
            str(fixture_dir),
        ],
        check=True,
        cwd=repo_root,
    )
    return fixture_dir


@pytest.mark.integration
def test_toy_llama_cli_path_produces_non_empty_steps(tmp_path: Path) -> None:
    fixture_dir = _fixture_dir(tmp_path)
    tokens_json = tmp_path / "toy_llama_tokens.json"
    actual_json = tmp_path / "toy_llama_actual.json"
    tokens_json.write_text(
        json.dumps({"token_ids": [1, 2, 3, 4]}, indent=2), encoding="utf-8"
    )

    subprocess.run(
        [
            _bin_path(),
            "--model-dir",
            str(fixture_dir),
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            "1",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert payload["generated_token_ids"]
    assert payload["steps"]
    assert all("attention_backend" in step for step in payload["steps"])
