from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = (
    Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
)


@pytest.mark.integration
@pytest.mark.parametrize("max_new_tokens", [2, 4])
def test_paged_decode_matches_reference(tmp_path: Path, max_new_tokens: int) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    tokens_json = tmp_path / "tokens.json"
    ref_json = tmp_path / "reference.json"
    actual_json = tmp_path / "actual.json"

    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "transformers",
            "python",
            "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir",
            model_dir,
            "--prompt-file",
            "mytrue_vllm/tests/fixtures/prompts/block_boundary.txt",
            "--output-json",
            str(tokens_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "transformers",
            "--with",
            "torch",
            "--with",
            "safetensors",
            "python",
            "mytrue_vllm/scripts/hf_reference_generate.py",
            "--model-dir",
            model_dir,
            "--tokens-json",
            str(tokens_json),
            "--output-json",
            str(ref_json),
            "--max-new-tokens",
            str(max_new_tokens),
        ],
        check=True,
    )
    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            str(max_new_tokens),
            "--kv-cache-backend",
            "paged",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "python",
            "mytrue_vllm/scripts/compare_next_token.py",
            "--expected",
            str(ref_json),
            "--actual",
            str(actual_json),
        ],
        check=True,
    )

    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    assert actual["steps"][0]["attention_backend"] == "dense"
    for step in actual["steps"][1:]:
        assert step["attention_backend"] == "paged"
