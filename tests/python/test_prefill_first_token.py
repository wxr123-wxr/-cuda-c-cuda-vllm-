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
def test_prefill_first_token_matches_reference(tmp_path: Path) -> None:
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
            "--with",
            "torch",
            "--with",
            "safetensors",
            "python",
            "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir",
            model_dir,
            "--prompt-file",
            "mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt",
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
            "1",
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
            "1",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    reference = json.loads(ref_json.read_text(encoding="utf-8"))
    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    assert reference["steps"][0]["argmax_token_id"] == actual["steps"][0]["argmax_token_id"]
