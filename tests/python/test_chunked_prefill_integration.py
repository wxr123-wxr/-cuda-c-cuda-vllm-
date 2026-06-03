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
def test_chunked_prefill_matches_reference(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    prefill_chunk_tokens = 3
    max_new_tokens = 4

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
            "--prefill-chunk-tokens",
            str(prefill_chunk_tokens),
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    token_payload = json.loads(tokens_json.read_text(encoding="utf-8"))
    reference = json.loads(ref_json.read_text(encoding="utf-8"))
    actual = json.loads(actual_json.read_text(encoding="utf-8"))

    expected_generated = [step["argmax_token_id"] for step in reference["steps"]]
    assert actual["generated_token_ids"] == expected_generated

    prefill_steps = [step for step in actual["steps"] if step["mode"] == "prefill"]
    assert len(prefill_steps) >= 2
    assert prefill_steps[-1]["processed_tokens"] == len(token_payload["token_ids"])

    prev_processed_tokens = 0
    for step in prefill_steps:
        advanced_tokens = step["processed_tokens"] - prev_processed_tokens
        assert 0 < advanced_tokens <= prefill_chunk_tokens
        prev_processed_tokens = step["processed_tokens"]
