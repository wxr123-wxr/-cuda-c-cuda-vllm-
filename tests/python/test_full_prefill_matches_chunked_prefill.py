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
def test_full_prefill_matches_chunked_prefill(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    max_new_tokens = 4
    prefill_chunk_tokens = 3

    tokens_json = tmp_path / "tokens.json"
    full_json = tmp_path / "full.json"
    chunked_json = tmp_path / "chunked.json"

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
            str(full_json),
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
            str(chunked_json),
        ],
        check=True,
    )

    token_payload = json.loads(tokens_json.read_text(encoding="utf-8"))
    full_actual = json.loads(full_json.read_text(encoding="utf-8"))
    chunked_actual = json.loads(chunked_json.read_text(encoding="utf-8"))

    assert full_actual["generated_token_ids"] == chunked_actual["generated_token_ids"]

    full_prefill_steps = [step for step in full_actual["steps"] if step["mode"] == "prefill"]
    chunked_prefill_steps = [step for step in chunked_actual["steps"] if step["mode"] == "prefill"]

    assert len(full_prefill_steps) == 1
    assert len(chunked_prefill_steps) >= 2
    assert full_prefill_steps[0]["processed_tokens"] == len(token_payload["token_ids"])
    assert chunked_prefill_steps[-1]["processed_tokens"] == len(token_payload["token_ids"])
    assert full_prefill_steps[0]["argmax_token_id"] == chunked_prefill_steps[-1]["argmax_token_id"]

    prev_processed_tokens = 0
    for step in chunked_prefill_steps:
        assert step["attention_backend"] == "paged_prefill"
        advanced_tokens = step["processed_tokens"] - prev_processed_tokens
        assert 0 < advanced_tokens <= prefill_chunk_tokens
        prev_processed_tokens = step["processed_tokens"]
