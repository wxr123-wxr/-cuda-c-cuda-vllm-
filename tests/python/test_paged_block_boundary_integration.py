from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = (
    Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
)
BLOCK_TOKENS = 16
MAX_NEW_TOKENS = 16


@pytest.mark.integration
def test_paged_block_boundary_growth(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    tokens_json = tmp_path / "tokens.json"
    requests_json = tmp_path / "requests.json"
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

    token_payload = json.loads(tokens_json.read_text(encoding="utf-8"))
    prompt_len = len(token_payload["token_ids"])
    assert prompt_len > BLOCK_TOKENS

    expected_prefill_blocks = math.ceil(prompt_len / BLOCK_TOKENS)
    expected_final_seq_len = prompt_len + MAX_NEW_TOKENS - 1
    expected_final_blocks = math.ceil(expected_final_seq_len / BLOCK_TOKENS)
    assert expected_final_blocks > expected_prefill_blocks

    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "boundary",
                        "token_ids": token_payload["token_ids"],
                        "max_new_tokens": MAX_NEW_TOKENS,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "1",
            "--max-batch-tokens",
            str(prompt_len),
            "--prefill-chunk-tokens",
            str(prompt_len),
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    request = actual["requests"][0]
    assert request["request_id"] == "boundary"
    assert len(request["steps"]) == MAX_NEW_TOKENS
    assert request["steps"][0]["mode"] == "prefill"
    assert request["steps"][0]["kv_cache_seq_len"] == prompt_len
    assert request["steps"][0]["kv_cache_logical_block_count"] == expected_prefill_blocks
    assert request["steps"][-1]["mode"] == "decode"
    assert request["steps"][-1]["kv_cache_seq_len"] == expected_final_seq_len
    assert request["steps"][-1]["kv_cache_logical_block_count"] == expected_final_blocks

    decode_traces = [
        trace
        for iteration in actual.get("iterations", [])
        for trace in iteration.get("decode_metadata_traces", [])
    ]
    assert decode_traces
    assert all(trace["prediction_matches_actual"] for trace in decode_traces)
    assert any(trace["reservation_added_block"] for trace in decode_traces)
    assert decode_traces[-1]["actual_kv_seq_len"] == expected_final_seq_len
    assert len(decode_traces[-1]["actual_block_table"]) == expected_final_blocks
