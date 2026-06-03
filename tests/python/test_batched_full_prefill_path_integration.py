from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_batched_full_prefill_path_exposes_full_and_chunked_trace_fields(
    tmp_path: Path,
) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "short",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 2,
                    },
                    {
                        "request_id": "long",
                        "token_ids": [1] * 12,
                        "max_new_tokens": 2,
                    },
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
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
            "2",
            "--max-batch-tokens",
            "16",
            "--prefill-chunk-tokens",
            "8",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    first_iteration = actual["iterations"][0]
    requests_by_id = {item["request_id"]: item for item in actual["requests"]}

    assert first_iteration["batch_kind"] == "prefill-only"
    assert first_iteration["prefill_chunk_count"] == 2
    assert first_iteration["full_prefill_count"] == 1
    assert first_iteration["chunked_prefill_count"] == 1
    assert first_iteration["packed_prefill_group_count"] == 1
    assert first_iteration["packed_prefill_segment_count"] == 2
    assert first_iteration["packed_prefill_execution_used"] is True
    assert first_iteration["packed_prefill_execution_backend"] == "group_prefill_math"
    assert first_iteration["packed_prefill_group_execution_count"] == 1
    assert first_iteration["packed_prefill_token_count"] == 12

    chunks_by_request = {
        chunk["request_id"]: chunk for chunk in first_iteration["prefill_chunks"]
    }
    assert chunks_by_request["short"]["prefill_mode"] == "full"
    assert chunks_by_request["short"]["chunk_start"] == 0
    assert chunks_by_request["short"]["chunk_end"] == 4
    assert chunks_by_request["long"]["prefill_mode"] == "chunked"
    assert chunks_by_request["long"]["chunk_start"] == 0
    assert chunks_by_request["long"]["chunk_end"] == 8

    short_prefill_steps = [
        step for step in requests_by_id["short"]["steps"] if step["mode"] == "prefill"
    ]
    long_prefill_steps = [
        step for step in requests_by_id["long"]["steps"] if step["mode"] == "prefill"
    ]
    assert len(short_prefill_steps) == 1
    assert short_prefill_steps[0]["attention_backend"] == "paged_prefill"
    assert short_prefill_steps[0]["processed_tokens"] == 4
    assert len(long_prefill_steps) == 2
    assert all(step["attention_backend"] == "paged_prefill" for step in long_prefill_steps)
    assert long_prefill_steps[0]["processed_tokens"] == 8
    assert first_iteration["packed_prefill_token_count"] == sum(
        group["packed_token_count"] for group in first_iteration["packed_prefill_groups"]
    )
