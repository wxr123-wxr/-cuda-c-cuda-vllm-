from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
REQUEST_FIXTURE = Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json")


@pytest.mark.integration
def test_gpuworker_metadata_trace_exposes_transfer_stats(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests = json.loads(REQUEST_FIXTURE.read_text(encoding="utf-8"))
    payload = {"requests": []}
    for item in requests["requests"]:
        payload["requests"].append(
            {
                "request_id": item["request_id"],
                "token_ids": [1, 2, 3, 4] if item["request_id"] == "short" else [1] * 12,
                "max_new_tokens": item["max_new_tokens"],
                "arrival_iteration": item.get("arrival_iteration", 0),
            }
        )

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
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
    iterations = actual["iterations"]
    assert iterations
    assert [item["batch_kind"] for item in iterations] == [
        "prefill-only",
        "mixed",
        "decode-only",
    ]
    assert [item["decode_request_ids"] for item in iterations] == [
        [],
        ["short"],
        ["long"],
    ]
    assert [item["prefill_chunk_count"] for item in iterations] == [2, 1, 0]
    assert [item["decode_request_count"] for item in iterations] == [0, 1, 1]
    assert [item["metadata_copy_count"] for item in iterations] == [13, 18, 8]
    assert all("metadata_bytes" in item for item in iterations)
    assert all("metadata_copy_count" in item for item in iterations)
    assert all("decode_request_count" in item for item in iterations)
    assert all("prefill_chunk_count" in item for item in iterations)
    assert all("full_prefill_count" in item for item in iterations)
    assert all("chunked_prefill_count" in item for item in iterations)
    assert all(item["decode_request_count"] == len(item["decode_request_ids"]) for item in iterations)
    assert all(item["prefill_chunk_count"] == len(item["prefill_chunks"]) for item in iterations)
    assert all(
        item["full_prefill_count"] + item["chunked_prefill_count"] == item["prefill_chunk_count"]
        for item in iterations
    )
    assert all(
        "prefill_mode" in chunk
        for item in iterations
        for chunk in item["prefill_chunks"]
    )
    assert all(
        chunk["prefill_mode"] in {"full", "chunked"}
        for item in iterations
        for chunk in item["prefill_chunks"]
    )
    assert all(item["metadata_bytes"] > 0 for item in iterations)
    assert any(item["metadata_bytes"] > 0 for item in iterations)
    assert any(item["metadata_copy_count"] >= 4 for item in iterations)
    assert any(item["device_buffer_resized"] for item in iterations)
    assert all("packed_prefill_execution_used" in item for item in iterations)
    assert all("packed_prefill_group_execution_count" in item for item in iterations)
    assert all("packed_prefill_token_count" in item for item in iterations)
    assert all("packed_prefill_group_count" in item for item in iterations)
    assert all("packed_prefill_segment_count" in item for item in iterations)
    assert all("packed_prefill_groups" in item for item in iterations)
    packed_iterations = [
        item for item in iterations if item["packed_prefill_group_count"] > 0
    ]
    non_packed_iterations = [
        item for item in iterations if item["packed_prefill_group_count"] == 0
    ]
    assert packed_iterations
    assert non_packed_iterations
    assert all(item["packed_prefill_execution_used"] is True for item in packed_iterations)
    assert all(item["packed_prefill_group_execution_count"] > 0 for item in packed_iterations)
    assert all(item["packed_prefill_token_count"] > 0 for item in packed_iterations)
    assert all(item["packed_prefill_execution_used"] is False for item in non_packed_iterations)
    assert all(
        item["packed_prefill_group_execution_count"] == 0 for item in non_packed_iterations
    )
    assert all(item["packed_prefill_token_count"] == 0 for item in non_packed_iterations)
    assert any(
        item["packed_prefill_execution_used"] is False
        and item["packed_prefill_group_execution_count"] == 0
        and item["packed_prefill_token_count"] == 0
        and item["packed_prefill_group_count"] == 0
        for item in iterations
    )
    assert all(
        item["packed_prefill_segment_count"]
        == sum(len(group["segments"]) for group in item["packed_prefill_groups"])
        for item in iterations
    )
    assert all(
        item["packed_prefill_token_count"]
        == sum(group["packed_token_count"] for group in item["packed_prefill_groups"])
        for item in iterations
    )
