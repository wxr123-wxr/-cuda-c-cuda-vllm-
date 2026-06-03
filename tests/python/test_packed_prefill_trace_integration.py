from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_packed_prefill_trace_exposes_group_shape_and_execution_usage(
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
    requests_by_id = {item["request_id"]: item for item in actual["requests"]}
    assert all("packed_prefill_execution_used" in iteration for iteration in actual["iterations"])
    assert all(
        "packed_prefill_execution_backend" in iteration for iteration in actual["iterations"]
    )
    assert all(
        "packed_prefill_cuda_kernel_variant" in iteration
        for iteration in actual["iterations"]
    )
    assert all(
        "packed_prefill_cuda_kernel_fallback_reason" in iteration
        for iteration in actual["iterations"]
    )
    assert all(
        "packed_prefill_group_execution_count" in iteration for iteration in actual["iterations"]
    )
    assert all("packed_prefill_token_count" in iteration for iteration in actual["iterations"])
    assert all(
        "packed_prefill_device_path_enabled" in iteration
        for iteration in actual["iterations"]
    )
    assert all(
        "kv_cache_device_mirror_used" in iteration for iteration in actual["iterations"]
    )
    assert all("device_bytes_h2d" in iteration for iteration in actual["iterations"])
    assert all("device_bytes_d2h" in iteration for iteration in actual["iterations"])
    assert all(
        "device_transfer_bytes_are_lower_bounds" in iteration
        for iteration in actual["iterations"]
    )
    target_iteration = next(
        (
            iteration
            for iteration in actual["iterations"]
            if iteration["packed_prefill_execution_used"] is True
        ),
        None,
    )
    zero_execution_iteration = next(
        (
            iteration
            for iteration in actual["iterations"]
            if iteration["packed_prefill_execution_used"] is False
        ),
        None,
    )

    assert target_iteration is not None
    assert zero_execution_iteration is not None
    assert target_iteration["packed_prefill_execution_backend"] == "group_prefill_math"
    assert zero_execution_iteration["packed_prefill_execution_backend"] == "group_prefill_math"
    assert target_iteration["packed_prefill_cuda_kernel_variant"] == "not_applicable"
    assert target_iteration["packed_prefill_cuda_kernel_fallback_reason"] == ""
    assert zero_execution_iteration["packed_prefill_cuda_kernel_variant"] == "not_applicable"
    assert zero_execution_iteration["packed_prefill_cuda_kernel_fallback_reason"] == ""
    assert target_iteration["packed_prefill_device_path_enabled"] is False
    assert target_iteration["kv_cache_device_mirror_used"] is False
    assert target_iteration["device_bytes_h2d"] == 0
    assert target_iteration["device_bytes_d2h"] == 0
    assert target_iteration["device_transfer_bytes_are_lower_bounds"] is False
    assert zero_execution_iteration["packed_prefill_device_path_enabled"] is False
    assert zero_execution_iteration["kv_cache_device_mirror_used"] is False
    assert zero_execution_iteration["device_bytes_h2d"] == 0
    assert zero_execution_iteration["device_bytes_d2h"] == 0
    assert zero_execution_iteration["device_transfer_bytes_are_lower_bounds"] is False
    assert target_iteration["packed_prefill_group_count"] == 1
    assert target_iteration["packed_prefill_segment_count"] == 2
    assert len(target_iteration["packed_prefill_groups"]) == 1
    assert target_iteration["packed_prefill_execution_used"] is True
    assert target_iteration["packed_prefill_group_execution_count"] == 1
    assert target_iteration["packed_prefill_token_count"] == 12
    assert zero_execution_iteration["packed_prefill_group_execution_count"] == 0
    assert zero_execution_iteration["packed_prefill_token_count"] == 0

    group = target_iteration["packed_prefill_groups"][0]
    segments = group["segments"]

    assert group["packed_token_count"] == 12
    assert [segment["request_id"] for segment in segments] == ["short", "long"]
    assert (
        target_iteration["packed_prefill_token_count"]
        == sum(item["packed_token_count"] for item in target_iteration["packed_prefill_groups"])
    )

    short_prefill_steps = [
        step for step in requests_by_id["short"]["steps"] if step["mode"] == "prefill"
    ]
    long_prefill_steps = [
        step for step in requests_by_id["long"]["steps"] if step["mode"] == "prefill"
    ]
    assert short_prefill_steps
    assert long_prefill_steps
    assert all(step["attention_backend"] == "paged_prefill" for step in short_prefill_steps)
    assert all(step["attention_backend"] == "paged_prefill" for step in long_prefill_steps)
