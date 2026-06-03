from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = (
    Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
)
REQUEST_FIXTURE = Path("mytrue_vllm/tests/fixtures/requests/mixed_short_long.json")


def _resolve_model_dir() -> str | None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    return model_dir


def _tokenize_request(model_dir: str, prompt_file: str, output_json: Path) -> dict:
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
            prompt_file,
            "--output-json",
            str(output_json),
        ],
        check=True,
    )
    return json.loads(output_json.read_text(encoding="utf-8"))


def _reference_generate(
    model_dir: str,
    tokens_json: Path,
    output_json: Path,
    max_new_tokens: int,
) -> list[int]:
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
            str(output_json),
            "--max-new-tokens",
            str(max_new_tokens),
        ],
        check=True,
    )
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    return [step["argmax_token_id"] for step in payload["steps"]]


@pytest.mark.integration
def test_continuous_batching_mixed_requests_match_independent_reference(
    tmp_path: Path,
) -> None:
    model_dir = _resolve_model_dir()
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    fixture = json.loads(REQUEST_FIXTURE.read_text(encoding="utf-8"))
    batch_requests = []
    expected_by_request: dict[str, list[int]] = {}
    short_request_id = "short"
    long_request_id = "long"

    for request in fixture["requests"]:
        request_id = request["request_id"]
        tokens_json = tmp_path / f"{request_id}_tokens.json"
        ref_json = tmp_path / f"{request_id}_reference.json"
        tokenized = _tokenize_request(model_dir, request["prompt_file"], tokens_json)
        expected_by_request[request_id] = _reference_generate(
            model_dir,
            tokens_json,
            ref_json,
            request["max_new_tokens"],
        )
        batch_requests.append(
            {
                "request_id": request_id,
                "token_ids": tokenized["token_ids"],
                "max_new_tokens": request["max_new_tokens"],
            }
        )

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual_batch.json"
    serial_json = tmp_path / "actual_batch_serial.json"
    cuda_json = tmp_path / "actual_batch_cuda.json"
    requests_json.write_text(
        json.dumps({"requests": batch_requests}, ensure_ascii=False, indent=2),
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
    actual_by_request = {item["request_id"]: item for item in actual["requests"]}
    assert set(actual_by_request) == set(expected_by_request)
    for request_id, expected_tokens in expected_by_request.items():
        assert actual_by_request[request_id]["generated_token_ids"] == expected_tokens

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
            "--packed-prefill-execution-mode",
            "serial",
            "--dump-steps-json",
            str(serial_json),
        ],
        check=True,
    )
    serial_actual = json.loads(serial_json.read_text(encoding="utf-8"))
    serial_by_request = {item["request_id"]: item for item in serial_actual["requests"]}
    assert set(serial_by_request) == set(expected_by_request)
    for request_id, expected_tokens in expected_by_request.items():
        assert serial_by_request[request_id]["generated_token_ids"] == expected_tokens
        assert serial_by_request[request_id]["generated_token_ids"] == actual_by_request[request_id][
            "generated_token_ids"
        ]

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
            "--packed-prefill-execution-mode",
            "cuda",
            "--dump-steps-json",
            str(cuda_json),
        ],
        check=True,
    )
    cuda_actual = json.loads(cuda_json.read_text(encoding="utf-8"))
    cuda_by_request = {item["request_id"]: item for item in cuda_actual["requests"]}
    assert set(cuda_by_request) == set(expected_by_request)
    for request_id, expected_tokens in expected_by_request.items():
        assert cuda_by_request[request_id]["generated_token_ids"] == expected_tokens
        assert cuda_by_request[request_id]["generated_token_ids"] == actual_by_request[request_id][
            "generated_token_ids"
        ]
        assert cuda_by_request[request_id]["generated_token_ids"] == serial_by_request[request_id][
            "generated_token_ids"
        ]

    iterations = actual["iterations"]
    assert any(
        short_request_id in iteration["decode_request_ids"]
        and any(chunk["request_id"] == long_request_id for chunk in iteration["prefill_chunks"])
        for iteration in iterations
    )
    execution_true_iterations = [
        iteration for iteration in iterations if iteration["packed_prefill_execution_used"] is True
    ]
    execution_false_iterations = [
        iteration for iteration in iterations if iteration["packed_prefill_execution_used"] is False
    ]
    assert execution_true_iterations
    assert execution_false_iterations
    assert all(
        iteration["packed_prefill_execution_backend"] == "group_prefill_math"
        and iteration["packed_prefill_group_execution_count"] > 0
        and iteration["packed_prefill_token_count"] > 0
        and iteration["packed_prefill_group_count"] > 0
        and iteration["prefill_chunk_count"] > 0
        and iteration["packed_prefill_device_path_enabled"] is False
        and iteration["kv_cache_device_mirror_used"] is False
        and iteration["device_bytes_h2d"] == 0
        and iteration["device_bytes_d2h"] == 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is False
        and iteration["batch_kind"] in {"prefill-only", "mixed"}
        for iteration in execution_true_iterations
    )
    assert all(
        iteration["packed_prefill_execution_backend"] == "group_prefill_math"
        and iteration["packed_prefill_group_execution_count"] == 0
        and iteration["packed_prefill_token_count"] == 0
        and iteration["packed_prefill_device_path_enabled"] is False
        and iteration["kv_cache_device_mirror_used"] is False
        and iteration["device_bytes_h2d"] == 0
        and iteration["device_bytes_d2h"] == 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is False
        for iteration in execution_false_iterations
    )

    serial_true_iterations = [
        iteration
        for iteration in serial_actual["iterations"]
        if iteration["packed_prefill_execution_used"] is True
    ]
    serial_false_iterations = [
        iteration
        for iteration in serial_actual["iterations"]
        if iteration["packed_prefill_execution_used"] is False
    ]
    assert serial_true_iterations
    assert serial_false_iterations
    assert all(
        iteration["packed_prefill_execution_backend"] == "serial_chunk_reuse"
        and iteration["packed_prefill_group_execution_count"] > 0
        and iteration["packed_prefill_token_count"] > 0
        and iteration["packed_prefill_group_count"] > 0
        and iteration["prefill_chunk_count"] > 0
        and iteration["packed_prefill_device_path_enabled"] is False
        and iteration["kv_cache_device_mirror_used"] is False
        and iteration["device_bytes_h2d"] == 0
        and iteration["device_bytes_d2h"] == 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is False
        and iteration["batch_kind"] in {"prefill-only", "mixed"}
        for iteration in serial_true_iterations
    )
    assert all(
        iteration["packed_prefill_execution_backend"] == "serial_chunk_reuse"
        and iteration["packed_prefill_group_execution_count"] == 0
        and iteration["packed_prefill_token_count"] == 0
        and iteration["packed_prefill_device_path_enabled"] is False
        and iteration["kv_cache_device_mirror_used"] is False
        and iteration["device_bytes_h2d"] == 0
        and iteration["device_bytes_d2h"] == 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is False
        for iteration in serial_false_iterations
    )

    cuda_true_iterations = [
        iteration
        for iteration in cuda_actual["iterations"]
        if iteration["packed_prefill_execution_used"] is True
    ]
    cuda_false_iterations = [
        iteration
        for iteration in cuda_actual["iterations"]
        if iteration["packed_prefill_execution_used"] is False
    ]
    assert cuda_true_iterations
    assert cuda_false_iterations
    assert all(
        iteration["packed_prefill_execution_backend"] == "group_cuda_baseline"
        and iteration["packed_prefill_group_execution_count"] > 0
        and iteration["packed_prefill_token_count"] > 0
        and iteration["packed_prefill_group_count"] > 0
        and iteration["prefill_chunk_count"] > 0
        and iteration["packed_prefill_device_path_enabled"] is True
        and iteration["kv_cache_device_mirror_used"] is True
        and iteration["device_bytes_h2d"] > 0
        and iteration["device_bytes_d2h"] > 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is True
        and iteration["batch_kind"] in {"prefill-only", "mixed"}
        for iteration in cuda_true_iterations
    )
    assert all(
        iteration["packed_prefill_execution_backend"] == "group_cuda_baseline"
        and iteration["packed_prefill_group_execution_count"] == 0
        and iteration["packed_prefill_token_count"] == 0
        and iteration["packed_prefill_device_path_enabled"] is False
        and iteration["kv_cache_device_mirror_used"] is False
        and iteration["device_bytes_h2d"] == 0
        and iteration["device_bytes_d2h"] == 0
        and iteration["device_transfer_bytes_are_lower_bounds"] is False
        for iteration in cuda_false_iterations
    )
