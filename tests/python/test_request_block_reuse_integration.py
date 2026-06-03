from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = (
    Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()
)
REQUEST_FIXTURE = Path("mytrue_vllm/tests/fixtures/requests/interleaved_arrival.json")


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
def test_finished_request_releases_blocks_for_late_request_reuse(tmp_path: Path) -> None:
    model_dir = _resolve_model_dir()
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    fixture = json.loads(REQUEST_FIXTURE.read_text(encoding="utf-8"))
    batch_requests = []
    expected_by_request: dict[str, list[int]] = {}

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
                "arrival_iteration": request["arrival_iteration"],
            }
        )

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual_batch.json"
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
    for request_id, expected_tokens in expected_by_request.items():
        assert actual_by_request[request_id]["generated_token_ids"] == expected_tokens

    early_released_blocks = [
        block
        for iteration in actual["iterations"]
        for release in iteration.get("released_blocks", [])
        if release["request_id"] == "early-short"
        for block in release["physical_blocks"]
    ]
    assert early_released_blocks

    late_prefill_blocks = [
        block
        for iteration in actual["iterations"]
        for chunk in iteration["prefill_chunks"]
        if chunk["request_id"] == "late-short"
        for block in chunk.get("physical_blocks", [])
    ]
    assert late_prefill_blocks
    assert set(early_released_blocks) & set(late_prefill_blocks)

    late_first_iteration = min(
        iteration["iteration"]
        for iteration in actual["iterations"]
        if any(chunk["request_id"] == "late-short" for chunk in iteration["prefill_chunks"])
    )
    assert late_first_iteration >= 1

    assert all(
        trace["prediction_matches_actual"]
        for iteration in actual["iterations"]
        for trace in iteration.get("decode_metadata_traces", [])
    )
