from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_predicted_decode_trace_matches_actual(tmp_path: Path) -> None:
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
                        "request_id": "boundary",
                        "token_ids": [1] * 16,
                        "max_new_tokens": 2,
                    }
                ]
            },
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
            "1",
            "--max-batch-tokens",
            "16",
            "--prefill-chunk-tokens",
            "16",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    decode_traces = [
        item
        for iteration in payload["iterations"]
        for item in iteration.get("decode_metadata_traces", [])
    ]
    assert decode_traces
    assert all(item["prediction_matches_actual"] for item in decode_traces)
    assert any(item["reservation_added_block"] for item in decode_traces)
