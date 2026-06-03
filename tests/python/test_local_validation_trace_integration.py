from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest


EXPECTED_REQUEST_VALIDATION_KEYS = {
    "admitted",
    "admission_time_us",
    "first_token_time_us",
    "finish_time_us",
    "ttft_us",
    "tpot_us",
    "generated_token_count",
}


@pytest.mark.integration
def test_local_validation_trace_exposes_batch_and_request_telemetry(
    tmp_path: Path,
) -> None:
    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "decode-heavy",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 3,
                    },
                    {
                        "request_id": "prefill-heavy",
                        "token_ids": [1] * 12,
                        "max_new_tokens": 2,
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            str(Path("mytrue_vllm/build/Release/qwen_infer.exe")),
            "--model-dir",
            str(Path("mytrue_vllm/tests/fixtures/toy_qwen")),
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

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert "validation_summary" in payload

    summary = payload["validation_summary"]
    assert summary["batch_duration_us"] > 0
    assert summary["peak_active_physical_block_count"] > 0
    assert summary["peak_live_token_count"] > 0
    assert (
        summary["peak_active_block_capacity_tokens"]
        >= summary["peak_live_token_count"]
    )
    assert summary["peak_slack_token_count"] >= 0
    assert summary["runtime_block_allocation_count"] > 0

    for request in payload["requests"]:
        assert "validation" in request
        validation = request["validation"]
        assert set(validation) == EXPECTED_REQUEST_VALIDATION_KEYS
        assert validation["admitted"] is True
        assert validation["generated_token_count"] == len(request["generated_token_ids"])
        assert validation["admission_time_us"] >= summary["batch_start_time_us"]
        assert validation["finish_time_us"] >= validation["admission_time_us"]
        assert validation["ttft_us"] >= 0
        assert validation["tpot_us"] >= 0

    for iteration in payload["iterations"]:
        assert iteration["iteration_execute_duration_us"] > 0
        assert (
            iteration["paged_kv_active_block_capacity_tokens"]
            >= iteration["paged_kv_live_token_count"]
        )
        assert iteration["paged_kv_slack_token_count"] >= 0
