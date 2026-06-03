from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bin_path() -> str:
    return os.environ.get(
        "MYTRUE_VLLM_BIN",
        str(_repo_root() / "build" / "Release" / "qwen_infer.exe"),
    )


def _model_dir() -> Path:
    return _repo_root() / "tests" / "fixtures" / "toy_qwen"


@pytest.mark.integration
def test_prefill_cuda_graph_cli_trace_fields_auto(tmp_path: Path) -> None:
    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {"request_id": "a", "token_ids": [1] * 16, "max_new_tokens": 1},
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            _bin_path(),
            "--model-dir",
            str(_model_dir()),
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "1",
            "--max-batch-tokens",
            "4",
            "--prefill-chunk-tokens",
            "4",
            "--prefill-cuda-graph-mode",
            "auto",
            "--packed-prefill-cuda-graph-mode",
            "off",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=_repo_root(),
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    iterations = payload["iterations"]
    assert iterations
    assert all("prefill_cuda_graph_mode" in item for item in iterations)
    assert all("prefill_cuda_graph_used" in item for item in iterations)
    assert all("prefill_cuda_graph_cache_hit" in item for item in iterations)
    assert all("prefill_cuda_graph_captured" in item for item in iterations)
    assert all("prefill_cuda_graph_fallback_reason" in item for item in iterations)
    assert all("prefill_cuda_graph_key_repr" in item for item in iterations)

    prefill_only_iterations = [
        item for item in iterations if item["batch_kind"] == "prefill-only"
    ]
    assert prefill_only_iterations
    assert all(item["prefill_cuda_graph_mode"] == "auto" for item in prefill_only_iterations)
    assert all(
        item["packed_prefill_cuda_graph_mode"] == "off"
        for item in prefill_only_iterations
    )
    assert all(item["packed_prefill_group_count"] == 0 for item in prefill_only_iterations)
    assert any(
        item["prefill_cuda_graph_used"] is False
        and item["prefill_cuda_graph_cache_hit"] is False
        and item["prefill_cuda_graph_captured"] is False
        and item["prefill_cuda_graph_fallback_reason"] == "warmup"
        and item["prefill_cuda_graph_key_repr"] != ""
        for item in prefill_only_iterations
    )
    assert any(
        item["prefill_cuda_graph_used"] is True
        and item["prefill_cuda_graph_cache_hit"] is False
        and item["prefill_cuda_graph_captured"] is True
        and item["prefill_cuda_graph_fallback_reason"] == ""
        and item["prefill_cuda_graph_key_repr"] != ""
        for item in prefill_only_iterations
    )
    assert any(
        item["prefill_cuda_graph_used"] is True
        and item["prefill_cuda_graph_cache_hit"] is True
        and item["prefill_cuda_graph_captured"] is False
        and item["prefill_cuda_graph_fallback_reason"] == ""
        and item["prefill_cuda_graph_key_repr"] != ""
        for item in prefill_only_iterations
    )
