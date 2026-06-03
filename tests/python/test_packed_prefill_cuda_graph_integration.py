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


def _write_requests_json(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "left",
                        "token_ids": [1] * 12,
                        "max_new_tokens": 1,
                    },
                    {
                        "request_id": "right",
                        "token_ids": [2] * 12,
                        "max_new_tokens": 1,
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _run_cli(tmp_path: Path, packed_prefill_cuda_graph_mode: str) -> dict:
    requests_json = tmp_path / f"requests_{packed_prefill_cuda_graph_mode}.json"
    actual_json = tmp_path / f"actual_{packed_prefill_cuda_graph_mode}.json"
    _write_requests_json(requests_json)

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
            "2",
            "--max-batch-tokens",
            "8",
            "--prefill-chunk-tokens",
            "4",
            "--prefill-cuda-graph-mode",
            "off",
            "--packed-prefill-execution-mode",
            "cuda",
            "--packed-prefill-cuda-graph-mode",
            packed_prefill_cuda_graph_mode,
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=_repo_root(),
    )

    return json.loads(actual_json.read_text(encoding="utf-8"))


@pytest.mark.integration
def test_packed_prefill_cuda_graph_cli_trace_fields_auto(tmp_path: Path) -> None:
    payload = _run_cli(tmp_path, "auto")
    iterations = payload["iterations"]
    assert iterations
    assert all("packed_prefill_cuda_graph_mode" in item for item in iterations)
    assert all("packed_prefill_cuda_graph_used" in item for item in iterations)
    assert all("packed_prefill_cuda_graph_cache_hit" in item for item in iterations)
    assert all("packed_prefill_cuda_graph_captured" in item for item in iterations)
    assert all("packed_prefill_cuda_graph_fallback_reason" in item for item in iterations)
    assert all("packed_prefill_cuda_graph_key_repr" in item for item in iterations)

    packed_prefill_iterations = [
        item
        for item in iterations
        if item["batch_kind"] == "prefill-only"
        and item["packed_prefill_group_count"] > 0
        and item["packed_prefill_execution_backend"] == "group_cuda_baseline"
    ]
    assert packed_prefill_iterations
    assert all(item["prefill_cuda_graph_mode"] == "off" for item in packed_prefill_iterations)
    assert all(
        item["packed_prefill_cuda_graph_mode"] == "auto"
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_execution_used"] is True
        and item["packed_prefill_device_path_enabled"] is True
        for item in packed_prefill_iterations
    )
    assert all(item["packed_prefill_cuda_graph_key_repr"] for item in packed_prefill_iterations)

    assert any(
        item["packed_prefill_cuda_graph_used"] is False
        and item["packed_prefill_cuda_graph_cache_hit"] is False
        and item["packed_prefill_cuda_graph_captured"] is False
        and item["packed_prefill_cuda_graph_fallback_reason"] == "warmup"
        for item in packed_prefill_iterations
    )
    assert any(
        item["packed_prefill_cuda_graph_used"] is True
        and item["packed_prefill_cuda_graph_cache_hit"] is False
        and item["packed_prefill_cuda_graph_captured"] is True
        and item["packed_prefill_cuda_graph_fallback_reason"] == ""
        for item in packed_prefill_iterations
    )
    assert any(
        item["packed_prefill_cuda_graph_used"] is True
        and item["packed_prefill_cuda_graph_cache_hit"] is True
        and item["packed_prefill_cuda_graph_captured"] is False
        and item["packed_prefill_cuda_graph_fallback_reason"] == ""
        for item in packed_prefill_iterations
    )


@pytest.mark.integration
def test_packed_prefill_cuda_graph_cli_trace_fields_off(tmp_path: Path) -> None:
    payload = _run_cli(tmp_path, "off")
    packed_prefill_iterations = [
        item
        for item in payload["iterations"]
        if item["batch_kind"] == "prefill-only"
        and item["packed_prefill_group_count"] > 0
        and item["packed_prefill_execution_backend"] == "group_cuda_baseline"
    ]
    assert packed_prefill_iterations
    assert all(
        item["packed_prefill_cuda_graph_mode"] == "off"
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_cuda_graph_used"] is False
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_cuda_graph_cache_hit"] is False
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_cuda_graph_captured"] is False
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_cuda_graph_fallback_reason"] == ""
        for item in packed_prefill_iterations
    )
    assert all(
        item["packed_prefill_cuda_graph_key_repr"] == ""
        for item in packed_prefill_iterations
    )
