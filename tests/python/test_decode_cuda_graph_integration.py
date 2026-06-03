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
                        "request_id": "short",
                        "token_ids": [1, 2, 3, 4],
                        "max_new_tokens": 4,
                    },
                    {
                        "request_id": "long",
                        "token_ids": [1] * 12,
                        "max_new_tokens": 5,
                        "arrival_iteration": 1,
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _run_cli(tmp_path: Path, decode_cuda_graph_mode: str) -> dict:
    requests_json = tmp_path / f"requests_{decode_cuda_graph_mode}.json"
    actual_json = tmp_path / f"actual_{decode_cuda_graph_mode}.json"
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
            "16",
            "--prefill-chunk-tokens",
            "8",
            "--decode-cuda-graph-mode",
            decode_cuda_graph_mode,
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
        cwd=_repo_root(),
    )

    return json.loads(actual_json.read_text(encoding="utf-8"))


@pytest.mark.integration
def test_decode_cuda_graph_cli_trace_fields_auto(tmp_path: Path) -> None:
    payload = _run_cli(tmp_path, "auto")
    iterations = payload["iterations"]
    assert iterations
    assert all("decode_cuda_graph_mode" in item for item in iterations)
    assert all("decode_cuda_graph_used" in item for item in iterations)
    assert all("decode_cuda_graph_cache_hit" in item for item in iterations)
    assert all("decode_cuda_graph_captured" in item for item in iterations)
    assert all("decode_cuda_graph_fallback_reason" in item for item in iterations)
    assert all("decode_cuda_graph_key_repr" in item for item in iterations)

    decode_only_iterations = [
        item for item in iterations if item["batch_kind"] == "decode-only"
    ]
    assert decode_only_iterations
    assert all(item["decode_cuda_graph_mode"] == "auto" for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_key_repr"] for item in decode_only_iterations)

    assert any(
        item["decode_cuda_graph_used"] is False
        and item["decode_cuda_graph_cache_hit"] is False
        and item["decode_cuda_graph_captured"] is False
        and item["decode_cuda_graph_fallback_reason"] == "warmup"
        for item in decode_only_iterations
    )
    assert any(
        item["decode_cuda_graph_used"] is True
        and item["decode_cuda_graph_cache_hit"] is False
        and item["decode_cuda_graph_captured"] is True
        and item["decode_cuda_graph_fallback_reason"] == ""
        for item in decode_only_iterations
    )
    assert any(
        item["decode_cuda_graph_used"] is True
        and item["decode_cuda_graph_cache_hit"] is True
        and item["decode_cuda_graph_captured"] is False
        and item["decode_cuda_graph_fallback_reason"] == ""
        for item in decode_only_iterations
    )


@pytest.mark.integration
def test_decode_cuda_graph_cli_trace_fields_off(tmp_path: Path) -> None:
    payload = _run_cli(tmp_path, "off")
    decode_only_iterations = [
        item for item in payload["iterations"] if item["batch_kind"] == "decode-only"
    ]
    assert decode_only_iterations
    assert all(item["decode_cuda_graph_mode"] == "off" for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_used"] is False for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_cache_hit"] is False for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_captured"] is False for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_fallback_reason"] == "" for item in decode_only_iterations)
    assert all(item["decode_cuda_graph_key_repr"] == "" for item in decode_only_iterations)
