from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_protocol_module():
    module_path = Path("mytrue_vllm/service/engine_protocol.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_engine_protocol_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_submit_batch_message_preserves_request_ids_and_limits() -> None:
    protocol = _load_protocol_module()

    payload = protocol.build_submit_batch_message(
        batch_id="batch-0",
        requests=[
            {
                "request_id": "req-0",
                "token_ids": [1, 2, 3],
                "max_new_tokens": 4,
            }
        ],
        engine_config={
            "max_running_requests": 8,
            "max_batch_tokens": 256,
            "prefill_chunk_tokens": 128,
            "kv_cache_backend": "paged",
        },
    )

    assert payload["type"] == "submit_batch"
    assert payload["batch_id"] == "batch-0"
    assert payload["requests"][0]["request_id"] == "req-0"
    assert payload["requests"][0]["token_ids"] == [1, 2, 3]
    assert payload["engine_config"]["kv_cache_backend"] == "paged"


def test_parse_worker_message_accepts_worker_ready_and_batch_finished() -> None:
    protocol = _load_protocol_module()

    ready = protocol.parse_worker_message(
        '{"type":"worker_ready","worker_pid":1234}'
    )
    finished = protocol.parse_worker_message(
        '{"type":"batch_finished","batch_id":"batch-0","result":{"requests":[]}}'
    )

    assert ready["type"] == "worker_ready"
    assert ready["worker_pid"] == 1234
    assert finished["type"] == "batch_finished"
    assert finished["batch_id"] == "batch-0"


def test_parse_worker_message_rejects_unknown_message_type() -> None:
    protocol = _load_protocol_module()

    with pytest.raises(ValueError):
        protocol.parse_worker_message('{"type":"mystery"}')

