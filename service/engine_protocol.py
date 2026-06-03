from __future__ import annotations

import json
from typing import Any


_WORKER_MESSAGE_TYPES = {
    "worker_ready",
    "batch_started",
    "request_event",
    "batch_finished",
    "batch_failed",
    "worker_fatal",
}


def build_submit_batch_message(
    *,
    batch_id: str,
    requests: list[dict[str, Any]],
    engine_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "submit_batch",
        "batch_id": batch_id,
        "requests": requests,
        "engine_config": engine_config,
    }


def build_shutdown_message() -> dict[str, str]:
    return {"type": "shutdown"}


def encode_message(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def parse_worker_message(line: str) -> dict[str, Any]:
    payload = json.loads(line)
    message_type = str(payload.get("type", ""))
    if message_type not in _WORKER_MESSAGE_TYPES:
        raise ValueError(f"unsupported worker message type: {message_type}")
    return payload

