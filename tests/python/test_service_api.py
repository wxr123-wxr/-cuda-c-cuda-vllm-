from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient


def _load_api_module():
    module_path = Path("mytrue_vllm/service/api.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_api_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeService:
    def health_snapshot(self):
        return {"ok": True, "engine_mode": "resident", "worker_ready": True}

    def generate_sync(self, request):
        return {
            "request_id": request.request_id or "generated-0",
            "text": "hello",
            "generated_token_ids": [11, 12],
            "ttft_ms": 1.0,
            "tpot_ms": 0.5,
            "total_latency_ms": 2.0,
        }

    def generate_stream(self, request):
        yield {"request_id": request.request_id or "generated-0", "phase": "prefill"}
        yield {"request_id": request.request_id or "generated-0", "phase": "finished"}

    def metrics_snapshot(self):
        return {"requests_total": 1, "requests_inflight": 0}

    def get_request_status(self, request_id: str):
        if request_id == "missing":
            return None
        return {
            "request_id": request_id,
            "state": "decode",
            "generated_token_ids": [11],
            "finish_reason": None,
            "error_message": None,
            "queue_wait_ms": 1.0,
            "ttft_ms": 2.0,
            "total_latency_ms": 3.0,
        }

    def cancel_request(self, request_id: str):
        if request_id == "missing":
            return None
        return {
            "request_id": request_id,
            "accepted": True,
            "state": "cancelled",
            "detail": "queued request cancelled",
        }


def test_generate_returns_json_response() -> None:
    api = _load_api_module()
    app = api.create_app(service=_FakeService())
    client = TestClient(app)

    response = client.post(
        "/generate",
        json={"prompt": "hello", "max_new_tokens": 4, "stream": False},
    )

    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    assert response.json()["generated_token_ids"] == [11, 12]


def test_generate_stream_returns_sse_frames() -> None:
    api = _load_api_module()
    app = api.create_app(service=_FakeService())
    client = TestClient(app)

    with client.stream(
        "POST",
        "/generate",
        json={"prompt": "hello", "max_new_tokens": 4, "stream": True},
    ) as response:
        body = "".join(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk for chunk in response.iter_text())

    assert response.status_code == 200
    assert "data:" in body
    assert "\"phase\": \"prefill\"" in body
    assert "\"phase\": \"finished\"" in body


def test_healthz_and_metrics_endpoints() -> None:
    api = _load_api_module()
    app = api.create_app(service=_FakeService())
    client = TestClient(app)

    assert client.get("/healthz").json() == {
        "ok": True,
        "engine_mode": "resident",
        "worker_ready": True,
    }
    assert client.get("/metrics").json() == {"requests_total": 1, "requests_inflight": 0}


def test_request_status_and_cancel_endpoints() -> None:
    api = _load_api_module()
    app = api.create_app(service=_FakeService())
    client = TestClient(app)

    status_response = client.get("/requests/req-0")
    cancel_response = client.post("/requests/req-0/cancel")

    assert status_response.status_code == 200
    assert status_response.json()["state"] == "decode"
    assert cancel_response.status_code == 200
    assert cancel_response.json()["state"] == "cancelled"


def test_request_status_and_cancel_return_404_for_missing_request() -> None:
    api = _load_api_module()
    app = api.create_app(service=_FakeService())
    client = TestClient(app)

    assert client.get("/requests/missing").status_code == 404
    assert client.post("/requests/missing/cancel").status_code == 404
