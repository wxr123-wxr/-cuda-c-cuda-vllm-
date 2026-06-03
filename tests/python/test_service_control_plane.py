from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path


def _load_api_module():
    module_path = Path("mytrue_vllm/service/api.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_api_control_plane_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_schemas_module():
    module_path = Path("mytrue_vllm/service/schemas.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_schemas_control_plane_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inference_service_can_cancel_queued_request(monkeypatch, tmp_path: Path) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        max_batch_size=4,
        max_wait_ms=10_000,
        work_dir=tmp_path / "service_runs",
    )
    try:
        assert hasattr(service, "cancel_request"), "cancel_request should exist"
        assert hasattr(service, "get_request_status"), "get_request_status should exist"

        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="queued-cancel",
        )
        ctx = service._submit_request(request)
        result = service.cancel_request(ctx.request_id)

        assert result["accepted"] is True
        status = service.get_request_status(ctx.request_id)
        assert status["state"] == "cancelled"
    finally:
        service.close()


def test_inference_service_times_out_queued_request(monkeypatch, tmp_path: Path) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        max_batch_size=4,
        max_wait_ms=10_000,
        queue_timeout_s=0.02,
        work_dir=tmp_path / "service_runs",
    )
    try:
        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="queue-timeout",
        )
        service._submit_request(request)

        deadline = time.time() + 1.0
        status = None
        while time.time() < deadline:
            status = service.get_request_status("queue-timeout")
            if status is not None and status["state"] == "timeout":
                break
            time.sleep(0.01)

        assert status is not None
        assert status["state"] == "timeout"
    finally:
        service.close()


def test_inference_service_rejects_over_limit_prompt(monkeypatch, tmp_path: Path) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3, 4])

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        max_prompt_tokens=2,
        work_dir=tmp_path / "service_runs",
    )
    try:
        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="too-long",
        )
        ctx = service._submit_request(request)

        assert ctx.state == "rejected"
        assert ctx.finish_reason == "max_prompt_tokens_exceeded"
        metrics = service.metrics_snapshot()
        assert metrics["requests_rejected"] == 1
    finally:
        service.close()


def test_inference_service_running_cancel_is_truthful_non_preemptive(
    monkeypatch, tmp_path: Path
) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    started = threading.Event()
    release = threading.Event()

    def fake_run_batch_and_stream_events(**kwargs):
        ctx = kwargs["contexts"][0]
        ctx.mark_admitted(100)
        ctx.mark_running_phase("decode", 120)
        started.set()
        release.wait(timeout=1.0)
        ctx.mark_finished(200, finish_reason="completed")

    monkeypatch.setattr(api, "run_batch_and_stream_events", fake_run_batch_and_stream_events)

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        max_batch_size=1,
        max_wait_ms=0,
        work_dir=tmp_path / "service_runs",
    )
    try:
        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="running-cancel",
        )
        service._submit_request(request)
        assert started.wait(timeout=1.0) is True

        result = service.cancel_request("running-cancel")

        assert result["accepted"] is False
        assert result["state"] == "decode"
    finally:
        release.set()
        service.close()


def test_generate_sync_raises_when_request_is_cancelled_while_queued(
    monkeypatch, tmp_path: Path
) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        max_batch_size=4,
        max_wait_ms=10_000,
        work_dir=tmp_path / "service_runs",
    )
    try:
        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="queued-sync-cancel",
        )

        outcome: dict[str, str] = {}

        def runner() -> None:
            try:
                service.generate_sync(request)
            except RuntimeError as exc:
                outcome["error"] = str(exc)

        thread = threading.Thread(target=runner)
        thread.start()
        deadline = time.time() + 1.0
        while time.time() < deadline:
            status = service.get_request_status("queued-sync-cancel")
            if status is not None and status["state"] == "queued":
                break
            time.sleep(0.01)

        service.cancel_request("queued-sync-cancel")
        thread.join(timeout=1.0)

        assert outcome["error"] == "client_cancelled"
    finally:
        service.close()


def test_inference_service_resident_mode_starts_and_closes_worker_client(
    monkeypatch, tmp_path: Path
) -> None:
    api = _load_api_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    created_clients: list[object] = []

    class FakeResidentWorkerClient:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.started = False
            self.closed = False
            created_clients.append(self)

        def start(self) -> None:
            self.started = True

        def close(self) -> None:
            self.closed = True

        def is_ready(self) -> bool:
            return True

    monkeypatch.setattr(api, "ResidentWorkerClient", FakeResidentWorkerClient)

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        service_engine_mode="resident",
        work_dir=tmp_path / "service_runs",
    )
    try:
        assert len(created_clients) == 1
        assert created_clients[0].started is True
        assert service.service_engine_mode == "resident"
    finally:
        service.close()

    assert created_clients[0].closed is True


def test_inference_service_resident_mode_dispatches_batches_through_worker_client(
    monkeypatch, tmp_path: Path
) -> None:
    api = _load_api_module()
    schemas = _load_schemas_module()

    monkeypatch.setattr(api, "tokenize_prompt", lambda model_dir, prompt: [1, 2, 3])

    submit_calls: list[dict[str, object]] = []

    class FakeResidentWorkerClient:
        def __init__(self, **kwargs) -> None:
            self.started = False
            self.closed = False

        def start(self) -> None:
            self.started = True

        def close(self) -> None:
            self.closed = True

        def is_ready(self) -> bool:
            return True

        def submit_batch(
            self,
            *,
            batch_id: str,
            contexts,
            max_running_requests: int,
            max_batch_tokens: int,
            prefill_chunk_tokens: int,
        ) -> None:
            submit_calls.append(
                {
                    "batch_id": batch_id,
                    "request_ids": [ctx.request_id for ctx in contexts],
                    "max_running_requests": max_running_requests,
                    "max_batch_tokens": max_batch_tokens,
                    "prefill_chunk_tokens": prefill_chunk_tokens,
                }
            )
            ctx = contexts[0]
            ctx.mark_admitted(100)
            ctx.mark_finished(160, finish_reason="completed")

    monkeypatch.setattr(api, "ResidentWorkerClient", FakeResidentWorkerClient)

    service = api.InferenceService(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        service_engine_mode="resident",
        max_batch_size=1,
        max_wait_ms=0,
        work_dir=tmp_path / "service_runs",
    )
    try:
        request = schemas.GenerateRequest(
            prompt="hello",
            max_new_tokens=2,
            stream=False,
            request_id="resident-dispatch",
        )
        ctx = service._submit_request(request)

        deadline = time.time() + 1.0
        while time.time() < deadline:
            status = service.get_request_status("resident-dispatch")
            if status is not None and status["state"] == "finished":
                break
            time.sleep(0.01)

        assert submit_calls
        assert submit_calls[0]["request_ids"] == ["resident-dispatch"]
        assert ctx.state == "finished"
    finally:
        service.close()
