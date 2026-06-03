from __future__ import annotations

import contextlib
import json
import threading
import time
import uuid
from pathlib import Path
from queue import Empty

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from mytrue_vllm.service.batch_window import BatchWindow
from mytrue_vllm.service.engine_bridge import (
    now_us,
    run_batch_and_stream_events,
    tokenize_prompt,
)
from mytrue_vllm.service.metrics import ServiceMetricsRegistry
from mytrue_vllm.service.resident_worker_client import ResidentWorkerClient
from mytrue_vllm.service.request_store import ServiceRequestContext
from mytrue_vllm.service.request_registry import ServiceRequestRegistry
from mytrue_vllm.service.schemas import (
    CancelRequestResponse,
    GenerateRequest,
    GenerateResponse,
    RequestStatusResponse,
)
from mytrue_vllm.service.tokenizer_runtime import decode_token_ids


class InferenceService:
    def __init__(
        self,
        *,
        model_dir: Path,
        qwen_infer_bin: Path,
        max_batch_size: int = 8,
        max_wait_ms: int = 5,
        max_running_requests: int = 8,
        max_batch_tokens: int = 256,
        prefill_chunk_tokens: int = 128,
        request_timeout_s: float = 120.0,
        queue_timeout_s: float = 30.0,
        max_service_requests: int = 256,
        max_prompt_tokens: int = 4096,
        service_engine_mode: str = "oneshot",
        work_dir: Path | None = None,
        metrics_registry: ServiceMetricsRegistry | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.qwen_infer_bin = Path(qwen_infer_bin)
        self.max_running_requests = max_running_requests
        self.max_batch_tokens = max_batch_tokens
        self.prefill_chunk_tokens = prefill_chunk_tokens
        self.request_timeout_s = request_timeout_s
        self.queue_timeout_s = queue_timeout_s
        self.max_service_requests = max_service_requests
        self.max_prompt_tokens = max_prompt_tokens
        self.service_engine_mode = service_engine_mode
        self.work_dir = Path(work_dir or (self.model_dir.parent / "service_runs"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.batch_window = BatchWindow(
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )
        self.metrics_registry = metrics_registry or ServiceMetricsRegistry()
        self.request_registry = ServiceRequestRegistry()
        self.resident_worker_client: ResidentWorkerClient | None = None
        if self.service_engine_mode == "resident":
            self.resident_worker_client = ResidentWorkerClient(
                model_dir=self.model_dir,
                qwen_infer_bin=self.qwen_infer_bin,
                work_dir=self.work_dir,
            )
            self.resident_worker_client.start()
        self._window_lock = threading.Lock()
        self._dispatch_signal = threading.Event()
        self._stop_event = threading.Event()
        self._dispatch_thread = threading.Thread(
            target=self._dispatch_loop,
            name="mytrue-vllm-service-dispatcher",
            daemon=True,
        )
        self._dispatch_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        self._dispatch_signal.set()
        self._dispatch_thread.join(timeout=1.0)
        if self.resident_worker_client is not None:
            self.resident_worker_client.close()

    def generate_sync(self, request: GenerateRequest) -> dict:
        ctx = self._submit_request(request)
        if ctx.state == "rejected":
            raise RuntimeError(ctx.finish_reason or "request rejected")
        if ctx.state == "cancelled":
            raise RuntimeError(ctx.finish_reason or "request cancelled")
        if ctx.state == "timeout":
            raise RuntimeError(ctx.finish_reason or "request timed out")
        if not ctx.wait(timeout_s=self.request_timeout_s):
            ctx.mark_timeout(now_us(), reason="request_timeout")
            self._finalize_metrics(ctx)
            raise RuntimeError("request timed out while waiting for completion")
        if ctx.state == "cancelled":
            raise RuntimeError(ctx.finish_reason or "request cancelled")
        if ctx.state == "timeout":
            raise RuntimeError(ctx.finish_reason or "request timed out")
        if ctx.state == "rejected":
            raise RuntimeError(ctx.finish_reason or "request rejected")
        if ctx.state == "failed":
            raise RuntimeError(ctx.error_message or "request failed")
        return self._build_response(ctx)

    def generate_stream(self, request: GenerateRequest):
        ctx = self._submit_request(request)

        def iterator():
            if ctx.state in {"rejected", "cancelled", "timeout"}:
                yield f"data: {json.dumps(ctx.summary(), ensure_ascii=False)}\n\n"
                return
            while True:
                try:
                    event = ctx.events.get(timeout=0.1)
                except Empty:
                    if ctx.completion_event.is_set() and ctx.events.empty():
                        break
                    continue
                yield f"data: {event.to_json()}\n\n"
                if event.phase in {"finished", "failed"}:
                    break

        return iterator()

    def metrics_snapshot(self) -> dict[str, int]:
        return self.metrics_registry.snapshot()

    def get_request_status(self, request_id: str) -> dict | None:
        return self.request_registry.snapshot(request_id)

    def cancel_request(self, request_id: str) -> dict | None:
        ctx = self.request_registry.get(request_id)
        if ctx is None:
            return None
        if ctx.state in {"queued", "pending", "admitted"}:
            with self._window_lock:
                self.batch_window.remove(request_id)
            ctx.mark_cancelled(now_us(), reason="client_cancelled")
            self._finalize_metrics(ctx)
            return {
                "request_id": request_id,
                "accepted": True,
                "state": ctx.state,
                "detail": "queued request cancelled",
            }
        if ctx.is_terminal():
            return {
                "request_id": request_id,
                "accepted": False,
                "state": ctx.state,
                "detail": "request is already terminal",
            }
        return {
            "request_id": request_id,
            "accepted": False,
            "state": ctx.state,
            "detail": "running request preemption is not supported in phase e2",
        }

    def _submit_request(self, request: GenerateRequest) -> ServiceRequestContext:
        prompt_token_ids = tokenize_prompt(self.model_dir, request.prompt)
        request_id = request.request_id or f"req-{uuid.uuid4().hex[:12]}"
        ctx = ServiceRequestContext(
            request_id=request_id,
            prompt=request.prompt,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=request.max_new_tokens,
            stream=request.stream,
        )
        self.metrics_registry.begin_request()
        active_request_count = self.request_registry.active_count()
        self.request_registry.register(ctx)
        if len(prompt_token_ids) > self.max_prompt_tokens:
            ctx.mark_rejected(now_us(), reason="max_prompt_tokens_exceeded")
            self._finalize_metrics(ctx)
            return ctx
        if active_request_count >= self.max_service_requests:
            ctx.mark_rejected(now_us(), reason="max_service_requests_exceeded")
            self._finalize_metrics(ctx)
            return ctx
        ctx.mark_queued(now_us())
        with self._window_lock:
            self.batch_window.submit(ctx)
            self._dispatch_signal.set()
        return ctx

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            self._dispatch_signal.wait(timeout=0.01)
            if self._stop_event.is_set():
                break

            ready_batch: list[ServiceRequestContext] = []
            with self._window_lock:
                timeout_deadline_us = int(self.queue_timeout_s * 1_000_000)
                expired_contexts = self.batch_window.filter_pending(
                    lambda ctx: (
                        ctx.queued_time_us is not None
                        and now_us() - ctx.queued_time_us >= timeout_deadline_us
                    )
                )
                for ctx in expired_contexts:
                    ctx.mark_timeout(now_us(), reason="queue_timeout")
                    self._finalize_metrics(ctx)
                ready_batch = self.batch_window.drain_ready(force=False)
                if not ready_batch and not self.batch_window.has_pending():
                    self._dispatch_signal.clear()

            if not ready_batch:
                time.sleep(0.001)
                with self._window_lock:
                    if self.batch_window.has_pending():
                        self._dispatch_signal.set()
                    else:
                        self._dispatch_signal.clear()
                continue

            ready_batch = [ctx for ctx in ready_batch if not ctx.is_terminal()]
            if not ready_batch:
                continue

            batch_id = f"batch_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"

            try:
                if self.service_engine_mode == "resident":
                    if self.resident_worker_client is None:
                        raise RuntimeError("resident worker client is not configured")
                    self.resident_worker_client.submit_batch(
                        batch_id=batch_id,
                        contexts=ready_batch,
                        max_running_requests=self.max_running_requests,
                        max_batch_tokens=self.max_batch_tokens,
                        prefill_chunk_tokens=self.prefill_chunk_tokens,
                    )
                else:
                    requests_json = self.work_dir / f"{batch_id}.requests.json"
                    output_json = self.work_dir / f"{batch_id}.steps.json"
                    run_batch_and_stream_events(
                        contexts=ready_batch,
                        model_dir=self.model_dir,
                        qwen_infer_bin=self.qwen_infer_bin,
                        requests_json=requests_json,
                        output_json=output_json,
                        max_running_requests=self.max_running_requests,
                        max_batch_tokens=self.max_batch_tokens,
                        prefill_chunk_tokens=self.prefill_chunk_tokens,
                    )
            except Exception as exc:
                message = str(exc)
                for ctx in ready_batch:
                    if ctx.state not in {"finished", "failed"}:
                        ctx.mark_failed(now_us(), message)
            finally:
                for ctx in ready_batch:
                    self._finalize_metrics(ctx)

    def _build_response(self, ctx: ServiceRequestContext) -> dict:
        text = self._decode_token_ids(ctx.generated_token_ids)
        return GenerateResponse(
            request_id=ctx.request_id,
            text=text,
            generated_token_ids=list(ctx.generated_token_ids),
            ttft_ms=self._us_to_ms(ctx.ttft_us),
            tpot_ms=self._us_to_ms(ctx.tpot_us),
            total_latency_ms=self._us_to_ms(ctx.total_latency_us),
        ).model_dump()

    def _decode_token_ids(self, token_ids: list[int]) -> str:
        return decode_token_ids(self.model_dir, token_ids)

    @staticmethod
    def _us_to_ms(value_us: int | None) -> float:
        if value_us is None:
            return 0.0
        return round(value_us / 1000.0, 3)

    def _finalize_metrics(self, ctx: ServiceRequestContext) -> None:
        if ctx.metrics_recorded:
            return
        self.metrics_registry.finish_request(final_state=ctx.state)
        ctx.metrics_recorded = True

    def health_snapshot(self) -> dict[str, object]:
        worker_ready = True
        if self.resident_worker_client is not None:
            worker_ready = self.resident_worker_client.is_ready()
        return {
            "ok": worker_ready if self.service_engine_mode == "resident" else True,
            "engine_mode": self.service_engine_mode,
            "worker_ready": worker_ready,
        }


def create_app(service=None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service
        try:
            yield
        finally:
            active_service = getattr(app.state, "service", None)
            if active_service is not None and hasattr(active_service, "close"):
                active_service.close()

    app = FastAPI(lifespan=lifespan)
    app.state.service = service

    @app.post("/generate")
    async def generate(request: GenerateRequest):
        active_service = getattr(app.state, "service", None)
        if active_service is None:
            raise HTTPException(status_code=500, detail="service is not configured")
        if request.stream:
            def sse_iterator():
                for chunk in active_service.generate_stream(request):
                    if isinstance(chunk, (bytes, bytearray, memoryview)):
                        yield chunk
                        continue
                    if isinstance(chunk, str):
                        yield chunk
                        continue
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                sse_iterator(),
                media_type="text/event-stream",
            )
        try:
            return await run_in_threadpool(active_service.generate_sync, request)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/healthz")
    async def healthz():
        active_service = getattr(app.state, "service", None)
        if active_service is not None and hasattr(active_service, "health_snapshot"):
            return active_service.health_snapshot()
        return {"ok": True}

    @app.get("/metrics")
    async def metrics():
        active_service = getattr(app.state, "service", None)
        if active_service is None:
            return {}
        return active_service.metrics_snapshot()

    @app.get("/requests/{request_id}")
    async def request_status(request_id: str):
        active_service = getattr(app.state, "service", None)
        if active_service is None:
            raise HTTPException(status_code=500, detail="service is not configured")
        status = active_service.get_request_status(request_id)
        if status is None:
            raise HTTPException(status_code=404, detail="request not found")
        return RequestStatusResponse(**status).model_dump()

    @app.post("/requests/{request_id}/cancel")
    async def cancel_request(request_id: str):
        active_service = getattr(app.state, "service", None)
        if active_service is None:
            raise HTTPException(status_code=500, detail="service is not configured")
        result = active_service.cancel_request(request_id)
        if result is None:
            raise HTTPException(status_code=404, detail="request not found")
        return CancelRequestResponse(**result).model_dump()

    return app
