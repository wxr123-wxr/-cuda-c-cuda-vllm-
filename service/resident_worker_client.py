from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

from mytrue_vllm.service.engine_bridge import (
    ServiceEventRecord,
    ServiceRequestContext,
    apply_event_to_context,
    build_requests_payload,
    merge_batch_results,
    now_us,
    parse_event_record_payload,
)
from mytrue_vllm.service.engine_protocol import (
    build_shutdown_message,
    build_submit_batch_message,
    encode_message,
    parse_worker_message,
)


class ResidentWorkerClient:
    def __init__(
        self,
        *,
        model_dir: Path,
        qwen_infer_bin: Path,
        work_dir: Path,
        startup_timeout_s: float = 120.0,
        batch_timeout_s: float = 120.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.qwen_infer_bin = Path(qwen_infer_bin)
        self.work_dir = Path(work_dir)
        self.startup_timeout_s = startup_timeout_s
        self.batch_timeout_s = batch_timeout_s
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self._process: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._lock = threading.Lock()
        self._closing = False
        self._inflight_batches: dict[str, dict[str, Any]] = {}

    def start(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            self._closing = False
            self._ready_event.clear()
            self._process = subprocess.Popen(
                [
                    str(self.qwen_infer_bin),
                    "--model-dir",
                    str(self.model_dir),
                    "--resident-worker-stdio",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name="mytrue-vllm-resident-worker-reader",
                daemon=True,
            )
            self._reader_thread.start()

        if not self._ready_event.wait(timeout=self.startup_timeout_s):
            raise RuntimeError("resident worker did not become ready in time")

    def close(self) -> None:
        process: subprocess.Popen[str] | None = None
        reader_thread: threading.Thread | None = None
        with self._lock:
            self._closing = True
            process = self._process
            reader_thread = self._reader_thread

        if process is not None:
            stdin_stream = getattr(process, "stdin", None)
            if stdin_stream is not None:
                try:
                    stdin_stream.write(encode_message(build_shutdown_message()))
                    stdin_stream.flush()
                except OSError:
                    pass
            if process.poll() is None:
                terminate = getattr(process, "terminate", None)
                if callable(terminate):
                    terminate()

        if reader_thread is not None:
            reader_thread.join(timeout=1.0)

        with self._lock:
            self._process = None
            self._reader_thread = None
            self._ready_event.clear()

    def is_ready(self) -> bool:
        return self._ready_event.is_set()

    def submit_batch(
        self,
        *,
        batch_id: str,
        contexts: list[ServiceRequestContext],
        max_running_requests: int,
        max_batch_tokens: int,
        prefill_chunk_tokens: int,
    ) -> None:
        self.start()
        batch_state = {
            "contexts": contexts,
            "context_by_id": {ctx.request_id: ctx for ctx in contexts},
            "done": threading.Event(),
            "error": None,
        }
        with self._lock:
            self._inflight_batches[batch_id] = batch_state
            process = self._process

        if process is None or process.stdin is None:
            self._fail_batch(batch_id, "resident worker stdin is unavailable")
            raise RuntimeError("resident worker stdin is unavailable")

        payload = build_submit_batch_message(
            batch_id=batch_id,
            requests=build_requests_payload(contexts)["requests"],
            engine_config={
                "max_running_requests": max_running_requests,
                "max_batch_tokens": max_batch_tokens,
                "prefill_chunk_tokens": prefill_chunk_tokens,
                "kv_cache_backend": "paged",
            },
        )

        try:
            process.stdin.write(encode_message(payload))
            process.stdin.flush()
        except OSError as exc:
            self._fail_batch(batch_id, str(exc))
            raise RuntimeError(str(exc)) from exc

        if not batch_state["done"].wait(timeout=self.batch_timeout_s):
            message = f"resident worker batch timed out: {batch_id}"
            self._fail_batch(batch_id, message)
            raise RuntimeError(message)

        if batch_state["error"] is not None:
            raise RuntimeError(str(batch_state["error"]))

    def _reader_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return

        try:
            while True:
                line = process.stdout.readline()
                if line == "":
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                payload = parse_worker_message(stripped)
                self._handle_worker_message(payload)
        except Exception as exc:  # pragma: no cover - defensive path
            self._handle_worker_exit(f"resident worker reader failed: {exc}")
            return

        if not self._closing:
            stderr_text = ""
            if process.stderr is not None:
                try:
                    stderr_text = process.stderr.read()
                except OSError:
                    stderr_text = ""
            return_code = process.wait()
            reason = stderr_text.strip() or f"resident worker exited with code {return_code}"
            self._handle_worker_exit(reason)

    def _handle_worker_message(self, payload: dict[str, Any]) -> None:
        message_type = str(payload["type"])
        if message_type == "worker_ready":
            self._ready_event.set()
            return
        if message_type == "batch_started":
            return
        if message_type == "request_event":
            batch_id = str(payload["batch_id"])
            with self._lock:
                batch_state = self._inflight_batches.get(batch_id)
            if batch_state is None:
                return
            ctx = batch_state["context_by_id"].get(str(payload["request_id"]))
            if ctx is None:
                return
            record = parse_event_record_payload(payload)
            apply_event_to_context(ctx, record, local_event_time_us=now_us())
            return
        if message_type == "batch_finished":
            batch_id = str(payload["batch_id"])
            with self._lock:
                batch_state = self._inflight_batches.get(batch_id)
            if batch_state is None:
                return
            merge_batch_results(batch_state["contexts"], dict(payload["result"]))
            batch_state["done"].set()
            with self._lock:
                self._inflight_batches.pop(batch_id, None)
            return
        if message_type == "batch_failed":
            batch_id = str(payload["batch_id"])
            error_message = str(payload.get("error") or "resident worker batch failed")
            self._fail_batch(batch_id, error_message)
            return
        if message_type == "worker_fatal":
            error_message = str(payload.get("error") or "resident worker fatal error")
            self._handle_worker_exit(error_message)

    def _handle_worker_exit(self, reason: str) -> None:
        self._ready_event.clear()
        with self._lock:
            batch_ids = list(self._inflight_batches.keys())
        for batch_id in batch_ids:
            self._fail_batch(batch_id, reason)
        with self._lock:
            self._process = None

    def _fail_batch(self, batch_id: str, reason: str) -> None:
        with self._lock:
            batch_state = self._inflight_batches.get(batch_id)
        if batch_state is None:
            return
        batch_state["error"] = reason
        for ctx in batch_state["contexts"]:
            if ctx.state in {"finished", "failed"}:
                continue
            resolved_time_us = now_us()
            ctx.mark_failed(resolved_time_us, reason)
            ctx.append_event(
                ServiceEventRecord(
                    request_id=ctx.request_id,
                    phase="failed",
                    event_time_us=resolved_time_us,
                ),
                local_time_us=resolved_time_us,
            )
        batch_state["done"].set()
        with self._lock:
            self._inflight_batches.pop(batch_id, None)
