from __future__ import annotations

import json
import threading
from queue import Queue


class ServiceEventRecord:
    def __init__(
        self,
        request_id: str,
        phase: str,
        emitted_token_id: int | None = None,
        generated_token_count: int = 0,
        event_time_us: int = 0,
        iteration: int | None = None,
        kv_cache_seq_len: int = 0,
    ) -> None:
        self.request_id = request_id
        self.phase = phase
        self.emitted_token_id = emitted_token_id
        self.generated_token_count = generated_token_count
        self.event_time_us = event_time_us
        self.iteration = iteration
        self.kv_cache_seq_len = kv_cache_seq_len

    def to_dict(self) -> dict[str, int | str | None]:
        return {
            "request_id": self.request_id,
            "phase": self.phase,
            "emitted_token_id": self.emitted_token_id,
            "generated_token_count": self.generated_token_count,
            "event_time_us": self.event_time_us,
            "iteration": self.iteration,
            "kv_cache_seq_len": self.kv_cache_seq_len,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class ServiceRequestContext:
    def __init__(
        self,
        request_id: str,
        prompt: str,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        stream: bool,
    ) -> None:
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = list(prompt_token_ids)
        self.max_new_tokens = max_new_tokens
        self.stream = stream
        self.state = "pending"
        self.events: Queue = Queue()
        self.generated_token_ids: list[int] = []
        self.admission_time_us: int | None = None
        self.first_token_time_us: int | None = None
        self.finish_time_us: int | None = None
        self.queued_time_us: int | None = None
        self.last_event_time_us: int | None = None
        self.queue_wait_us: int | None = None
        self.ttft_us: int | None = None
        self.tpot_us: int | None = None
        self.total_latency_us: int | None = None
        self.finish_reason: str | None = None
        self.error_message: str | None = None
        self.result_payload: dict | None = None
        self.metrics_recorded = False
        self.completion_event = threading.Event()

    def mark_queued(self, queued_time_us: int) -> None:
        self.queued_time_us = queued_time_us
        self.state = "queued"

    def mark_admitted(self, admission_time_us: int) -> None:
        if self.admission_time_us is None:
            self.admission_time_us = admission_time_us
        self.state = "admitted"
        self._refresh_latency_metrics()

    def mark_running_phase(self, phase: str, event_time_us: int) -> None:
        self.state = phase
        self.last_event_time_us = event_time_us

    def append_event(
        self,
        event: ServiceEventRecord,
        local_time_us: int | None = None,
    ) -> None:
        effective_time_us = event.event_time_us if local_time_us is None else local_time_us
        self.last_event_time_us = effective_time_us
        if event.phase in {"admitted", "prefill", "decode"} and self.state not in {
            "finished",
            "failed",
        }:
            self.state = event.phase
        if event.emitted_token_id is not None and event.emitted_token_id >= 0:
            if len(self.generated_token_ids) < event.generated_token_count:
                self.generated_token_ids.append(event.emitted_token_id)
            elif event.emitted_token_id not in self.generated_token_ids:
                self.generated_token_ids.append(event.emitted_token_id)
            if self.first_token_time_us is None:
                self.first_token_time_us = effective_time_us
        self._refresh_latency_metrics()
        self.events.put(event)

    def mark_finished(self, finish_time_us: int, finish_reason: str = "completed") -> None:
        self.finish_time_us = finish_time_us
        self.finish_reason = finish_reason
        self.state = "finished"
        self._refresh_latency_metrics()
        self.completion_event.set()

    def mark_failed(self, finish_time_us: int, error_message: str) -> None:
        self.finish_time_us = finish_time_us
        self.error_message = error_message
        self.state = "failed"
        self._refresh_latency_metrics()
        self.completion_event.set()

    def mark_cancelled(self, finish_time_us: int, reason: str = "cancelled") -> None:
        self.finish_time_us = finish_time_us
        self.finish_reason = reason
        self.state = "cancelled"
        self._refresh_latency_metrics()
        self.completion_event.set()

    def mark_timeout(self, finish_time_us: int, reason: str = "queue_timeout") -> None:
        self.finish_time_us = finish_time_us
        self.finish_reason = reason
        self.state = "timeout"
        self._refresh_latency_metrics()
        self.completion_event.set()

    def mark_rejected(self, finish_time_us: int, reason: str) -> None:
        self.finish_time_us = finish_time_us
        self.finish_reason = reason
        self.state = "rejected"
        self._refresh_latency_metrics()
        self.completion_event.set()

    def wait(self, timeout_s: float | None = None) -> bool:
        return self.completion_event.wait(timeout=timeout_s)

    def is_terminal(self) -> bool:
        return self.state in {"finished", "failed", "cancelled", "timeout", "rejected"}

    def summary(self) -> dict:
        return {
            "request_id": self.request_id,
            "state": self.state,
            "finish_reason": self.finish_reason,
            "error_message": self.error_message,
            "generated_token_ids": list(self.generated_token_ids),
            "queue_wait_ms": self._us_to_ms(self.queue_wait_us),
            "ttft_ms": self._us_to_ms(self.ttft_us),
            "total_latency_ms": self._us_to_ms(self.total_latency_us),
        }

    def _refresh_latency_metrics(self) -> None:
        if self.queued_time_us is not None and self.admission_time_us is not None:
            self.queue_wait_us = self.admission_time_us - self.queued_time_us
        if self.admission_time_us is not None and self.first_token_time_us is not None:
            self.ttft_us = self.first_token_time_us - self.admission_time_us
        if self.finish_time_us is not None and self.queued_time_us is not None:
            self.total_latency_us = self.finish_time_us - self.queued_time_us
        if (
            self.finish_time_us is not None
            and self.first_token_time_us is not None
            and len(self.generated_token_ids) > 1
        ):
            self.tpot_us = (
                self.finish_time_us - self.first_token_time_us
            ) // (len(self.generated_token_ids) - 1)
        elif self.finish_time_us is not None and len(self.generated_token_ids) <= 1:
            self.tpot_us = 0

    @staticmethod
    def _us_to_ms(value_us: int | None) -> float | None:
        if value_us is None:
            return None
        return round(value_us / 1000.0, 3)
