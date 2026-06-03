from __future__ import annotations

import threading


class ServiceCounters:
    def __init__(self) -> None:
        self.requests_total = 0
        self.requests_inflight = 0
        self.requests_completed = 0
        self.requests_failed = 0
        self.requests_cancelled = 0
        self.requests_timeout = 0
        self.requests_rejected = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "requests_total": self.requests_total,
            "requests_inflight": self.requests_inflight,
            "requests_completed": self.requests_completed,
            "requests_failed": self.requests_failed,
            "requests_cancelled": self.requests_cancelled,
            "requests_timeout": self.requests_timeout,
            "requests_rejected": self.requests_rejected,
        }


class ServiceMetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters = ServiceCounters()

    def begin_request(self) -> None:
        with self._lock:
            self._counters.requests_total += 1
            self._counters.requests_inflight += 1

    def finish_request(self, final_state: str) -> None:
        with self._lock:
            if self._counters.requests_inflight > 0:
                self._counters.requests_inflight -= 1
            if final_state == "finished":
                self._counters.requests_completed += 1
            elif final_state == "failed":
                self._counters.requests_failed += 1
            elif final_state == "cancelled":
                self._counters.requests_cancelled += 1
            elif final_state == "timeout":
                self._counters.requests_timeout += 1
            elif final_state == "rejected":
                self._counters.requests_rejected += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return self._counters.to_dict()
