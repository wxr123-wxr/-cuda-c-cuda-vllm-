from __future__ import annotations

import threading

from mytrue_vllm.service.request_store import ServiceRequestContext


class ServiceRequestRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[str, ServiceRequestContext] = {}

    def register(self, ctx: ServiceRequestContext) -> None:
        with self._lock:
            self._requests[ctx.request_id] = ctx

    def get(self, request_id: str) -> ServiceRequestContext | None:
        with self._lock:
            return self._requests.get(request_id)

    def remove(self, request_id: str) -> ServiceRequestContext | None:
        with self._lock:
            return self._requests.pop(request_id, None)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for ctx in self._requests.values() if not ctx.is_terminal())

    def snapshot(self, request_id: str) -> dict | None:
        with self._lock:
            ctx = self._requests.get(request_id)
            if ctx is None:
                return None
            return ctx.summary()
