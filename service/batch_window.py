from __future__ import annotations

import time

from mytrue_vllm.service.request_store import ServiceRequestContext


class BatchWindow:
    def __init__(
        self,
        max_batch_size: int,
        max_wait_ms: int,
        now_ms=None,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self._now_ms = now_ms or (lambda: int(time.monotonic() * 1000))
        self._contexts: list[ServiceRequestContext] = []
        self._window_start_ms: int | None = None

    def submit(self, ctx: ServiceRequestContext) -> None:
        if not self._contexts:
            self._window_start_ms = int(self._now_ms())
        self._contexts.append(ctx)

    def drain_ready(self, force: bool = False) -> list[ServiceRequestContext]:
        if not self._contexts:
            return []

        now_ms = int(self._now_ms())
        window_expired = (
            self._window_start_ms is not None
            and now_ms - self._window_start_ms >= self.max_wait_ms
        )
        if (
            force
            or len(self._contexts) >= self.max_batch_size
            or window_expired
        ):
            grouped = list(self._contexts)
            self._contexts.clear()
            self._window_start_ms = None
            return grouped
        return []

    def has_pending(self) -> bool:
        return bool(self._contexts)

    def remove(self, request_id: str) -> ServiceRequestContext | None:
        for idx, ctx in enumerate(self._contexts):
            if ctx.request_id != request_id:
                continue
            removed = self._contexts.pop(idx)
            if not self._contexts:
                self._window_start_ms = None
            return removed
        return None

    def filter_pending(self, predicate) -> list[ServiceRequestContext]:
        kept: list[ServiceRequestContext] = []
        removed: list[ServiceRequestContext] = []
        for ctx in self._contexts:
            if predicate(ctx):
                removed.append(ctx)
            else:
                kept.append(ctx)
        self._contexts = kept
        if not self._contexts:
            self._window_start_ms = None
        return removed
