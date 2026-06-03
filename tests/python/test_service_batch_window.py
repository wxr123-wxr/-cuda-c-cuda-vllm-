from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_batch_window_module():
    module_path = Path("mytrue_vllm/service/batch_window.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_batch_window_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_request_store_module():
    module_path = Path("mytrue_vllm/service/request_store.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_request_store_for_batch_window_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batch_window_groups_requests_within_wait_budget() -> None:
    batch_window = _load_batch_window_module()
    request_store = _load_request_store_module()

    now = {"value": 1_000}
    window = batch_window.BatchWindow(
        max_batch_size=4,
        max_wait_ms=5,
        now_ms=lambda: now["value"],
    )

    ctx0 = request_store.ServiceRequestContext("a", "p0", [1], 1, False)
    ctx1 = request_store.ServiceRequestContext("b", "p1", [2], 1, False)
    window.submit(ctx0)
    now["value"] = 1_002
    window.submit(ctx1)

    grouped = window.drain_ready(force=True)

    assert [ctx.request_id for ctx in grouped] == ["a", "b"]


def test_batch_window_starts_new_group_after_expiry() -> None:
    batch_window = _load_batch_window_module()
    request_store = _load_request_store_module()

    now = {"value": 1_000}
    window = batch_window.BatchWindow(
        max_batch_size=4,
        max_wait_ms=5,
        now_ms=lambda: now["value"],
    )

    ctx0 = request_store.ServiceRequestContext("a", "p0", [1], 1, False)
    ctx1 = request_store.ServiceRequestContext("b", "p1", [2], 1, False)
    window.submit(ctx0)
    now["value"] = 1_010

    expired = window.drain_ready()
    assert [ctx.request_id for ctx in expired] == ["a"]

    window.submit(ctx1)
    assert window.drain_ready(force=True)[0].request_id == "b"


def test_batch_window_can_remove_queued_request_by_id() -> None:
    batch_window = _load_batch_window_module()
    request_store = _load_request_store_module()

    now = {"value": 1_000}
    window = batch_window.BatchWindow(
        max_batch_size=4,
        max_wait_ms=50,
        now_ms=lambda: now["value"],
    )

    ctx0 = request_store.ServiceRequestContext("a", "p0", [1], 1, False)
    ctx1 = request_store.ServiceRequestContext("b", "p1", [2], 1, False)
    window.submit(ctx0)
    window.submit(ctx1)

    assert hasattr(window, "remove"), "BatchWindow.remove should exist"
    removed = window.remove("a")

    assert removed is ctx0
    assert [ctx.request_id for ctx in window.drain_ready(force=True)] == ["b"]
