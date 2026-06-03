from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_request_registry_module():
    module_path = Path("mytrue_vllm/service/request_registry.py").resolve()
    assert module_path.exists(), "request_registry.py should exist"
    spec = importlib.util.spec_from_file_location(
        "service_request_registry_test_module",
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
        "service_request_store_for_registry_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_tracks_active_contexts_and_snapshots() -> None:
    registry_module = _load_request_registry_module()
    request_store = _load_request_store_module()

    assert hasattr(
        registry_module, "ServiceRequestRegistry"
    ), "ServiceRequestRegistry should be defined"

    registry = registry_module.ServiceRequestRegistry()
    ctx = request_store.ServiceRequestContext("req-0", "hello", [1, 2], 2, False)
    ctx.mark_queued(100)

    registry.register(ctx)

    assert registry.get("req-0") is ctx
    assert registry.active_count() == 1
    snapshot = registry.snapshot("req-0")
    assert snapshot is not None
    assert snapshot["request_id"] == "req-0"
    assert snapshot["state"] == "queued"

    removed = registry.remove("req-0")
    assert removed is ctx
    assert registry.get("req-0") is None
    assert registry.active_count() == 0
