from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_request_store_module():
    module_path = Path("mytrue_vllm/service/request_store.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_request_store_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_service_request_context_transitions_and_metrics() -> None:
    request_store = _load_request_store_module()

    ctx = request_store.ServiceRequestContext(
        request_id="req-0",
        prompt="hello",
        prompt_token_ids=[1, 2, 3],
        max_new_tokens=4,
        stream=True,
    )

    assert ctx.state == "pending"
    ctx.mark_queued(100)
    assert ctx.state == "queued"
    ctx.mark_admitted(150)
    assert ctx.state == "admitted"

    ctx.mark_running_phase("prefill", 200)
    assert ctx.state == "prefill"
    ctx.append_event(
        request_store.ServiceEventRecord(
            request_id="req-0",
            phase="prefill",
            emitted_token_id=11,
            generated_token_count=1,
            event_time_us=220,
        )
    )
    assert ctx.first_token_time_us == 220
    assert ctx.generated_token_ids == [11]

    ctx.mark_running_phase("decode", 250)
    assert ctx.state == "decode"
    ctx.append_event(
        request_store.ServiceEventRecord(
            request_id="req-0",
            phase="decode",
            emitted_token_id=12,
            generated_token_count=2,
            event_time_us=270,
        )
    )
    assert ctx.generated_token_ids == [11, 12]

    ctx.mark_finished(400, finish_reason="max_new_tokens")
    assert ctx.state == "finished"
    assert ctx.finish_reason == "max_new_tokens"
    assert ctx.finish_time_us == 400
    assert ctx.queue_wait_us == 50
    assert ctx.ttft_us == 70


def test_service_request_context_failed_path_preserves_error_message() -> None:
    request_store = _load_request_store_module()

    ctx = request_store.ServiceRequestContext(
        request_id="req-fail",
        prompt="oops",
        prompt_token_ids=[4, 5],
        max_new_tokens=2,
        stream=False,
    )

    ctx.mark_failed(500, "subprocess boom")

    assert ctx.state == "failed"
    assert ctx.error_message == "subprocess boom"
    assert ctx.finish_time_us == 500


def test_service_request_context_supports_cancel_timeout_and_reject_states() -> None:
    request_store = _load_request_store_module()

    ctx = request_store.ServiceRequestContext(
        request_id="req-control",
        prompt="control",
        prompt_token_ids=[7, 8],
        max_new_tokens=2,
        stream=False,
    )

    assert hasattr(ctx, "mark_cancelled"), "mark_cancelled should exist"
    assert hasattr(ctx, "mark_timeout"), "mark_timeout should exist"
    assert hasattr(ctx, "mark_rejected"), "mark_rejected should exist"
    assert hasattr(ctx, "is_terminal"), "is_terminal should exist"

    ctx.mark_cancelled(100, reason="client_cancelled")
    assert ctx.state == "cancelled"
    assert ctx.finish_reason == "client_cancelled"
    assert ctx.is_terminal() is True
    assert ctx.completion_event.is_set() is True

    timeout_ctx = request_store.ServiceRequestContext(
        request_id="req-timeout",
        prompt="timeout",
        prompt_token_ids=[9],
        max_new_tokens=1,
        stream=False,
    )
    timeout_ctx.mark_timeout(200, reason="queue_timeout")
    assert timeout_ctx.state == "timeout"
    assert timeout_ctx.finish_reason == "queue_timeout"
    assert timeout_ctx.is_terminal() is True

    rejected_ctx = request_store.ServiceRequestContext(
        request_id="req-rejected",
        prompt="rejected",
        prompt_token_ids=[10],
        max_new_tokens=1,
        stream=False,
    )
    rejected_ctx.mark_rejected(300, reason="max_prompt_tokens_exceeded")
    assert rejected_ctx.state == "rejected"
    assert rejected_ctx.finish_reason == "max_prompt_tokens_exceeded"
    assert rejected_ctx.is_terminal() is True
