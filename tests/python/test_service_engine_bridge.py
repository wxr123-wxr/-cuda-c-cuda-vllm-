from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_engine_bridge_module():
    module_path = Path("mytrue_vllm/service/engine_bridge.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_engine_bridge_test_module",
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
        "service_request_store_for_bridge_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_requests_payload_normalizes_contexts_for_batch_submit() -> None:
    bridge = _load_engine_bridge_module()
    request_store = _load_request_store_module()

    contexts = [
        request_store.ServiceRequestContext("req-0", "a", [1, 2], 3, False),
        request_store.ServiceRequestContext("req-1", "b", [3, 4], 2, True),
    ]

    payload = bridge.build_requests_payload(contexts)

    assert payload == {
        "requests": [
            {
                "request_id": "req-0",
                "token_ids": [1, 2],
                "max_new_tokens": 3,
                "arrival_iteration": 0,
            },
            {
                "request_id": "req-1",
                "token_ids": [3, 4],
                "max_new_tokens": 2,
                "arrival_iteration": 0,
            },
        ]
    }


def test_bridge_parses_incremental_jsonl_events(monkeypatch, tmp_path: Path) -> None:
    bridge = _load_engine_bridge_module()
    request_store = _load_request_store_module()

    class FakeProcess:
      def __init__(self) -> None:
        self.stdout = iter(
            [
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "admitted",
                        "iteration": 0,
                        "emitted_token_id": -1,
                        "generated_token_count": 0,
                        "kv_cache_seq_len": 0,
                        "event_time_us": 100,
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "prefill",
                        "iteration": 0,
                        "emitted_token_id": 11,
                        "generated_token_count": 1,
                        "kv_cache_seq_len": 4,
                        "event_time_us": 120,
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "finished",
                        "iteration": 1,
                        "emitted_token_id": -1,
                        "generated_token_count": 1,
                        "kv_cache_seq_len": 4,
                        "event_time_us": 180,
                    }
                )
                + "\n",
            ]
        )
        self.returncode = 0

      def wait(self) -> int:
        return 0

    captured_command: list[str] = []

    def fake_popen(command: list[str], **_: object) -> FakeProcess:
        captured_command[:] = command
        return FakeProcess()

    local_times = iter([1_000, 1_020, 1_080])

    monkeypatch.setattr(bridge.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(bridge, "now_us", lambda: next(local_times))
    monkeypatch.setattr(
        bridge,
        "read_json",
        lambda path: {
            "requests": [
                {
                    "request_id": "req-0",
                    "generated_token_ids": [11],
                    "validation": {
                        "ttft_us": 20,
                        "tpot_us": 0,
                        "generated_token_count": 1,
                    },
                }
            ]
        },
    )

    ctx = request_store.ServiceRequestContext("req-0", "hello", [1, 2, 3], 1, True)
    bridge.run_batch_and_stream_events(
        contexts=[ctx],
        model_dir=Path("model"),
        qwen_infer_bin=Path("bin/qwen_infer.exe"),
        requests_json=tmp_path / "requests.json",
        output_json=tmp_path / "steps.json",
        max_running_requests=1,
        max_batch_tokens=16,
        prefill_chunk_tokens=8,
    )

    assert "--stream-events-jsonl" in captured_command
    assert "-" == captured_command[captured_command.index("--stream-events-jsonl") + 1]
    assert ctx.state == "finished"
    assert ctx.generated_token_ids == [11]
    assert ctx.first_token_time_us == 1_020


def test_bridge_uses_local_timestamps_for_service_latency_metrics(
    monkeypatch, tmp_path: Path
) -> None:
    bridge = _load_engine_bridge_module()
    request_store = _load_request_store_module()

    class FakeProcess:
      def __init__(self) -> None:
        self.stdout = iter(
            [
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "admitted",
                        "iteration": 0,
                        "emitted_token_id": -1,
                        "generated_token_count": 0,
                        "kv_cache_seq_len": 0,
                        "event_time_us": 100,
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "prefill",
                        "iteration": 0,
                        "emitted_token_id": 11,
                        "generated_token_count": 1,
                        "kv_cache_seq_len": 4,
                        "event_time_us": 120,
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "request_id": "req-0",
                        "phase": "finished",
                        "iteration": 1,
                        "emitted_token_id": -1,
                        "generated_token_count": 1,
                        "kv_cache_seq_len": 4,
                        "event_time_us": 180,
                    }
                )
                + "\n",
            ]
        )
        self.returncode = 0

      def wait(self) -> int:
        return 0

    local_times = iter([10_050, 10_120, 10_180])

    monkeypatch.setattr(bridge.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    monkeypatch.setattr(bridge, "now_us", lambda: next(local_times))
    monkeypatch.setattr(
        bridge,
        "read_json",
        lambda path: {
            "requests": [
                {
                    "request_id": "req-0",
                    "generated_token_ids": [11],
                    "validation": {
                        "ttft_us": 20,
                        "tpot_us": 0,
                        "generated_token_count": 1,
                    },
                }
            ]
        },
    )

    ctx = request_store.ServiceRequestContext("req-0", "hello", [1, 2, 3], 1, False)
    ctx.mark_queued(10_000)

    bridge.run_batch_and_stream_events(
        contexts=[ctx],
        model_dir=Path("model"),
        qwen_infer_bin=Path("bin/qwen_infer.exe"),
        requests_json=tmp_path / "requests.json",
        output_json=tmp_path / "steps.json",
        max_running_requests=1,
        max_batch_tokens=16,
        prefill_chunk_tokens=8,
    )

    assert ctx.queue_wait_us == 50
    assert ctx.ttft_us == 70
    assert ctx.total_latency_us == 180


def test_bridge_tokenize_prompt_delegates_to_runtime_cache(monkeypatch) -> None:
    bridge = _load_engine_bridge_module()
    seen_calls: list[tuple[str, str]] = []

    def fake_encode_prompt(model_dir: Path, prompt: str) -> list[int]:
        seen_calls.append((str(model_dir), prompt))
        return [7, 8, 9]

    monkeypatch.setattr(bridge, "encode_prompt", fake_encode_prompt)

    result = bridge.tokenize_prompt(Path("model"), "hello")

    assert result == [7, 8, 9]
    assert seen_calls == [("model", "hello")]
