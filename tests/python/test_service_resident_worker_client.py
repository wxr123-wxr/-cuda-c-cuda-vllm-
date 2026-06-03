from __future__ import annotations

import importlib.util
import queue
from pathlib import Path

import pytest


def _load_resident_worker_client_module():
    module_path = Path("mytrue_vllm/service/resident_worker_client.py").resolve()
    spec = importlib.util.spec_from_file_location(
        "service_resident_worker_client_test_module",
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
        "service_request_store_for_resident_worker_test_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _QueuedReadableTextStream:
    def __init__(self, initial_lines: list[str] | None = None) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue()
        for line in initial_lines or []:
            self.push_line(line)

    def push_line(self, line: str) -> None:
        self._queue.put(line)

    def close_stream(self) -> None:
        self._queue.put(None)

    def readline(self) -> str:
        item = self._queue.get(timeout=1.0)
        if item is None:
            return ""
        return item

    def read(self) -> str:
        chunks: list[str] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                break
            chunks.append(item)
        return "".join(chunks)

    def __iter__(self):
        return self

    def __next__(self) -> str:
        line = self.readline()
        if line == "":
            raise StopIteration
        return line

    def close(self) -> None:
        self.close_stream()


class _WritableCaptureTextStream:
    def __init__(self, on_write=None) -> None:
        self.writes: list[str] = []
        self._on_write = on_write

    def write(self, data: str) -> int:
        self.writes.append(data)
        if self._on_write is not None:
            self._on_write(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class _FakeProcess:
    def __init__(self, *, stdout_lines: list[str] | None = None, on_stdin_write=None) -> None:
        self.stdout = _QueuedReadableTextStream(stdout_lines)
        self.stderr = _QueuedReadableTextStream([])
        self.stdin = _WritableCaptureTextStream(on_write=on_stdin_write)
        self.pid = 4321
        self.returncode: int | None = None

    def poll(self):
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0
        self.stdout.close_stream()
        self.stderr.close_stream()

    def kill(self) -> None:
        self.returncode = -9
        self.stdout.close_stream()
        self.stderr.close_stream()


def test_client_waits_for_worker_ready_before_accepting_batches(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client_mod = _load_resident_worker_client_module()

    fake_process = _FakeProcess(
        stdout_lines=['{"type":"worker_ready","worker_pid":4321}\n']
    )
    monkeypatch.setattr(client_mod.subprocess, "Popen", lambda *a, **k: fake_process)

    client = client_mod.ResidentWorkerClient(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        work_dir=tmp_path / "runs",
    )
    try:
        client.start()
        assert client.is_ready() is True
    finally:
        client.close()


def test_client_routes_request_events_and_final_result_into_contexts(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client_mod = _load_resident_worker_client_module()
    request_store = _load_request_store_module()
    ctx = request_store.ServiceRequestContext("req-0", "hello", [1, 2], 2, True)

    fake_process = _FakeProcess(
        stdout_lines=['{"type":"worker_ready","worker_pid":4321}\n']
    )

    def on_stdin_write(data: str) -> None:
        if '"type": "submit_batch"' not in data and '"type":"submit_batch"' not in data:
            return
        fake_process.stdout.push_line(
            '{"type":"request_event","batch_id":"batch-0","request_id":"req-0","phase":"admitted","generated_token_count":0,"event_time_us":100}\n'
        )
        fake_process.stdout.push_line(
            '{"type":"request_event","batch_id":"batch-0","request_id":"req-0","phase":"prefill","emitted_token_id":11,"generated_token_count":1,"event_time_us":120}\n'
        )
        fake_process.stdout.push_line(
            '{"type":"batch_finished","batch_id":"batch-0","result":{"requests":[{"request_id":"req-0","generated_token_ids":[11],"validation":{"ttft_us":20,"tpot_us":0}}]}}\n'
        )

    fake_process.stdin._on_write = on_stdin_write
    monkeypatch.setattr(client_mod.subprocess, "Popen", lambda *a, **k: fake_process)
    local_times = iter([10_000, 10_020])
    monkeypatch.setattr(client_mod, "now_us", lambda: next(local_times))

    client = client_mod.ResidentWorkerClient(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        work_dir=tmp_path / "runs",
    )
    try:
        client.start()
        ctx.mark_queued(9_900)
        client.submit_batch(
            batch_id="batch-0",
            contexts=[ctx],
            max_running_requests=4,
            max_batch_tokens=256,
            prefill_chunk_tokens=128,
        )

        assert any("submit_batch" in item for item in fake_process.stdin.writes)
        assert ctx.state == "finished"
        assert ctx.generated_token_ids == [11]
        assert ctx.ttft_us == 20
    finally:
        client.close()


def test_client_marks_inflight_batch_failed_when_worker_exits_mid_batch(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client_mod = _load_resident_worker_client_module()
    request_store = _load_request_store_module()
    ctx = request_store.ServiceRequestContext("req-0", "hello", [1, 2], 2, False)

    fake_process = _FakeProcess(
        stdout_lines=['{"type":"worker_ready","worker_pid":4321}\n']
    )

    def on_stdin_write(data: str) -> None:
        if '"type": "submit_batch"' not in data and '"type":"submit_batch"' not in data:
            return
        fake_process.returncode = 1
        fake_process.stderr.push_line("resident worker crashed\n")
        fake_process.stdout.close_stream()
        fake_process.stderr.close_stream()

    fake_process.stdin._on_write = on_stdin_write
    monkeypatch.setattr(client_mod.subprocess, "Popen", lambda *a, **k: fake_process)

    client = client_mod.ResidentWorkerClient(
        model_dir=tmp_path / "model",
        qwen_infer_bin=tmp_path / "qwen_infer.exe",
        work_dir=tmp_path / "runs",
        batch_timeout_s=0.5,
    )
    try:
        client.start()
        with pytest.raises(RuntimeError):
            client.submit_batch(
                batch_id="batch-0",
                contexts=[ctx],
                max_running_requests=4,
                max_batch_tokens=256,
                prefill_chunk_tokens=128,
            )

        assert ctx.state == "failed"
        assert ctx.error_message is not None
    finally:
        client.close()
