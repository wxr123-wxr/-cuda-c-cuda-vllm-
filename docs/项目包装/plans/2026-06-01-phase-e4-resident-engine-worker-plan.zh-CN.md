# Phase E4 Resident Engine Worker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 引入“常驻 engine worker / resident model process”服务执行模式，消除当前 service 每批次冷启动 `qwen_infer` 的固定成本，并保留现有同步/流式接口与控制面语义。

**Architecture:** 在当前 `FastAPI + InferenceService + qwen_infer CLI` 基础上，新增一层 `ResidentWorkerClient` 作为 service 到 engine 的常驻桥接层；扩展 `qwen_infer` 支持 `--resident-worker-stdio` 模式，通过 `stdin/stdout JSONL` 持续收发 batch 命令与 request 事件。Python service 控制面继续持有 `ServiceRequestContext` 真相来源，底层 C++/CUDA 执行链路尽量不改。

**Tech Stack:** Python 3.12, stdlib `subprocess`/`threading`/`json`, FastAPI, pytest, PowerShell, C++17, existing `LLMEngine` / `GenerateBatch(...)`, Windows `cmake --build`

---

## File Structure

### New runtime modules

- Create: `mytrue_vllm/service/engine_protocol.py`
  - 统一 resident worker 的 JSONL 协议、消息编码、字段校验与命令构造
- Create: `mytrue_vllm/service/resident_worker_client.py`
  - 启动/关闭常驻 worker，提交 batch，消费事件，处理 crash/timeout/restart

### Existing service runtime changes

- Modify: `mytrue_vllm/service/engine_bridge.py`
  - 提取可复用的 request payload 构造、事件应用与 batch 结果合并逻辑
- Modify: `mytrue_vllm/service/api.py`
  - 接入 resident worker client，增加 engine mode 分支与 health snapshot
- Modify: `mytrue_vllm/service/__init__.py`
  - 如有必要，补充 resident 相关懒加载导出，但不要破坏现有延迟导入特性

### C++ engine entrypoint changes

- Modify: `mytrue_vllm/src/main.cpp`
  - 增加 `--resident-worker-stdio` 模式、worker 命令解析、request 事件包装与 resident 主循环

### CLI / validation / reporting changes

- Modify: `mytrue_vllm/scripts/run_inference_service.py`
  - 增加 `--service-engine-mode oneshot|resident`
- Modify: `mytrue_vllm/scripts/run_service_validation.ps1`
  - 增加 `ServiceEngineMode` 参数并将其透传到 service 启动命令
- Modify: `mytrue_vllm/scripts/benchmark_inference_service.py`
  - 将 `service_engine_mode` 记录到环境信息或 summary
- Modify: `mytrue_vllm/scripts/render_service_benchmark_report.py`
  - 在 summary 中展示本次验证使用的是 `oneshot` 还是 `resident`
- Modify: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
  - 如当前 evidence bundle 已集成 service validation，则补充 resident 模式证据入口

### Tests

- Create: `mytrue_vllm/tests/python/test_service_engine_protocol.py`
- Create: `mytrue_vllm/tests/python/test_service_resident_worker_client.py`
- Modify: `mytrue_vllm/tests/python/test_service_control_plane.py`
- Modify: `mytrue_vllm/tests/python/test_service_api.py`
- Modify: `mytrue_vllm/tests/python/test_service_runner.py`
- Modify: `mytrue_vllm/tests/python/test_service_validation_runner.py`
- Modify: `mytrue_vllm/tests/python/test_service_benchmark.py`
- Modify: `mytrue_vllm/tests/python/test_service_engine_bridge.py`

### Docs

- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

---

### Task 1: Lock The Resident Protocol And Client Contract With RED Tests

**Files:**
- Create: `mytrue_vllm/tests/python/test_service_engine_protocol.py`
- Create: `mytrue_vllm/tests/python/test_service_resident_worker_client.py`
- Modify: `mytrue_vllm/tests/python/test_service_runner.py`
- Modify: `mytrue_vllm/tests/python/test_service_validation_runner.py`

- [ ] **Step 1: Add red tests for protocol message construction and parsing**

在 `test_service_engine_protocol.py` 中先锁定 resident 协议的最小 contract：

```python
def test_build_submit_batch_message_preserves_request_ids_and_limits() -> None:
    protocol = _load_protocol_module()
    payload = protocol.build_submit_batch_message(
        batch_id="batch-0",
        requests=[
            {
                "request_id": "req-0",
                "token_ids": [1, 2, 3],
                "max_new_tokens": 4,
            }
        ],
        engine_config={
            "max_running_requests": 8,
            "max_batch_tokens": 256,
            "prefill_chunk_tokens": 128,
            "kv_cache_backend": "paged",
        },
    )

    assert payload["type"] == "submit_batch"
    assert payload["batch_id"] == "batch-0"
    assert payload["requests"][0]["request_id"] == "req-0"
    assert payload["engine_config"]["kv_cache_backend"] == "paged"


def test_parse_worker_message_accepts_worker_ready_and_batch_finished() -> None:
    protocol = _load_protocol_module()

    ready = protocol.parse_worker_message(
        '{"type":"worker_ready","worker_pid":1234}'
    )
    finished = protocol.parse_worker_message(
        '{"type":"batch_finished","batch_id":"batch-0","result":{"requests":[]}}'
    )

    assert ready["type"] == "worker_ready"
    assert finished["type"] == "batch_finished"


def test_parse_worker_message_rejects_unknown_message_type() -> None:
    protocol = _load_protocol_module()

    with pytest.raises(ValueError):
        protocol.parse_worker_message('{"type":"mystery"}')
```

- [ ] **Step 2: Add red tests for resident worker client lifecycle and event routing**

在 `test_service_resident_worker_client.py` 中先把核心行为锁死：

```python
def test_client_waits_for_worker_ready_before_accepting_batches(
    monkeypatch,
    tmp_path: Path,
) -> None:
    client_mod = _load_resident_worker_client_module()
    fake_process = _make_fake_process(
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

    fake_process = _make_fake_process(
        stdout_lines=[
            '{"type":"worker_ready","worker_pid":4321}\n',
            '{"type":"request_event","batch_id":"batch-0","request_id":"req-0","phase":"admitted","generated_token_count":0,"event_time_us":100}\n',
            '{"type":"request_event","batch_id":"batch-0","request_id":"req-0","phase":"prefill","emitted_token_id":11,"generated_token_count":1,"event_time_us":120}\n',
            '{"type":"batch_finished","batch_id":"batch-0","result":{"requests":[{"request_id":"req-0","generated_token_ids":[11],"validation":{"ttft_us":20,"tpot_us":0}}]}}\n',
        ]
    )
```

重点断言：

- `submit_batch(...)` 会把命令写到 worker stdin
- `ctx.state` 最终为 `finished`
- `ctx.generated_token_ids == [11]`
- `ctx.ttft_us` 从 batch result 中回填成功

- [ ] **Step 3: Extend runner/help red tests for the new engine mode flag**

修改 `test_service_runner.py` 与 `test_service_validation_runner.py`，补充：

```python
def test_run_inference_service_help_mentions_service_engine_mode() -> None:
    ...
    assert "--service-engine-mode" in completed.stdout
    assert "oneshot" in completed.stdout
    assert "resident" in completed.stdout


def test_run_service_validation_script_mentions_service_engine_mode() -> None:
    ...
    assert "ServiceEngineMode" in content
    assert "--service-engine-mode" in content
```

- [ ] **Step 4: Run the new tests and verify RED**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_engine_protocol.py ^
  mytrue_vllm/tests/python/test_service_resident_worker_client.py ^
  mytrue_vllm/tests/python/test_service_runner.py ^
  mytrue_vllm/tests/python/test_service_validation_runner.py -v
```

Expected:

- tests fail because `engine_protocol.py`, `resident_worker_client.py`, and the new CLI flags do not exist yet

---

### Task 2: Implement The JSONL Protocol Layer And Reusable Bridge Helpers

**Files:**
- Create: `mytrue_vllm/service/engine_protocol.py`
- Modify: `mytrue_vllm/service/engine_bridge.py`
- Create: `mytrue_vllm/tests/python/test_service_engine_protocol.py`
- Modify: `mytrue_vllm/tests/python/test_service_engine_bridge.py`

- [ ] **Step 1: Create the resident worker protocol module**

在 `engine_protocol.py` 中先实现不依赖子进程的纯协议函数，保持小而清晰：

```python
from __future__ import annotations

import json
from typing import Any


_WORKER_MESSAGE_TYPES = {
    "worker_ready",
    "batch_started",
    "request_event",
    "batch_finished",
    "batch_failed",
    "worker_fatal",
}


def build_submit_batch_message(
    *,
    batch_id: str,
    requests: list[dict[str, Any]],
    engine_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "submit_batch",
        "batch_id": batch_id,
        "requests": requests,
        "engine_config": engine_config,
    }


def build_shutdown_message() -> dict[str, str]:
    return {"type": "shutdown"}


def encode_message(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def parse_worker_message(line: str) -> dict[str, Any]:
    payload = json.loads(line)
    message_type = str(payload.get("type", ""))
    if message_type not in _WORKER_MESSAGE_TYPES:
        raise ValueError(f"unsupported worker message type: {message_type}")
    return payload
```

注意：

- 不要在这里引入 FastAPI 或 subprocess
- 只做协议消息构造/解析，不混入 service 生命周期逻辑

- [ ] **Step 2: Extract reusable context-update helpers from `engine_bridge.py`**

把当前仅供 oneshot 路径内部使用的逻辑变成 resident client 也能复用的公共辅助函数：

```python
def parse_event_record_payload(payload: dict) -> ServiceEventRecord:
    return ServiceEventRecord(
        request_id=str(payload["request_id"]),
        phase=str(payload["phase"]),
        emitted_token_id=payload.get("emitted_token_id"),
        generated_token_count=int(payload.get("generated_token_count", 0)),
        event_time_us=int(payload.get("event_time_us", 0)),
        iteration=payload.get("iteration"),
        kv_cache_seq_len=int(payload.get("kv_cache_seq_len", 0)),
    )


def apply_event_to_context(
    ctx: ServiceRequestContext,
    record: ServiceEventRecord,
    local_event_time_us: int,
) -> None:
    ...


def merge_batch_results(contexts: list[ServiceRequestContext], payload: dict) -> None:
    ...
```

随后让旧的 `run_batch_and_stream_events(...)` 也调用这些公开 helper，避免 resident 与 oneshot 两套逻辑分叉。

- [ ] **Step 3: Add a bridge regression test for the new public helpers**

在 `test_service_engine_bridge.py` 中补一条测试，确认 resident 模式未来调用的 helper 与 oneshot 旧逻辑保持一致：

```python
def test_public_apply_event_and_merge_batch_results_match_existing_semantics() -> None:
    bridge = _load_engine_bridge_module()
    request_store = _load_request_store_module()
    ctx = request_store.ServiceRequestContext("req-0", "hello", [1], 1, True)

    record = bridge.parse_event_record_payload(
        {
            "request_id": "req-0",
            "phase": "prefill",
            "emitted_token_id": 11,
            "generated_token_count": 1,
            "event_time_us": 120,
        }
    )
    bridge.apply_event_to_context(ctx, record, local_event_time_us=1000)
    bridge.merge_batch_results(
        [ctx],
        {
            "requests": [
                {
                    "request_id": "req-0",
                    "generated_token_ids": [11],
                    "validation": {"ttft_us": 20, "tpot_us": 0},
                }
            ]
        },
    )

    assert ctx.generated_token_ids == [11]
```

- [ ] **Step 4: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_engine_protocol.py ^
  mytrue_vllm/tests/python/test_service_engine_bridge.py -v
```

Expected:

- protocol tests pass
- existing bridge tests remain green

---

### Task 3: Extend `qwen_infer` With Resident Worker Stdio Mode

**Files:**
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: Add the resident worker CLI flag and help text**

在 `main.cpp` 参数解析中新增：

```cpp
bool resident_worker_stdio = false;

...
} else if (arg == "--resident-worker-stdio") {
  resident_worker_stdio = true;
}
```

并更新 usage 文本，明确 resident 模式是另一条入口：

```cpp
<< "[--resident-worker-stdio] "
```

- [ ] **Step 2: Introduce a tiny resident command/message format without new dependencies**

不要引入新的 JSON 库，继续沿用当前 `std::regex + std::stringstream` 的轻量解析风格。新增一个最小命令结构与消息输出 helper：

```cpp
struct ResidentSubmitBatchCommand {
  std::string batch_id;
  std::int32_t max_running_requests = 1;
  std::int32_t max_batch_tokens = 0;
  std::int32_t prefill_chunk_tokens = 0;
  mytrue_vllm::KVCacheBackendType kv_cache_backend_type =
      mytrue_vllm::KVCacheBackendType::kPaged;
  std::vector<mytrue_vllm::BatchRequestInput> requests;
};

ResidentSubmitBatchCommand ParseResidentSubmitBatchCommand(const std::string& line);
void WriteWorkerReadyMessage(std::ostream& os);
void WriteBatchStartedMessage(std::ostream& os, const std::string& batch_id);
void WriteBatchFailedMessage(std::ostream& os, const std::string& batch_id, const std::string& error);
void WriteWorkerFatalMessage(std::ostream& os, const std::string& error);
```

注意：

- 第一版只支持 `submit_batch` 和 `shutdown`
- `engine_config` 只解析 resident 阶段真正需要的字段

- [ ] **Step 3: Add a resident observer that wraps existing request events**

在现有 `JsonlBatchObserver` 思路上，新建 resident 包装版本，使 worker 输出的 request event 额外带上 `type=batch_id` 信封：

```cpp
class ResidentJsonlBatchObserver final : public mytrue_vllm::BatchGenerationObserver {
 public:
  ResidentJsonlBatchObserver(std::ostream& os, std::string batch_id)
      : os_(os), batch_id_(std::move(batch_id)) {}

  void OnRequestEvent(const mytrue_vllm::GenerationEvent& event) override {
    os_ << "{\"type\":\"request_event\",\"batch_id\":\"" << EscapeJsonString(batch_id_)
        << "\",\"request_id\":\"" << EscapeJsonString(event.request_id) << "\", ...}\n";
    os_.flush();
  }

 private:
  std::ostream& os_;
  std::string batch_id_;
};
```

要求：

- 原有 oneshot `--stream-events-jsonl` 语义不变
- resident 模式独立使用新的包装事件

- [ ] **Step 4: Implement the resident worker loop around a single loaded engine**

将 resident 模式主循环组织成：

```cpp
int RunResidentWorker(std::string model_dir) {
  mytrue_vllm::LLMEngine engine;
  engine.LoadModel(model_dir);
  WriteWorkerReadyMessage(std::cout);

  for (std::string line; std::getline(std::cin, line); ) {
    if (line.empty()) {
      continue;
    }
    if (line.find("\"type\":\"shutdown\"") != std::string::npos) {
      return 0;
    }

    const ResidentSubmitBatchCommand command = ParseResidentSubmitBatchCommand(line);
    WriteBatchStartedMessage(std::cout, command.batch_id);

    mytrue_vllm::GenerationConfig cfg;
    cfg.prefill_chunk_tokens = command.prefill_chunk_tokens;
    cfg.kv_cache_backend_type = command.kv_cache_backend_type;

    ResidentJsonlBatchObserver observer(std::cout, command.batch_id);
    const auto result = engine.GenerateBatch(
        command.requests,
        cfg,
        command.max_running_requests,
        command.max_batch_tokens,
        &observer);

    WriteBatchFinishedMessage(std::cout, command.batch_id, result);
  }
  return 0;
}
```

关键点：

- `engine.LoadModel(...)` 只执行一次
- `GenerateBatch(...)` 可以被多次调用
- resident 模式下不要再要求 `--dump-steps-json`

- [ ] **Step 5: Rebuild the binary and run a resident-mode smoke check**

Run:

```powershell
cmake --build mytrue_vllm/build --config Release --target qwen_infer
```

Expected:

- `qwen_infer.exe` build succeeds

然后做一个最小握手烟测：

```powershell
@'
{"type":"shutdown"}
'@ | .\mytrue_vllm\build\Release\qwen_infer.exe --model-dir <MODEL_DIR> --resident-worker-stdio
```

Expected:

- stdout 首先出现一条 `{"type":"worker_ready", ...}`
- 随后收到 shutdown 并正常退出

---

### Task 4: Implement The Python Resident Worker Client

**Files:**
- Create: `mytrue_vllm/service/resident_worker_client.py`
- Create: `mytrue_vllm/tests/python/test_service_resident_worker_client.py`

- [ ] **Step 1: Create the client skeleton with explicit lifecycle methods**

优先把类边界立住，再填充细节：

```python
from __future__ import annotations

import subprocess
import threading
from pathlib import Path


class ResidentWorkerClient:
    def __init__(
        self,
        *,
        model_dir: Path,
        qwen_infer_bin: Path,
        work_dir: Path,
        startup_timeout_s: float = 30.0,
        batch_timeout_s: float = 120.0,
    ) -> None:
        ...

    def start(self) -> None:
        ...

    def close(self) -> None:
        ...

    def is_ready(self) -> bool:
        ...

    def submit_batch(
        self,
        *,
        batch_id: str,
        contexts: list[ServiceRequestContext],
        max_running_requests: int,
        max_batch_tokens: int,
        prefill_chunk_tokens: int,
    ) -> None:
        ...
```

要求：

- `start()` 可重复调用但幂等
- `close()` 要能清理 reader thread 与子进程句柄

- [ ] **Step 2: Implement process startup, ready handshake, and command submission**

用协议模块封装命令写入，而不是在 client 中手拼 JSON：

```python
def start(self) -> None:
    if self._process is not None:
        return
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
    self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
    self._reader_thread.start()
    if not self._ready_event.wait(timeout=self.startup_timeout_s):
        raise RuntimeError("resident worker did not become ready in time")
```

`submit_batch(...)` 第一版采用“提交后等待 batch 完成”的简单模型：

- 调度线程仍然串行提交 batch
- 事件通过 reader thread 异步流回 context
- `submit_batch(...)` 阻塞直到该 batch 完成或失败

- [ ] **Step 3: Implement message routing, in-flight batch tracking, and failure propagation**

为每个 batch 维护一个小的 in-flight 结构，例如：

```python
self._inflight_batches[batch_id] = {
    "contexts": contexts,
    "done": threading.Event(),
    "error": None,
}
```

reader loop 读取 stdout 后：

```python
def _handle_worker_message(self, payload: dict[str, object]) -> None:
    message_type = payload["type"]
    if message_type == "worker_ready":
        self._ready_event.set()
        return
    if message_type == "request_event":
        ...
        apply_event_to_context(ctx, record, local_event_time_us=now_us())
        return
    if message_type == "batch_finished":
        merge_batch_results(contexts, payload["result"])
        batch_state["done"].set()
        return
    if message_type in {"batch_failed", "worker_fatal"}:
        ...
```

关键语义：

- `request_event` 只更新对应 request
- `batch_finished` 负责合并最终结果并唤醒 `submit_batch(...)`
- `worker_fatal` 会导致所有 in-flight batch 一起失败

- [ ] **Step 4: Add crash/restart behavior without transparent replay**

第一版恢复策略要简单且诚实：

```python
def _handle_worker_exit(self, reason: str) -> None:
    self._ready_event.clear()
    self._fail_inflight_batches(reason)
    if not self._closing:
        self._start_fresh_process()
```

要求：

- 已在执行中的 batch 直接失败，不做重复生成
- 后续 batch 可在 worker 重启后继续提交

- [ ] **Step 5: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_resident_worker_client.py -v
```

Expected:

- ready handshake, event routing, batch completion, and crash propagation tests pass

---

### Task 5: Integrate Resident Mode Into The Service And CLI Surface

**Files:**
- Modify: `mytrue_vllm/service/api.py`
- Modify: `mytrue_vllm/scripts/run_inference_service.py`
- Modify: `mytrue_vllm/tests/python/test_service_control_plane.py`
- Modify: `mytrue_vllm/tests/python/test_service_api.py`
- Modify: `mytrue_vllm/tests/python/test_service_runner.py`

- [ ] **Step 1: Add an explicit service engine mode to `InferenceService`**

在 `InferenceService.__init__()` 中增加参数与属性：

```python
def __init__(
    self,
    *,
    model_dir: Path,
    qwen_infer_bin: Path,
    service_engine_mode: str = "oneshot",
    ...
) -> None:
    self.service_engine_mode = service_engine_mode
    self.resident_worker_client = None
    if self.service_engine_mode == "resident":
        self.resident_worker_client = ResidentWorkerClient(
            model_dir=self.model_dir,
            qwen_infer_bin=self.qwen_infer_bin,
            work_dir=self.work_dir,
        )
        self.resident_worker_client.start()
```

建议：

- 默认先保留 `oneshot`，防止一次性破坏旧验证链
- 让 resident 模式通过 CLI 显式启用

- [ ] **Step 2: Route `_dispatch_loop()` through oneshot or resident path**

把当前固定调用 `run_batch_and_stream_events(...)` 的逻辑改成分支：

```python
if self.service_engine_mode == "resident":
    self.resident_worker_client.submit_batch(
        batch_id=batch_id,
        contexts=ready_batch,
        max_running_requests=self.max_running_requests,
        max_batch_tokens=self.max_batch_tokens,
        prefill_chunk_tokens=self.prefill_chunk_tokens,
    )
else:
    run_batch_and_stream_events(...)
```

要求：

- resident 模式仍保留当前 batch window 行为
- `finally: self._finalize_metrics(ctx)` 仍要覆盖两条路径

- [ ] **Step 3: Expose a richer health snapshot for resident mode**

给 service 增加一个纯只读方法：

```python
def health_snapshot(self) -> dict[str, object]:
    worker_ready = True
    if self.resident_worker_client is not None:
        worker_ready = self.resident_worker_client.is_ready()
    return {
        "ok": worker_ready if self.service_engine_mode == "resident" else True,
        "engine_mode": self.service_engine_mode,
        "worker_ready": worker_ready,
    }
```

并让 `/healthz` 使用它。随后更新 `test_service_api.py` 中的 fake service：

```python
def health_snapshot(self):
    return {"ok": True, "engine_mode": "resident", "worker_ready": True}
```

断言改成：

```python
assert client.get("/healthz").json()["ok"] is True
assert client.get("/healthz").json()["engine_mode"] == "resident"
```

- [ ] **Step 4: Add the CLI flag to `run_inference_service.py`**

在 `parse_args()` 中增加：

```python
parser.add_argument(
    "--service-engine-mode",
    choices=("oneshot", "resident"),
    default="oneshot",
)
```

并在构造 `InferenceService` 时透传：

```python
service_engine_mode=args.service_engine_mode,
```

- [ ] **Step 5: Expand service control-plane tests for resident mode wiring**

在 `test_service_control_plane.py` 中新增 resident 场景，避免真的拉起可执行文件，直接替换 `ResidentWorkerClient`：

```python
class _FakeResidentWorkerClient:
    def __init__(self, **kwargs) -> None:
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def is_ready(self) -> bool:
        return True
```

断言：

- resident mode 初始化时会调用 `start()`
- `service.close()` 会级联关闭 worker client
- `cancel_request()` 对 running request 仍然诚实返回“不支持抢占”

- [ ] **Step 6: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_api.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_runner.py ^
  mytrue_vllm/tests/python/test_service_validation_runner.py -v
```

Expected:

- resident mode wiring tests pass
- old oneshot behavior remains intact

---

### Task 6: Update Validation, Reporting, Docs, And Run End-To-End Verification

**Files:**
- Modify: `mytrue_vllm/scripts/run_service_validation.ps1`
- Modify: `mytrue_vllm/scripts/benchmark_inference_service.py`
- Modify: `mytrue_vllm/scripts/render_service_benchmark_report.py`
- Modify: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
- Modify: `mytrue_vllm/tests/python/test_service_validation_runner.py`
- Modify: `mytrue_vllm/tests/python/test_service_benchmark.py`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

- [ ] **Step 1: Thread `service_engine_mode` through the validation runner**

在 `run_service_validation.ps1` 中增加参数：

```powershell
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [ValidateSet("oneshot", "resident")]
    [string]$ServiceEngineMode = "resident",
    ...
)
```

并在启动 service 时加上：

```powershell
"--service-engine-mode",
$ServiceEngineMode,
```

同时让输出目录或环境元信息里显式记录本次模式。

- [ ] **Step 2: Record the engine mode in benchmark and report artifacts**

在 `benchmark_inference_service.py` 中补充环境摘要字段：

```python
"service_engine_mode": args.service_engine_mode,
```

如果当前 benchmark CLI 还没有该参数，就新增：

```python
parser.add_argument("--service-engine-mode", default="resident")
```

然后在 `render_service_benchmark_report.py` 的 summary/markdown 中展示：

- `service_engine_mode`
- `gpu_name`
- `model_dir`

这样后续 `oneshot vs resident` 报告对比时不会混淆。

- [ ] **Step 3: Update the test coverage for the new validation/report metadata**

修改 `test_service_benchmark.py` 与 `test_service_validation_runner.py`，增加断言：

```python
assert summary["environment"]["service_engine_mode"] == "resident"
```

以及：

```python
assert "ServiceEngineMode" in content
```

- [ ] **Step 4: Update docs to explain the resident execution path**

在 `README.md`、`docs/README.md`、`mytrue_vllm_interview_package.zh-CN.md` 中补充：

- service 有 `oneshot` 与 `resident` 两种执行模式
- resident 模式是推荐验证路径
- resident 模式的价值是消除每批次模型冷启动成本
- 相关验证命令与输出目录说明

- [ ] **Step 5: Run the complete service test sweep**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest --with fastapi --with uvicorn --with transformers python -m pytest ^
  mytrue_vllm/tests/python/test_service_api.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_engine_bridge.py ^
  mytrue_vllm/tests/python/test_service_engine_protocol.py ^
  mytrue_vllm/tests/python/test_service_resident_worker_client.py ^
  mytrue_vllm/tests/python/test_service_runner.py ^
  mytrue_vllm/tests/python/test_service_validation_runner.py ^
  mytrue_vllm/tests/python/test_service_benchmark.py ^
  mytrue_vllm/tests/python/test_service_benchmark_report.py ^
  mytrue_vllm/tests/python/test_service_tokenizer_runtime.py -v
```

Expected:

- all service-related Python tests pass

- [ ] **Step 6: Run resident-mode end-to-end validation and compare with oneshot**

先跑 resident：

```powershell
.\mytrue_vllm\scripts\run_service_validation.ps1 ^
  -ModelDir <MODEL_DIR> ^
  -QwenInferBin .\mytrue_vllm\build\Release\qwen_infer.exe ^
  -ServiceEngineMode resident
```

再跑 oneshot：

```powershell
.\mytrue_vllm\scripts\run_service_validation.ps1 ^
  -ModelDir <MODEL_DIR> ^
  -QwenInferBin .\mytrue_vllm\build\Release\qwen_infer.exe ^
  -ServiceEngineMode oneshot
```

记录两份 `summary.json` 的关键字段：

- `total_wall_time_ms`
- `request_throughput_rps`
- `output_tokens_per_s`
- `latency_ms_p50`
- `stream_ttft_ms_p50`

预期：

- resident 模式的 `total_wall_time_ms` 更低
- resident 模式的 `request_throughput_rps` 更高
- resident 模式的 `stream_ttft_ms_p50` 更低或至少更稳

---

## Self-Review Checklist

### Spec coverage

- resident worker 子进程：Task 3, Task 4
- service 接入：Task 5
- crash/timeout/restart：Task 4, Task 5
- validation/report 对比：Task 6
- docs 更新：Task 6

### Placeholder scan

- 本计划未使用模板化空白要求，所有任务都给出了明确落点
- 每个任务都给出了明确文件、函数方向与命令

### Type consistency

- 协议模块命名统一使用 `engine_protocol`
- Python client 统一命名为 `ResidentWorkerClient`
- service CLI 统一命名为 `service_engine_mode`
- C++ resident 入口统一命名为 `--resident-worker-stdio`

### Scope check

- 本计划仅覆盖单 worker、单 GPU、串行 batch 提交的 resident service 原型
- 未扩展到 preemption、多 worker、多 GPU、分布式推理
