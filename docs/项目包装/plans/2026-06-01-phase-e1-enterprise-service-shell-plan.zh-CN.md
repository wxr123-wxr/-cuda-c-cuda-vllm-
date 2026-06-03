# Enterprise Service Shell Phase E1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 增加第一阶段企业接轨能力，构建一个最小可用的内部推理服务壳，支持文本请求入口、批量提交、增量事件流输出、基础请求状态与服务级指标。

**Architecture:** 保留当前 `qwen_infer + LLMEngine + Scheduler + GPUWorker + ModelRunner` 作为执行核心，在 C++ 主链中新增可选的增量事件输出契约，再用 Python `FastAPI` 构建一个薄服务层完成文本入参、tokenization、短时间窗口聚合、SSE 输出与基础指标采集。Phase E1 只追求“服务可接入 + 可流式展示 + 可出基础指标”，不在本阶段实现长期驻留 worker、跨批次在线动态合流、取消/超时控制面全量闭环。

**Tech Stack:** C++17, CUDA runtime, existing `qwen_infer`, Python 3.12, FastAPI, Uvicorn, pytest, existing tokenization/validation scripts

---

## File Structure

### C++ execution core

- Modify: `mytrue_vllm/include/engine/llm_engine.h`
  - 增加 batch generation 观察者契约与事件结构
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
  - 在 batch generation 主循环中发出 admission / prefill / decode / finish 事件
- Modify: `mytrue_vllm/src/main.cpp`
  - 增加 `--stream-events-jsonl` CLI 参数，按行输出 request-level 事件

### Python service shell

- Create: `mytrue_vllm/service/__init__.py`
- Create: `mytrue_vllm/service/schemas.py`
  - HTTP 请求/响应模型、内部 service event 模型
- Create: `mytrue_vllm/service/request_store.py`
  - 服务态请求上下文、状态迁移、指标字段
- Create: `mytrue_vllm/service/batch_window.py`
  - 短时间聚合窗口，把多条服务请求组装成一次 `qwen_infer` batch
- Create: `mytrue_vllm/service/engine_bridge.py`
  - 调用 tokenizer + `qwen_infer`，并解析 JSONL 增量事件
- Create: `mytrue_vllm/service/metrics.py`
  - 维护 inflight/completed/failed 等服务级计数与请求级 summary
- Create: `mytrue_vllm/service/api.py`
  - `FastAPI` 应用，提供 `/generate`、`/healthz`、`/metrics`

### Service runner and docs

- Create: `mytrue_vllm/scripts/run_inference_service.py`
  - 启动 Uvicorn 服务
- Modify: `mytrue_vllm/README.md`
  - 增加服务启动方式与服务态边界说明
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`
  - 加入“服务壳 Phase E1 已落地”对应表述
- Modify: `mytrue_vllm/docs/README.md`
  - 加入本计划链接

### Tests

- Create: `mytrue_vllm/tests/python/test_service_request_store.py`
- Create: `mytrue_vllm/tests/python/test_service_engine_bridge.py`
- Create: `mytrue_vllm/tests/python/test_service_api.py`
- Create: `mytrue_vllm/tests/python/test_service_batch_window.py`

---

### Task 1: Add Incremental Engine Event Contract

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Test: `mytrue_vllm/tests/python/test_service_engine_bridge.py`

- [ ] **Step 1: Define batch generation event structures in `llm_engine.h`**

Add a request-scoped incremental event contract near `BatchGenerationResult`:

```cpp
struct BatchRequestEvent {
  std::string request_id;
  std::string phase;
  std::int32_t iteration = -1;
  std::int32_t emitted_token_id = -1;
  std::int32_t generated_token_count = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int64_t event_time_us = -1;
};

class BatchGenerationObserver {
 public:
  virtual ~BatchGenerationObserver() = default;
  virtual void OnRequestEvent(const BatchRequestEvent& event) = 0;
};
```

Then overload `GenerateBatch(...)`:

```cpp
BatchGenerationResult GenerateBatch(
    const std::vector<BatchRequestInput>& requests,
    const GenerationConfig& cfg,
    std::int32_t max_running_requests,
    std::int32_t max_batch_tokens,
    BatchGenerationObserver* observer);
```

- [ ] **Step 2: Keep the current public API backward compatible**

Retain the old signature and make it delegate to the new overload with `nullptr`:

```cpp
BatchGenerationResult GenerateBatch(
    const std::vector<BatchRequestInput>& requests,
    const GenerationConfig& cfg,
    std::int32_t max_running_requests,
    std::int32_t max_batch_tokens) {
  return GenerateBatch(
      requests,
      cfg,
      max_running_requests,
      max_batch_tokens,
      nullptr);
}
```

- [ ] **Step 3: Emit admission and finish events from `llm_engine.cpp`**

When a request first becomes admitted, emit:

```cpp
if (observer != nullptr && !request_state.admitted) {
  BatchRequestEvent event;
  event.request_id = request_state.request.request_id;
  event.phase = "admitted";
  event.iteration = iteration;
  event.event_time_us = request_state.admission_time_us;
  observer->OnRequestEvent(event);
}
```

When a request finishes:

```cpp
if (observer != nullptr) {
  BatchRequestEvent event;
  event.request_id = request_state.request.request_id;
  event.phase = "finished";
  event.iteration = iteration;
  event.generated_token_count = request_state.generated_token_count;
  event.kv_cache_seq_len = request_state.request.cur_seq_len;
  event.event_time_us = request_state.finish_time_us;
  observer->OnRequestEvent(event);
}
```

- [ ] **Step 4: Emit prefill/decode token events**

Right after a request produces a visible token in either prefill or decode path, emit:

```cpp
BatchRequestEvent event;
event.request_id = request_state.request.request_id;
event.phase = mode;  // "prefill" or "decode"
event.iteration = iteration;
event.emitted_token_id = output.argmax_token_id;
event.generated_token_count = request_state.generated_token_count;
event.kv_cache_seq_len = output.kv_cache_seq_len;
event.event_time_us = NowSteadyMicros();
observer->OnRequestEvent(event);
```

- [ ] **Step 5: Run focused regression tests**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_engine_bridge.py -v
```

Expected:

- service bridge unit tests can later parse `admitted/prefill/decode/finished` event sequences

---

### Task 2: Add CLI JSONL Event Streaming Mode

**Files:**
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/README.md`
- Test: `mytrue_vllm/tests/python/test_service_engine_bridge.py`

- [ ] **Step 1: Add `--stream-events-jsonl` parsing**

Extend `main.cpp` flag parsing with:

```cpp
std::string stream_events_jsonl_path;
```

Accept:

- `--stream-events-jsonl <path>`
- `--stream-events-jsonl -` to mean stdout

- [ ] **Step 2: Implement a concrete observer in `main.cpp`**

Add a small observer that writes one JSON object per line:

```cpp
class JsonlBatchObserver final : public mytrue_vllm::BatchGenerationObserver {
 public:
  explicit JsonlBatchObserver(std::ostream& os) : os_(os) {}

  void OnRequestEvent(const mytrue_vllm::BatchRequestEvent& event) override {
    os_ << "{"
        << "\"request_id\":\"" << event.request_id << "\","
        << "\"phase\":\"" << event.phase << "\","
        << "\"iteration\":" << event.iteration << ","
        << "\"emitted_token_id\":" << event.emitted_token_id << ","
        << "\"generated_token_count\":" << event.generated_token_count << ","
        << "\"kv_cache_seq_len\":" << event.kv_cache_seq_len << ","
        << "\"event_time_us\":" << event.event_time_us
        << "}\n";
    os_.flush();
  }

 private:
  std::ostream& os_;
};
```

- [ ] **Step 3: Wire observer only for batch mode**

When `--requests-json` is used, pass the observer into `GenerateBatch(...)`.

Non-batch single-request mode can keep current behavior in Phase E1.

- [ ] **Step 4: Document the new CLI contract**

In `README.md`, add a short “service shell bridge” note:

- `qwen_infer` still supports `--dump-steps-json`
- when `--stream-events-jsonl -` is present, it also emits request-level JSONL events for service integration

- [ ] **Step 5: Test JSONL event emission with a small batch fixture**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_engine_bridge.py::test_bridge_parses_incremental_jsonl_events -v
```

Expected:

- bridge test sees multiple event rows instead of a single final JSON dump

---

### Task 3: Build Service Models, Request Store, And Batch Window

**Files:**
- Create: `mytrue_vllm/service/__init__.py`
- Create: `mytrue_vllm/service/schemas.py`
- Create: `mytrue_vllm/service/request_store.py`
- Create: `mytrue_vllm/service/batch_window.py`
- Test: `mytrue_vllm/tests/python/test_service_request_store.py`
- Test: `mytrue_vllm/tests/python/test_service_batch_window.py`

- [ ] **Step 1: Define request/response/service event schemas**

Create `schemas.py` with minimal shapes:

```python
from pydantic import BaseModel


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    request_id: str | None = None


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    generated_token_ids: list[int]
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float


class ServiceEvent(BaseModel):
    request_id: str
    phase: str
    emitted_token_id: int | None = None
    generated_token_count: int = 0
    event_time_us: int
```

- [ ] **Step 2: Implement request store with service states**

Create `request_store.py` with:

```python
from dataclasses import dataclass, field
from queue import Queue


@dataclass
class ServiceRequestContext:
    request_id: str
    prompt: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    stream: bool
    state: str = "pending"
    events: Queue = field(default_factory=Queue)
    admission_time_us: int | None = None
    first_token_time_us: int | None = None
    finish_time_us: int | None = None
```

Expose helper methods:

- `mark_queued(...)`
- `mark_admitted(...)`
- `mark_running_phase(...)`
- `append_event(...)`
- `mark_finished(...)`
- `mark_failed(...)`

- [ ] **Step 3: Implement a short-window batch collector**

Create `batch_window.py` with a small accumulator:

```python
class BatchWindow:
    def __init__(self, max_batch_size: int, max_wait_ms: int) -> None:
        ...

    def submit(self, ctx: ServiceRequestContext) -> None:
        ...

    def drain_ready(self) -> list[ServiceRequestContext]:
        ...
```

Phase E1 target:

- requests arriving inside a short window are grouped into one `qwen_infer` batch
- no persistent online merge into an already-running batch

- [ ] **Step 4: Add request-store unit tests**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_request_store.py -v
```

Expected:

- request store validates `pending -> queued -> admitted -> prefill/decode -> finished`
- failure path sets `failed` and preserves message

- [ ] **Step 5: Add batch-window tests**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_batch_window.py -v
```

Expected:

- requests inside the same wait window are grouped
- requests after window expiry start a new batch

---

### Task 4: Build The Engine Bridge

**Files:**
- Create: `mytrue_vllm/service/engine_bridge.py`
- Test: `mytrue_vllm/tests/python/test_service_engine_bridge.py`

- [ ] **Step 1: Implement tokenization handoff**

Use the existing tokenizer script and normalized request materialization path rather than inventing a second tokenization implementation.

Expose:

```python
def tokenize_prompt(model_dir: Path, prompt: str) -> list[int]:
    ...
```

- [ ] **Step 2: Build grouped request payloads for `qwen_infer`**

Add:

```python
def build_requests_payload(contexts: list[ServiceRequestContext]) -> dict:
    return {
        "requests": [
            {
                "request_id": ctx.request_id,
                "token_ids": ctx.prompt_token_ids,
                "max_new_tokens": ctx.max_new_tokens,
                "arrival_iteration": 0,
            }
            for ctx in contexts
        ]
    }
```

- [ ] **Step 3: Launch `qwen_infer` with JSONL streaming enabled**

Add:

```python
def run_batch_and_stream_events(...):
    command = [
        str(qwen_infer_bin),
        "--model-dir", str(model_dir),
        "--requests-json", str(requests_json),
        "--kv-cache-backend", "paged",
        "--max-running-requests", str(max_running_requests),
        "--max-batch-tokens", str(max_batch_tokens),
        "--prefill-chunk-tokens", str(prefill_chunk_tokens),
        "--stream-events-jsonl", "-",
        "--dump-steps-json", str(output_json),
    ]
```

Parse `stdout` line by line into `ServiceEvent`.

- [ ] **Step 4: Push bridge events into request contexts**

For every parsed line:

- locate `ServiceRequestContext`
- transition state into `admitted/prefill/decode/finished`
- record first token timestamp
- append event into the per-request queue for SSE readers

- [ ] **Step 5: Add bridge tests with mocked subprocess JSONL**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_engine_bridge.py -v
```

Expected:

- bridge correctly maps JSONL event lines into request contexts
- final `dump-steps-json` result is merged back into the service response summary

---

### Task 5: Build FastAPI Endpoints And SSE Output

**Files:**
- Create: `mytrue_vllm/service/metrics.py`
- Create: `mytrue_vllm/service/api.py`
- Create: `mytrue_vllm/scripts/run_inference_service.py`
- Test: `mytrue_vllm/tests/python/test_service_api.py`

- [ ] **Step 1: Add lightweight service metrics registry**

Create `metrics.py` with:

```python
@dataclass
class ServiceCounters:
    requests_total: int = 0
    requests_inflight: int = 0
    requests_completed: int = 0
    requests_failed: int = 0


class ServiceMetricsRegistry:
    def begin_request(self) -> None: ...
    def finish_request(self, success: bool) -> None: ...
    def snapshot(self) -> dict[str, int]: ...
```

- [ ] **Step 2: Implement `/generate` non-streaming path**

Create `api.py` with:

```python
app = FastAPI()


@app.post("/generate")
async def generate(request: GenerateRequest):
    ...
```

Behavior:

- tokenize prompt
- create `ServiceRequestContext`
- submit into `BatchWindow`
- wait for final completion
- return `GenerateResponse`

- [ ] **Step 3: Implement `/generate` streaming path**

For `stream=True`, return `StreamingResponse` over `text/event-stream`.

Example event serialization:

```python
async def iter_sse_events(ctx: ServiceRequestContext):
    while True:
        event = await next_event_async(ctx)
        yield f"data: {event.model_dump_json()}\n\n"
        if event.phase in {"finished", "failed"}:
            break
```

- [ ] **Step 4: Add `/healthz` and `/metrics`**

Minimal endpoints:

```python
@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/metrics")
async def metrics():
    return metrics_registry.snapshot()
```

- [ ] **Step 5: Add a runnable service bootstrap**

Create `run_inference_service.py`:

```python
import uvicorn
from mytrue_vllm.service.api import app


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run API tests**

Run:

```powershell
.venv\Scripts\python -m pytest mytrue_vllm/tests/python/test_service_api.py -v
```

Expected:

- `/generate` non-streaming returns final JSON
- `/generate` streaming returns SSE frames
- `/healthz` and `/metrics` respond successfully

---

### Task 6: Document And Validate The Service Shell

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`
- Modify: `mytrue_vllm/docs/README.md`

- [ ] **Step 1: Document startup and curl examples**

Add a new README section:

```powershell
uv run --python 3.12 --with fastapi --with uvicorn python mytrue_vllm/scripts/run_inference_service.py
```

Example request:

```powershell
curl -X POST http://127.0.0.1:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Hello CUDA\",\"max_new_tokens\":8,\"stream\":false}"
```

Streaming example:

```powershell
curl -N -X POST http://127.0.0.1:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Hello CUDA\",\"max_new_tokens\":8,\"stream\":true}"
```

- [ ] **Step 2: Update interview package wording**

In `mytrue_vllm_interview_package.zh-CN.md`, add a short update under the enterprise-facing wording:

- 已补齐文本请求入口与服务壳
- 已支持基础流式输出
- 服务层通过统一请求上下文与运行时指标对接自研引擎

- [ ] **Step 3: Run a focused service test sweep**

Run:

```powershell
.venv\Scripts\python -m pytest ^
  mytrue_vllm/tests/python/test_service_request_store.py ^
  mytrue_vllm/tests/python/test_service_batch_window.py ^
  mytrue_vllm/tests/python/test_service_engine_bridge.py ^
  mytrue_vllm/tests/python/test_service_api.py -v
```

Expected:

- all new Phase E1 service-shell tests pass

---

## Scope Notes

Phase E1 intentionally stops at:

- text request ingress
- grouped batch submission
- incremental JSONL event bridge
- SSE output
- basic request states
- basic metrics

Phase E1 intentionally does **not** yet guarantee:

- true persistent online continuous batching across an already-running service batch
- client-side cancel endpoint
- timeout enforcement
- long-lived engine worker process reuse
- full OpenAI-compatible schema

These items belong to the next control-plane phase after the service shell is standing.
