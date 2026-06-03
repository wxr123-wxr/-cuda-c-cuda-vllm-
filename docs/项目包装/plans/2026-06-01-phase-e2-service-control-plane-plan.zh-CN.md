# Enterprise Service Control Plane Phase E2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 的服务壳补齐第二阶段控制面能力，支持请求注册、状态查询、排队取消、队列超时、基础 admission/rejection 与对应服务级指标。

**Architecture:** 在现有 `FastAPI + BatchWindow + qwen_infer subprocess bridge` 结构上，新增一个轻量请求注册表，把“服务请求状态机”和“批执行队列”显式衔接起来。Phase E2 只保证排队阶段的取消与超时闭环，以及运行中请求的可观测状态；不承诺中断已启动的整批 `qwen_infer` 子进程。

**Tech Stack:** Python 3.12, FastAPI, pytest, existing `mytrue_vllm/service/*`, existing `qwen_infer` bridge

---

## File Structure

### Control-plane core

- Modify: `mytrue_vllm/service/request_store.py`
  - 扩展服务状态机，增加 `cancelled / timeout / rejected`
  - 补充终态判断、取消标记与状态摘要
- Create: `mytrue_vllm/service/request_registry.py`
  - 维护 request_id -> `ServiceRequestContext` 的注册、查询、移除与 active 计数
- Modify: `mytrue_vllm/service/batch_window.py`
  - 支持按 `request_id` 删除排队请求
  - 支持批量清理终态请求
- Modify: `mytrue_vllm/service/metrics.py`
  - 增加 `requests_cancelled / requests_timeout / requests_rejected`

### API and service orchestration

- Modify: `mytrue_vllm/service/schemas.py`
  - 新增请求状态与取消响应模型
- Modify: `mytrue_vllm/service/api.py`
  - `InferenceService` 接入注册表、admission、队列超时清理
  - 新增 `GET /requests/{request_id}` 与 `POST /requests/{request_id}/cancel`
  - 明确 queued cancel 与 running non-preemptive cancel 的边界

### Tests

- Create: `mytrue_vllm/tests/python/test_service_request_registry.py`
- Modify: `mytrue_vllm/tests/python/test_service_batch_window.py`
- Modify: `mytrue_vllm/tests/python/test_service_request_store.py`
- Create: `mytrue_vllm/tests/python/test_service_control_plane.py`
- Modify: `mytrue_vllm/tests/python/test_service_api.py`

### Docs

- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`
- Modify: `mytrue_vllm/docs/README.md`

---

### Task 1: Lock The Control-Plane Contract With Failing Tests

**Files:**
- Create: `mytrue_vllm/tests/python/test_service_request_registry.py`
- Modify: `mytrue_vllm/tests/python/test_service_request_store.py`
- Modify: `mytrue_vllm/tests/python/test_service_batch_window.py`
- Create: `mytrue_vllm/tests/python/test_service_control_plane.py`
- Modify: `mytrue_vllm/tests/python/test_service_api.py`

- [ ] **Step 1: Add request-registry red tests**

Write tests that expect:

- `ServiceRequestRegistry.register(ctx)`
- `ServiceRequestRegistry.get(request_id)`
- `ServiceRequestRegistry.active_count()`
- `ServiceRequestRegistry.remove(request_id)`
- `ServiceRequestRegistry.snapshot(request_id)` returns a dict summary

- [ ] **Step 2: Add request-context red tests for new terminal states**

Extend `test_service_request_store.py` with:

- `mark_cancelled(...)` sets `state == "cancelled"` and closes the completion event
- `mark_timeout(...)` sets `state == "timeout"`
- `mark_rejected(...)` sets `state == "rejected"`
- `is_terminal()` returns `True` for `finished / failed / cancelled / timeout / rejected`

- [ ] **Step 3: Add batch-window red tests for queued removal**

Extend `test_service_batch_window.py` with:

- `remove("a")` removes the queued request and preserves later requests
- removing the final queued request resets the internal window start

- [ ] **Step 4: Add service/control-plane red tests**

Create `test_service_control_plane.py` to cover:

- queued request can be cancelled before dispatch
- queue timeout marks a request as `timeout`
- over-limit request is `rejected`
- running request cancel returns a non-preemptive response instead of pretending success

- [ ] **Step 5: Add API red tests**

Extend `test_service_api.py` with:

- `GET /requests/{request_id}` returns state summary
- `POST /requests/{request_id}/cancel` returns cancellation result
- missing request returns `404`

- [ ] **Step 6: Run the new tests and verify RED**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest --with fastapi --with httpx --with uvicorn python -m pytest ^
  mytrue_vllm/tests/python/test_service_request_store.py ^
  mytrue_vllm/tests/python/test_service_batch_window.py ^
  mytrue_vllm/tests/python/test_service_request_registry.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_api.py -v
```

Expected:

- tests fail because registry, new states, cancel/query endpoints, and timeout/admission logic do not exist yet

---

### Task 2: Implement Request State And Registry

**Files:**
- Modify: `mytrue_vllm/service/request_store.py`
- Create: `mytrue_vllm/service/request_registry.py`

- [ ] **Step 1: Add new terminal-state helpers in `request_store.py`**

Implement:

- `mark_cancelled(finish_time_us: int, reason: str = "cancelled")`
- `mark_timeout(finish_time_us: int, reason: str = "queue_timeout")`
- `mark_rejected(finish_time_us: int, reason: str)`
- `is_terminal() -> bool`
- `summary() -> dict`

- [ ] **Step 2: Keep request metrics coherent across all terminal states**

Ensure:

- `finish_time_us` and `finish_reason` update for all terminal states
- `completion_event.set()` happens for all terminal states
- `total_latency_us` refreshes when a request is cancelled, timed out, rejected, or failed

- [ ] **Step 3: Implement `ServiceRequestRegistry`**

Create a thread-safe registry with:

- `register(ctx: ServiceRequestContext) -> None`
- `get(request_id: str) -> ServiceRequestContext | None`
- `remove(request_id: str) -> ServiceRequestContext | None`
- `active_count() -> int`
- `snapshot(request_id: str) -> dict | None`

- [ ] **Step 4: Run focused GREEN tests for request-state and registry**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_request_store.py ^
  mytrue_vllm/tests/python/test_service_request_registry.py -v
```

Expected:

- all request-state and registry tests pass

---

### Task 3: Implement Queue Removal, Timeout Pruning, And Expanded Metrics

**Files:**
- Modify: `mytrue_vllm/service/batch_window.py`
- Modify: `mytrue_vllm/service/metrics.py`

- [ ] **Step 1: Add queue-removal primitives to `batch_window.py`**

Implement:

- `remove(request_id: str) -> ServiceRequestContext | None`
- `filter_pending(predicate) -> list[ServiceRequestContext]`

Behavior:

- removing the last queued item clears `_window_start_ms`
- filtered terminal requests are removed without disturbing remaining order

- [ ] **Step 2: Expand service counters in `metrics.py`**

Add:

- `requests_cancelled`
- `requests_timeout`
- `requests_rejected`

Replace the boolean-only `finish_request(success)` path with a reason-aware update method such as:

- `finish_request(final_state: str) -> None`

- [ ] **Step 3: Keep metrics backward-compatible for snapshot callers**

`snapshot()` should still return a flat `dict[str, int]`, now including the new counters.

- [ ] **Step 4: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_batch_window.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py -v
```

Expected:

- batch-window removal tests pass
- control-plane tests still fail only on service/API integration gaps

---

### Task 4: Wire The Control Plane Into `InferenceService`

**Files:**
- Modify: `mytrue_vllm/service/schemas.py`
- Modify: `mytrue_vllm/service/api.py`

- [ ] **Step 1: Add control-plane schemas**

In `schemas.py`, add:

- `RequestStatusResponse`
- `CancelRequestResponse`

Suggested fields:

- `request_id`
- `state`
- `finish_reason`
- `error_message`
- `generated_token_ids`
- `queue_wait_ms`
- `ttft_ms`
- `total_latency_ms`

- [ ] **Step 2: Extend `InferenceService.__init__` with control-plane limits**

Add config fields such as:

- `max_service_requests`
- `max_prompt_tokens`
- `queue_timeout_s`

- [ ] **Step 3: Register requests and enforce admission**

In `_submit_request(...)`:

- reject when prompt tokens exceed `max_prompt_tokens`
- reject when active registry size exceeds `max_service_requests`
- register successful requests in the registry before entering the batch window

- [ ] **Step 4: Add queue-timeout pruning before dispatch**

In `_dispatch_loop(...)`:

- scan queued requests
- mark expired ones as `timeout`
- remove them from both registry-active flow and batch window

- [ ] **Step 5: Add queued cancellation support**

Implement service methods:

- `get_request_status(request_id: str) -> dict | None`
- `cancel_request(request_id: str) -> dict | None`

Behavior:

- queued requests are removed from the batch window and marked `cancelled`
- terminal requests return current state without double-finishing
- running `prefill/decode` requests return a truthful non-preemptive response, e.g. `accepted=False`

- [ ] **Step 6: Add API endpoints**

In `create_app(...)`, add:

- `GET /requests/{request_id}`
- `POST /requests/{request_id}/cancel`

Use `404` for missing request ids.

- [ ] **Step 7: Update request finalization paths**

Whenever a request leaves active processing, make sure:

- metrics use final state rather than success boolean
- registry entries remain queryable long enough for status lookups
- terminal states are not overwritten by later bookkeeping

- [ ] **Step 8: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest --with fastapi --with httpx --with uvicorn python -m pytest ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_api.py -v
```

Expected:

- control-plane tests pass
- API tests pass including status and cancel endpoints

---

### Task 5: Document The New Boundary And Verify End-To-End

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

- [ ] **Step 1: Document control-plane capabilities**

Add to `README.md`:

- queue-stage cancel support
- request-status query support
- queue timeout and admission rejection support
- explicit limitation that running batch preemption is not supported yet

- [ ] **Step 2: Update interview/package wording**

In `mytrue_vllm_interview_package.zh-CN.md`, add that the service shell now includes:

- request lifecycle control-plane
- queued cancellation and timeout enforcement
- service-level rejection and request-state observability

- [ ] **Step 3: Update docs index**

Add the Phase E2 plan to `mytrue_vllm/docs/README.md`.

- [ ] **Step 4: Run the full service-layer verification sweep**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest --with fastapi --with httpx --with uvicorn python -m pytest ^
  mytrue_vllm/tests/python/test_service_request_store.py ^
  mytrue_vllm/tests/python/test_service_batch_window.py ^
  mytrue_vllm/tests/python/test_service_request_registry.py ^
  mytrue_vllm/tests/python/test_service_engine_bridge.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_api.py ^
  mytrue_vllm/tests/python/test_service_runner.py -v
```

Expected:

- all service-shell and control-plane tests pass

- [ ] **Step 5: Run a real service smoke check**

Start the service with:

```powershell
uv run --python 3.12 --no-project --with fastapi --with uvicorn --with transformers python mytrue_vllm/scripts/run_inference_service.py --model-dir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-0.5B-Instruct --qwen-infer-bin E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe --port 18082
```

Then validate:

- `GET /healthz`
- `POST /generate`
- `GET /requests/{request_id}`
- `POST /requests/{request_id}/cancel` for a queued test request
- `GET /metrics`

Expected:

- status endpoint returns structured request state
- queued cancel returns a truthful control-plane response
- metrics include `requests_cancelled / requests_timeout / requests_rejected`

---

## Scope Notes

Phase E2 intentionally adds:

- request registry
- status query
- queued cancellation
- queue timeout
- admission rejection
- expanded service counters

Phase E2 intentionally does **not** yet add:

- preemption of an already-running `qwen_infer` batch subprocess
- persistent long-lived engine worker reuse
- OpenAI-compatible full schema
- service-side online merge into an already-running batch
