# Phase E3 Service Benchmark And Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 补齐服务级压测、报告生成与证据包接入能力，使 E1/E2 服务原型具备统一的服务级验证出口。

**Architecture:** 在现有 `FastAPI + InferenceService + evidence bundle` 基础上，新增加载工作负载清单的 HTTP 压测脚本、服务级报告渲染脚本，以及一个负责启动服务并执行压测的 PowerShell 入口。实现仍然保持服务层很薄，只围绕请求观测与证据产物扩展。

**Tech Stack:** Python 3.12, stdlib `urllib`/threading, PowerShell, pytest, existing `mytrue_vllm/service/*`, existing report layout under `reports/`

---

## File Structure

### Workload and report artifacts

- Create: `mytrue_vllm/tests/fixtures/service/mixed_generate_workload.json`
  - 服务级压测工作负载清单，描述同步 / 流式混合请求与延迟到达
- Create: `mytrue_vllm/scripts/benchmark_inference_service.py`
  - 对运行中的 HTTP 服务回放请求并采集客户端指标
- Create: `mytrue_vllm/scripts/render_service_benchmark_report.py`
  - 汇总请求结果与服务端计数器，生成 `summary.json` / `summary.md`
- Create: `mytrue_vllm/scripts/run_service_validation.ps1`
  - 启动服务、等待健康检查、执行压测、停止服务、输出报告

### Runtime/service surface

- Modify: `mytrue_vllm/scripts/run_inference_service.py`
  - 暴露 E2 已有但 CLI 尚未开放的服务配置项

### Tests

- Create: `mytrue_vllm/tests/python/test_service_benchmark.py`
- Create: `mytrue_vllm/tests/python/test_service_benchmark_report.py`
- Create: `mytrue_vllm/tests/python/test_service_validation_runner.py`

### Docs and evidence

- Modify: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

---

### Task 1: Lock The Service Benchmark Contract With Failing Tests

**Files:**
- Create: `mytrue_vllm/tests/python/test_service_benchmark.py`
- Create: `mytrue_vllm/tests/python/test_service_benchmark_report.py`
- Create: `mytrue_vllm/tests/python/test_service_validation_runner.py`

- [ ] **Step 1: Add workload-loading and aggregation red tests**

在 `test_service_benchmark.py` 中覆盖：

- `load_workload(...)` 支持 `prompt` 与 `prompt_file`
- `summarize_results(...)` 能计算成功数、失败数、token 总数、吞吐、p50/p95
- 流式请求的 `stream_ttft_ms` 只在流式成功请求上统计

- [ ] **Step 2: Add benchmark main-flow red tests**

在 `test_service_benchmark.py` 中覆盖：

- `run_workload(...)` 能按 `delay_ms` 分批提交请求
- 请求结果会写入 `requests.json`
- 会抓取 `/metrics` 并写入 `service_metrics.json`

- [ ] **Step 3: Add report-renderer red tests**

在 `test_service_benchmark_report.py` 中覆盖：

- `build_summary_payload(...)` 包含 `environment / workload_summary / service_metrics / request_results`
- `render_summary_markdown(...)` 包含“环境摘要 / 服务级核心结果 / 服务端计数器 / 请求级摘要”

- [ ] **Step 4: Add PowerShell runner red tests**

在 `test_service_validation_runner.py` 中覆盖：

- `run_service_validation.ps1 --help` 能正常输出
- 文本中包含 `--model-dir`、`--qwen-infer-bin` 或对应参数说明

- [ ] **Step 5: Run the new tests and verify RED**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_benchmark.py ^
  mytrue_vllm/tests/python/test_service_benchmark_report.py ^
  mytrue_vllm/tests/python/test_service_validation_runner.py -v
```

Expected:

- tests fail because the benchmark scripts and runner do not exist yet

---

### Task 2: Implement The Benchmark Driver And Workload Fixture

**Files:**
- Create: `mytrue_vllm/tests/fixtures/service/mixed_generate_workload.json`
- Create: `mytrue_vllm/scripts/benchmark_inference_service.py`

- [ ] **Step 1: Add the checked-in mixed workload fixture**

写入一组最小混合同步 / 流式请求，覆盖：

- 4 到 6 个请求
- 长短 prompt 混合
- `stream=true/false` 混合
- `delay_ms=0/20/40` 这类分批到达

- [ ] **Step 2: Implement workload normalization helpers**

在 `benchmark_inference_service.py` 中实现：

- `load_workload(path: Path) -> list[dict[str, Any]]`
- `resolve_prompt(entry, base_dir) -> str`

- [ ] **Step 3: Implement request execution helpers**

实现：

- `execute_sync_request(...)`
- `execute_stream_request(...)`
- `fetch_service_metrics(base_url: str) -> dict[str, Any]`

要求：

- 尽量只用标准库
- SSE 路径统计首个有效事件时间
- 请求失败时保留 `error_message` 与 HTTP 状态码

- [ ] **Step 4: Implement batch workload execution and summary**

实现：

- `run_workload(...)`
- `summarize_results(...)`
- `write_artifacts(...)`
- `main()`

- [ ] **Step 5: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_benchmark.py -v
```

Expected:

- benchmark helper and main-flow tests pass

---

### Task 3: Implement The Service Report Renderer

**Files:**
- Create: `mytrue_vllm/scripts/render_service_benchmark_report.py`
- Create: `mytrue_vllm/tests/python/test_service_benchmark_report.py`

- [ ] **Step 1: Implement summary payload builder**

实现：

- `build_summary_payload(...)`
- `build_resume_mapping(...)`

要求：

- 风格与 `render_resume_metrics_report.py` / `render_validation_report.py` 对齐
- 明确区分服务级结果与已有底层引擎结果

- [ ] **Step 2: Implement markdown renderer**

实现：

- `render_summary_markdown(summary) -> str`

至少输出：

- 环境摘要
- 服务级核心结果
- 服务端计数器
- 请求样本摘要
- 项目表述映射建议

- [ ] **Step 3: Implement CLI entrypoint**

支持从：

- `environment.json`
- `requests.json`
- `service_metrics.json`

生成：

- `summary.json`
- `summary.md`

- [ ] **Step 4: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_benchmark_report.py -v
```

Expected:

- report builder tests pass

---

### Task 4: Add The Service Validation Runner And Bundle Integration

**Files:**
- Create: `mytrue_vllm/scripts/run_service_validation.ps1`
- Modify: `mytrue_vllm/scripts/run_inference_service.py`
- Modify: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
- Create: `mytrue_vllm/tests/python/test_service_validation_runner.py`

- [ ] **Step 1: Extend `run_inference_service.py` CLI surface**

补齐：

- `--request-timeout-s`
- `--queue-timeout-s`
- `--max-service-requests`
- `--max-prompt-tokens`

保持默认值与 `InferenceService` 一致。

- [ ] **Step 2: Implement `run_service_validation.ps1`**

要求：

- 启动 `uv run ... run_inference_service.py`
- 等待 `/healthz`
- 调用 `benchmark_inference_service.py`
- 停止服务进程
- 输出最终报告目录

- [ ] **Step 3: Integrate service validation into `run_interview_evidence_bundle.ps1`**

新增：

- `service_validation_dir`
- `service_summary_json`
- `service_summary_md`

并在 `bundle_summary.md` 中补充服务级证据说明。

- [ ] **Step 4: Run focused GREEN tests**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest python -m pytest ^
  mytrue_vllm/tests/python/test_service_validation_runner.py ^
  mytrue_vllm/tests/python/test_service_runner.py -v
```

Expected:

- runner-related tests pass

---

### Task 5: Update Docs And Run End-To-End Verification

**Files:**
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Modify: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

- [ ] **Step 1: Document the new E3 scope**

在 README 和项目包装文档中补充：

- 服务级压测入口
- 生成的服务级报告
- interview evidence bundle 新增服务级证据目录

- [ ] **Step 2: Run the full Python verification sweep**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest --with fastapi --with httpx --with uvicorn python -m pytest ^
  mytrue_vllm/tests/python/test_service_request_store.py ^
  mytrue_vllm/tests/python/test_service_batch_window.py ^
  mytrue_vllm/tests/python/test_service_request_registry.py ^
  mytrue_vllm/tests/python/test_service_engine_bridge.py ^
  mytrue_vllm/tests/python/test_service_control_plane.py ^
  mytrue_vllm/tests/python/test_service_api.py ^
  mytrue_vllm/tests/python/test_service_runner.py ^
  mytrue_vllm/tests/python/test_service_benchmark.py ^
  mytrue_vllm/tests/python/test_service_benchmark_report.py ^
  mytrue_vllm/tests/python/test_service_validation_runner.py -v
```

Expected:

- all service-related tests pass

- [ ] **Step 3: Run a real service validation smoke**

Run:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_service_validation.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -QwenInferBin E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe
```

Expected:

- 输出 `reports/service_validation/<timestamp>/`
- 生成 `requests.json`
- 生成 `service_metrics.json`
- 生成 `summary.json`
- 生成 `summary.md`

- [ ] **Step 4: Run a refreshed interview evidence bundle smoke**

Run:

```powershell
powershell -ExecutionPolicy Bypass -File mytrue_vllm/scripts/run_interview_evidence_bundle.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct `
  -QwenInferBin E:\VLLM_program\vllm\vllm-main\mytrue_vllm\build\Release\qwen_infer.exe `
  -SkipNsys
```

Expected:

- `bundle_index.json` 新增服务级报告入口
- `bundle_summary.md` 新增服务级验证说明

---

## Scope Notes

Phase E3 intentionally adds:

- service workload replay
- client-observed request metrics
- service counter snapshots
- service summary artifacts
- bundle-level service evidence integration

Phase E3 intentionally does **not** yet add:

- online batch preemption
- OpenAI-compatible public API surface
- long-running persistent engine worker pool redesign
- production-grade auth / multi-tenant governance
