# Project Positioning And Evidence Bundle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 `mytrue_vllm` 补齐一套面向简历、面试和项目展示的正式包装材料，把已有 benchmark / validation / Nsight 产物收束成统一口径的“项目定位 + 指标定义 + 证据入口”。

**Architecture:** 这次工作不改动 runtime 主逻辑，重点新增一份项目包装文档、一条统一证据入口脚本，并把根 README 与 docs 索引补齐。所有对外表述都以仓库内现有 `reports/` 与 `scripts/` 为事实来源，明确区分“本机已验证”“架构兼容”“当前不应直接认领”的边界。

**Tech Stack:** Markdown, PowerShell, existing Python benchmark/report scripts, Nsight Systems artifacts

---

### Task 1: 固化项目定位与简历口径

**Files:**
- Create: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`
- Modify: `mytrue_vllm/docs/README.md`

- [ ] **Step 1: 收集可直接引用的本地证据**

从以下文件抽取稳定口径：

- `mytrue_vllm/reports/resume_metrics/2026-05-09_15-48-59/summary.json`
- `mytrue_vllm/reports/resume_metrics/2026-05-09_15-48-59/continuous_vs_static.json`
- `mytrue_vllm/reports/nsys_hotspot/2026-05-11_17-06-21/nsys_summary.json`

必须覆盖的字段：

- `tokens_per_s`
- `ttft_ms`
- `tpot_ms`
- `peak_memory_mb`
- `slack_ratio`
- `tokens_per_s_gain_pct`
- `cudaMemcpyAsync.time_pct`
- `cuda_mem_time.host_to_device_pct`

- [ ] **Step 2: 写正式项目包装文档**

文档必须包含以下版块：

- 项目建议定位
- 推荐简历详细版
- 推荐简历精简版
- 已验证 / 可写成架构能力 / 当前不建议直接认领
- benchmark 方法与基线定义
- 证据文件位置
- 一键证据包使用方式

- [ ] **Step 3: 更新 docs 索引**

在 `mytrue_vllm/docs/README.md` 中新增“项目包装”入口，并保留框架总览与阶段档案的快速导航。

### Task 2: 提供统一证据包入口

**Files:**
- Create: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
- Modify: `mytrue_vllm/README.md`

- [ ] **Step 1: 新增 PowerShell 编排脚本**

脚本职责：

- 接收 `ModelDir / QwenInferBin / OutputRoot / SkipNsys`
- 统一创建 `reports/interview_evidence/<timestamp>/`
- 调用：
  - `mytrue_vllm/scripts/run_resume_metrics.ps1`
  - `mytrue_vllm/scripts/run_local_validation.ps1`
- 在 bundle 根目录生成：
  - `bundle_summary.md`
  - `bundle_index.json`

- [ ] **Step 2: 在 README 暴露正式入口**

根 README 必须新增：

- 项目包装文档链接
- 一键证据包命令
- 证据目录说明
- “当前验证边界”的简短提醒

### Task 3: 最小验证

**Files:**
- Test: `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`
- Test: `mytrue_vllm/docs/项目包装/mytrue_vllm_interview_package.zh-CN.md`

- [ ] **Step 1: 校验 PowerShell 脚本语法**

Run:

```powershell
$errors = $null
[System.Management.Automation.Language.Parser]::ParseFile(
  "E:\VLLM_program\vllm\vllm-main\mytrue_vllm\scripts\run_interview_evidence_bundle.ps1",
  [ref]$null,
  [ref]$errors
) | Out-Null
if ($errors.Count -ne 0) { throw ($errors | Out-String) }
```

Expected: no parse error

- [ ] **Step 2: 快速检查文档引用路径**

Run:

```powershell
Get-Content "E:\VLLM_program\vllm\vllm-main\mytrue_vllm\docs\项目包装\mytrue_vllm_interview_package.zh-CN.md" -TotalCount 40
Get-Content "E:\VLLM_program\vllm\vllm-main\mytrue_vllm\README.md" -TotalCount 120
```

Expected: 新增“项目包装/证据包”入口与命令说明
