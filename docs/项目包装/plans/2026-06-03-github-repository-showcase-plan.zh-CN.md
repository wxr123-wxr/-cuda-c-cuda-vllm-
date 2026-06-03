# GitHub Repository Showcase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `mytrue_vllm` 仓库包装成面向招聘面试官的企业 / 研究型高性能推理原型展示入口。

**Architecture:** 仅改造展示层，不触碰运行时逻辑。根 `README.md` 负责英文首屏展示，`docs/README.md` 负责中文导航，`docs/项目包装/` 新增一份仓库展示说明文档承接项目定位与证据边界。

**Tech Stack:** Markdown, PowerShell, Git, existing repo docs structure

---

### Task 1: 写入展示层设计与计划文档

**Files:**
- Create: `docs/项目包装/designs/2026-06-03-github-repository-showcase-design.zh-CN.md`
- Create: `docs/项目包装/plans/2026-06-03-github-repository-showcase-plan.zh-CN.md`

- [ ] Step 1: 写入设计文档
- [ ] Step 2: 写入实现计划
- [ ] Step 3: 自检文档中的目标、范围、非目标是否一致

### Task 2: 重写根 README 为英文首页展示版

**Files:**
- Modify: `README.md`

- [ ] Step 1: 重新组织首页结构为 hero / features / verified results / architecture / quick start / docs / scope / roadmap
- [ ] Step 2: 将旧版阶段性大段边界说明下沉，只保留必要范围提示
- [ ] Step 3: 将路径示例改为独立仓库根目录写法，不再使用 `mytrue_vllm/` 前缀
- [ ] Step 4: 将所有指标替换为仓库中现有可验证数字

### Task 3: 重写 docs 导航入口

**Files:**
- Modify: `docs/README.md`

- [ ] Step 1: 清理当前乱码观感并改写为干净的中文导航
- [ ] Step 2: 增加推荐阅读顺序
- [ ] Step 3: 将文档分为“框架总览 / 项目包装 / 历史阶段文档”三层

### Task 4: 新增仓库展示说明文档

**Files:**
- Create: `docs/项目包装/github_repository_showcase.zh-CN.md`

- [ ] Step 1: 说明仓库首页的对外定位
- [ ] Step 2: 说明哪些结果可安全用于简历与面试
- [ ] Step 3: 说明哪些结论必须带边界条件

### Task 5: 验证链接与结果

**Files:**
- Verify only

- [ ] Step 1: 运行 `git diff --check`
- [ ] Step 2: 运行自定义 Markdown 链接校验，检查 `README.md` 与 `docs/README.md`
- [ ] Step 3: 查看 `git status --short`，确认只包含预期展示层改动
