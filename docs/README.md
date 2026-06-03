# mytrue_vllm Docs
 
## Phase E4
 
- `run_inference_service.py` now supports `--service-engine-mode oneshot|resident`
- `resident` is the recommended validation mode for the resident worker service path
- resident worker design: `./项目包装/designs/2026-06-01-phase-e4-resident-engine-worker-design.zh-CN.md`
- resident worker plan: `./项目包装/plans/2026-06-01-phase-e4-resident-engine-worker-plan.zh-CN.md`

`mytrue_vllm/docs/` 用来集中存放框架设计、阶段计划/总结，以及面向简历和面试展示的项目包装材料。

## 最新入口

- [项目 README](../README.md)
- [项目包装与面试证据包](./项目包装/mytrue_vllm_interview_package.zh-CN.md)
- [企业内部推理服务原型设计](./项目包装/designs/2026-06-01-enterprise-internal-inference-service-design.zh-CN.md)
- [Phase E1 服务壳实现计划](./项目包装/plans/2026-06-01-phase-e1-enterprise-service-shell-plan.zh-CN.md)
- [Phase E2 控制面实现计划](./项目包装/plans/2026-06-01-phase-e2-service-control-plane-plan.zh-CN.md)
- [Phase E3 服务级压测与报告设计](./项目包装/designs/2026-06-01-phase-e3-service-benchmark-and-report-design.zh-CN.md)
- [Phase E3 服务级压测与报告计划](./项目包装/plans/2026-06-01-phase-e3-service-benchmark-and-report-plan.zh-CN.md)
- [服务壳启动脚本](../scripts/run_inference_service.py)
- [服务级验证脚本](../scripts/run_service_validation.ps1)
- [项目包装实施计划](./项目包装/plans/2026-06-01-project-positioning-and-evidence-plan.zh-CN.md)
- [最小使用指南](./框架总览/mytrue_vllm_minimal_usage.zh-CN.md)
- [框架总览](./框架总览/llm_implementation_framework.md)

## 项目包装

- `项目包装/`
  - `mytrue_vllm_interview_package.zh-CN.md`
  - `designs/`
  - `plans/`

当前项目包装入口已经补齐一版“服务 + 引擎一体化原型”材料，对应内容包括：

- 企业内部文本生成接入场景下的服务化设计说明
- `qwen_infer --stream-events-jsonl` 事件桥接契约
- `FastAPI` 服务壳、SSE 输出、基础请求状态与指标
- `Phase E2` 请求控制面：状态查询、排队取消、队列超时与拒绝计数
- `Phase E3` 服务级验证：混合同步/流式请求回放、客户端时延聚合、服务端计数器快照与统一摘要报告

这一组文档主要回答三个问题：

- 这个项目最适合怎样定位
- 简历里哪些数字和说法是安全的
- 如何一键生成 benchmark / validation / Nsight 证据包

## 目录结构

- `框架总览/`
  - 框架设计与使用说明
- `项目包装/`
  - 面试与简历包装、证据链入口
- `阶段一/` 到 `阶段十三/`
  - 分阶段设计、计划与阶段总结

## 快速跳转

- [框架总览](./框架总览/llm_implementation_framework.md)
- [详细框架说明](./框架总览/mytrue_vllm_framework_overview_detailed.zh-CN.md)
- [项目包装与面试证据包](./项目包装/mytrue_vllm_interview_package.zh-CN.md)
- [企业内部推理服务原型设计](./项目包装/designs/2026-06-01-enterprise-internal-inference-service-design.zh-CN.md)
- [Phase E1 服务壳实现计划](./项目包装/plans/2026-06-01-phase-e1-enterprise-service-shell-plan.zh-CN.md)
- [阶段十一总结](./阶段十一/summaries/2026-05-08-phase11c11d-summary.zh-CN.md)
- [阶段十三简历指标计划](./阶段十三/plans/2026-05-09-phase13-qwen15b-resume-metrics-plan.zh-CN.md)
