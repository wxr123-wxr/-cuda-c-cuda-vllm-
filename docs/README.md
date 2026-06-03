# mytrue_vllm Docs

`docs/` collects the project's Chinese deep-dive material: framework walkthroughs, phase-by-phase design logs, and the interview / evidence packaging notes used to keep repository claims aligned with verified results.

## 推荐阅读顺序

1. 先看 [项目首页 README](../README.md)，快速建立项目定位、能力边界和当前验证结果的整体印象。
2. 再看 [GitHub 仓库展示说明](./项目包装/github_repository_showcase.zh-CN.md)，理解这个仓库为什么这样组织，以及哪些说法适合对外使用。
3. 然后看 [框架总览](./框架总览/llm_implementation_framework.md) 与 [详细框架说明](./框架总览/mytrue_vllm_framework_overview_detailed.zh-CN.md)，进入运行时设计与执行链路。
4. 如果你更关心求职 / 面试表达，再看 [项目包装与面试证据包](./项目包装/mytrue_vllm_interview_package.zh-CN.md)。
5. 最后按需回看各阶段文档，理解项目是怎样从 naive runtime 演进到 paged + scheduling + service prototype 的。

## 文档分区

- `框架总览/`
  - 面向“怎么理解整个系统”的文档。
- `项目包装/`
  - 面向“怎么对外展示、怎么讲证据边界”的文档。
- `阶段一/` 到 `阶段十三/`
  - 面向“这个项目怎么一步步做出来”的历史实现记录。

## 1. 框架总览

- [框架总览](./框架总览/llm_implementation_framework.md)
- [详细框架说明](./框架总览/mytrue_vllm_framework_overview_detailed.zh-CN.md)
- [最小使用指南](./框架总览/mytrue_vllm_minimal_usage.zh-CN.md)

这一组材料适合在你已经知道项目大致定位之后继续阅读。重点包括：

- 请求如何进入调度器
- `BatchMetadata` / `ExecutionMetadataArena` 如何把调度语义转成执行语义
- `GPUWorker -> ModelRunner -> DecoderLayer -> kernel` 的完整执行链路
- `PagedKVCache`、`Chunked Prefill`、`Packed Prefill`、`CUDA Graph` 等能力在工程中的实际落点

## 2. 项目包装与面试证据

- [GitHub 仓库展示说明](./项目包装/github_repository_showcase.zh-CN.md)
- [项目包装与面试证据包](./项目包装/mytrue_vllm_interview_package.zh-CN.md)
- [企业内部推理服务原型设计](./项目包装/designs/2026-06-01-enterprise-internal-inference-service-design.zh-CN.md)
- [Resident engine worker 设计](./项目包装/designs/2026-06-01-phase-e4-resident-engine-worker-design.zh-CN.md)
- [项目定位与证据计划](./项目包装/plans/2026-06-01-project-positioning-and-evidence-plan.zh-CN.md)

这一组材料主要回答三个问题：

- 这个项目应该被怎样定位，才更像企业 / 研究型工程原型
- 哪些指标可以安全写入简历、项目陈述和面试回答
- 哪些结果必须带上硬件、模型、工作负载和验证脚本边界

## 3. 历史阶段实现记录

当前阶段目录包括：

- `阶段一/`、`阶段二/`、`阶段三/`、`阶段四/`
- `阶段五/`、`阶段六/`、`阶段七/`
- `阶段八/`、`阶段九/`、`阶段十/`
- `阶段十一/`、`阶段十二/`、`阶段十三/`

建议把这些目录理解为“演进过程存档”，而不是首次阅读入口。它们适合在以下场景使用：

- 你想追溯某个能力是在哪一阶段被引入的
- 你想把设计、计划、总结串起来看完整实现脉络
- 你需要准备“这个项目是怎么一步步做出来的”这类面试问题

如果你只想快速理解当前系统，不建议先从阶段文档开始读。
