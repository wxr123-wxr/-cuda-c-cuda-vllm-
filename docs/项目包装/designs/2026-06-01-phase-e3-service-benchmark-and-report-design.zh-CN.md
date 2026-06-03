# Phase E3 服务级压测与报告闭环设计

## 1. 背景

`mytrue_vllm` 目前已经具备两层服务化能力：

- `Phase E1`：最小服务壳，支持 `/generate`、`/healthz`、`/metrics` 与 SSE 流式输出
- `Phase E2`：请求控制面，支持状态查询、排队取消、队列超时与 admission 拒绝

这两层已经让项目从“离线推理程序”演进到“可接入的内部推理服务原型”，但仍然缺少一层非常关键的工程证据：

- 服务端如何承接一组真实混合请求
- 客户端视角的首 Token 延迟、总时延、流式行为如何统计
- 服务端计数器与客户端采样结果如何统一出报告
- 如何一键生成“服务级证据产物”

因此 `Phase E3` 的目标不是继续扩张服务功能，而是补齐“服务级证据闭环”。

## 2. 目标

本阶段新增一套最小但完整的服务级验证链路：

1. 启动本地推理服务
2. 回放一组混合同步 / 流式请求负载
3. 采集客户端视角的请求级指标
4. 拉取服务端计数器快照
5. 统一生成 `summary.json` 与 `summary.md`
6. 将该结果接入现有 `interview evidence bundle`

完成后，项目对外可以更自然地表述为：

“自研 C++/CUDA 推理引擎之上，补齐了企业内部文本生成服务原型所需的接入、控制与服务级验证闭环。”

## 3. 非目标

本阶段明确不做：

- OpenAI 全协议兼容
- 运行中 batch 抢占或 decode 级中断
- 多租户、鉴权、RBAC、审计
- 多模型路由或模型热切换
- 分布式推理与多卡并行
- 在线真实生产流量回放平台

## 4. 设计原则

### 4.1 服务层继续保持薄

服务层仍然只承担：

- HTTP 接入
- 请求生命周期控制
- 结果流式输出
- 指标汇总与报告生成

真正的模型执行、批调度、分页 KV、CUDA Graph 等核心价值继续留在引擎层。

### 4.2 复用已有证据体系

新的服务级报告风格尽量对齐现有：

- `resume_metrics`
- `local_validation`
- `interview_evidence_bundle`

避免再造一套完全割裂的脚本与报告格式。

### 4.3 客户端与服务端指标分层表达

服务级报告同时保留两类信息：

- 客户端观测值：总时延、首 Token 时延、吞吐、成功率
- 服务端观测值：`/metrics` 返回的请求计数器

这样既能说明“上层业务看到什么”，也能说明“服务内部记录了什么”。

## 5. 总体方案

本阶段新增四个核心部件。

### A. 服务压测负载清单

新增一个 JSON 负载文件，描述一组待发送请求。每条请求支持：

- `request_id`
- `prompt` 或 `prompt_file`
- `max_new_tokens`
- `stream`
- `delay_ms`

其中 `delay_ms` 用于模拟“分批到达”的服务请求，而不是一次性把所有请求同时打到接口。

### B. 服务压测执行器

新增一个 Python 脚本，直接对已启动的 HTTP 服务发请求，并收集：

- HTTP 状态码
- 是否成功
- 返回文本或报错信息
- 客户端总时延
- 流式首 Token 时延
- 输出 token 数

同步请求通过 `/generate` 的普通 JSON 响应完成统计，流式请求通过 SSE 逐行读取事件并统计首个非终态事件的到达时间。

### C. 服务级报告渲染器

新增一个轻量报告脚本，把压测原始请求结果与 `/metrics` 计数器组合起来，统一产出：

- `summary.json`
- `summary.md`

报告聚焦以下指标：

- `requests_total`
- `requests_succeeded`
- `requests_failed`
- `requests_streaming`
- `requests_non_streaming`
- `request_throughput_rps`
- `output_tokens_per_s`
- `latency_ms_p50 / p95`
- `stream_ttft_ms_p50 / p95`
- 服务端 `requests_completed / failed / cancelled / timeout / rejected`

### D. PowerShell 一键验证入口

新增一个 PowerShell 包装脚本，负责：

1. 启动 `run_inference_service.py`
2. 轮询 `/healthz` 等待服务就绪
3. 执行服务压测脚本
4. 停止服务进程
5. 输出报告目录

这个入口对齐现有 `run_resume_metrics.ps1` 与 `run_local_validation.ps1` 的使用体验。

## 6. 产物结构

建议输出到：

`mytrue_vllm/reports/service_validation/<timestamp>/`

目录下至少包含：

- `workload.json`
- `requests.json`
- `service_metrics.json`
- `summary.json`
- `summary.md`

如需追踪服务进程，也可以额外保留：

- `service_stdout.log`
- `service_stderr.log`

## 7. 关键指标定义

### 7.1 客户端请求级指标

- `total_latency_ms`：客户端发起请求到收到最终结果的总耗时
- `stream_ttft_ms`：仅对流式请求统计，从发起请求到收到首个有效事件的耗时
- `generated_token_count`：根据返回的 `generated_token_ids` 或事件中的累计 token 数得到

### 7.2 服务级聚合指标

- `request_throughput_rps`：成功完成的请求数除以整轮压测墙钟时间
- `output_tokens_per_s`：成功请求输出 token 总数除以整轮压测墙钟时间
- `success_rate`：成功请求数 / 总请求数

### 7.3 服务端控制面计数器

直接复用 `/metrics` 的返回值：

- `requests_total`
- `requests_inflight`
- `requests_completed`
- `requests_failed`
- `requests_cancelled`
- `requests_timeout`
- `requests_rejected`

## 8. 与当前项目主线的关系

本阶段不会削弱引擎价值，反而会把引擎成果以更可信的形式呈现出来：

- 引擎层证明“为什么性能与显存行为有意义”
- 服务层证明“这些能力如何接入上层业务并被测量”

因此 `Phase E3` 是“项目包装增强”，不是“技术重心漂移”。

## 9. 实施边界

为了控制复杂度，本阶段先只验证：

- 单机单卡
- 单服务实例
- 单模型目录
- 一组固定混合请求负载

后续如果需要扩展到更强的企业化叙事，可以在此基础上继续加：

- 多工作负载 profile
- 服务级 admission / cancel 专项场景
- 更长时间的 soak test
- Prometheus 风格导出

## 10. 结论

`Phase E3` 的核心价值在于：把现有的“服务壳 + 控制面”继续闭环成“服务级验证入口 + 服务级报告产物 + 统一证据包接入”。

这会让 `mytrue_vllm` 更像一个真实可落地的实验室/研究所/企业内部推理服务原型，而不只是一个底层推理 demo。
