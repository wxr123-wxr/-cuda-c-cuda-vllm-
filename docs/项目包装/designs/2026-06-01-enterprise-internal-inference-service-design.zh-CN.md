# 企业内部高并发大模型推理服务原型设计

## 1. 设计背景

`mytrue_vllm` 当前最强的部分是自研推理引擎能力：

- `Paged KV-Cache`
- `Continuous Batching`
- `Chunked Prefill`
- `Token Packing`
- `CUDA Graph`
- `Nsight Systems + runtime telemetry`

这些能力已经足够支撑“高性能推理引擎原型”的定位，但如果直接用于简历或面试，项目仍然容易被理解成“自研 CUDA demo”或“框架机制复现项目”。核心原因不是底层不够强，而是上层缺少一个明确的服务化落点。

为了让项目更贴近实验室、研究所和企业内部真实场景，本设计将 `mytrue_vllm` 重新定义为：

**企业内部高并发大模型推理服务原型（自研 C++/CUDA 推理引擎）**

这个定位的目标不是把项目包装成一个大而全的平台，而是把现有引擎托举成一个：

- 可接业务请求
- 可并发调度
- 可流式返回
- 可压测
- 可出运行报告
- 可说明容量边界

的内部推理服务原型。

## 2. 目标定位

### 2.1 目标系统

目标系统是一套**服务层与推理引擎一体化**的原型系统：

- 上层负责请求接入、请求生命周期管理、流式输出、服务控制面与运行态指标
- 下层继续复用当前 `mytrue_vllm` 的推理引擎核心能力
- 两层之间通过统一的请求对象、调度语义和执行结果回写机制打通

### 2.2 主要落地场景

该系统面向如下典型场景：

- 企业内部文本生成类应用接入
- 内部知识问答或工具型助手的统一推理后端
- 单卡受限显存环境下的低成本试点部署
- 研究团队在本地或实验室服务器上进行可复现推理服务验证

### 2.3 对外叙事主线

项目对外不再强调“我实现了若干算子和机制”，而是强调：

- 我实现了一个企业内部可接入的推理服务原型
- 该服务的核心引擎由我自研实现
- 我重点解决的是高并发请求场景下的延迟、吞吐、显存利用率和控制面开销

## 3. 设计目标

### 3.1 必须达成的目标

1. 提供可实际调用的文本推理服务入口，而不只是 `tokens-json` / `requests-json` 离线入口。
2. 支持服务态请求生命周期管理，包括 admission、排队、prefill、decode、完成、取消、超时、异常回收。
3. 复用当前 `LLMEngine -> Scheduler -> BatchMetadata -> GPUWorker -> ModelRunner` 主链，而不是另起一套与引擎脱节的服务壳。
4. 输出服务级指标与压测报告，使项目具备可观测、可评估、可回归的企业化特征。
5. 保持当前项目“单卡受限显存下高并发调度与显存管理”的核心亮点，不被上层工程细节稀释。

### 3.2 设计约束

1. 当前阶段继续以单卡 `RTX 3080 Ti + FP16 + Qwen2.5-1.5B-Instruct` 作为主验证环境。
2. `Qwen + Llama` 兼容在对外叙事上表述为统一 decoder-only runtime 设计与兼容能力，不要求在本阶段同时完成完整等口径性能报告。
3. 新增服务层必须尽量薄，避免把项目重心从引擎本身转移到通用 Web 平台开发。
4. 所有新增指标与报告必须尽可能复用当前已有 benchmark / validation / telemetry 产物，而不是重新发明一套完全割裂的统计体系。

## 4. 非目标

本阶段明确不做以下事项：

- 多租户账号体系
- 鉴权、RBAC、审计平台
- 多模型路由平台
- 分布式推理、多卡并行
- 量化、MoE 服务化、投机解码
- 前端可视化控制台
- 面向公网的生产级容灾与高可用设计

这样做的原因是：当前最有价值的主线是“高并发内部推理服务原型 + 自研推理引擎”，而不是通用 AI 平台。

## 5. 总体架构

## 5.1 架构分层

建议将系统拆成四层：

### A. 服务接入层

职责：

- 提供文本请求入口
- 解析参数
- 返回同步或流式输出
- 对外暴露最小服务接口

建议形式：

- 最小 REST API
- 流式返回使用 `SSE`

### B. 服务控制面

职责：

- 请求 admission
- 排队
- 超时
- 取消
- 生命周期状态管理
- 服务级指标汇总

这一层是企业化气质最强的部分，它决定项目是不是“服务”，而不是“只会跑推理”。

### C. 推理编排层

职责：

- 将服务请求映射为引擎请求
- 驱动 `Scheduler` 逐轮推进
- 将引擎输出转换成服务输出
- 管理流式 token 产生与结果回写

这一层是服务与引擎之间的桥梁。

### D. 推理引擎层

复用当前项目已有能力：

- `Request / RequestState`
- `Scheduler`
- `BatchMetadata`
- `PredictedDecodeBatchMetadata`
- `ExecutionMetadataArena`
- `GPUWorker`
- `ModelRunner`
- `PagedKVCache`
- `DecoderLayer` 与各类 CUDA kernel

## 5.2 推荐接口形态

本设计推荐采用“**内部简化接口优先，兼容层后置**”的思路。

首期主接口：

- `POST /generate`
- `GET /healthz`
- `GET /metrics`
- `POST /requests/{request_id}/cancel`

其中 `POST /generate` 支持：

- `prompt`
- `max_new_tokens`
- `temperature`
- `top_p`
- `stream`
- `request_id`（可选，未传时服务端生成）

这样既能体现服务化，也不会把大量精力耗在 OpenAI 完整协议兼容上。

## 6. 请求生命周期设计

建议把服务层请求状态明确定义为：

- `pending`
- `admitted`
- `queued`
- `prefill`
- `decode`
- `finished`
- `cancelled`
- `timeout`
- `failed`

状态语义如下：

### `pending`

请求已被服务接收，但还未通过 admission 检查。

### `admitted`

请求已经通过基础校验，可以进入服务内部队列。

### `queued`

请求已经进入等待区，但尚未参与本轮调度。

### `prefill`

请求处于 prompt 消费阶段，可能是完整 prefill，也可能是 chunked prefill。

### `decode`

请求已完成 prompt 消费，正在逐轮生成输出 token。

### `finished`

请求正常完成，达到 `eos`、`max_new_tokens` 或服务端完成条件。

### `cancelled`

请求被客户端或服务端主动取消。

### `timeout`

请求因排队或执行时间超过阈值被终止。

### `failed`

请求在运行过程中发生异常，如内部执行失败、资源回收失败、参数未通过运行态校验等。

## 7. 服务与引擎的衔接方式

关键原则是：**不复制引擎状态机，而是让服务层成为引擎状态机的外部编排器。**

建议衔接方式如下：

1. 服务层接收到文本请求后，将 `prompt` 通过 tokenizer 转换为 `token_ids`。
2. 服务层创建服务态 `ServiceRequestContext`，记录：
   - `request_id`
   - 原始文本
   - tokenized prompt
   - 生成参数
   - admission 时间
   - 当前服务态状态
   - metrics 统计字段
3. 服务层再把它映射成当前引擎使用的 `Request / RequestState`。
4. 调度循环继续由现有 `LLMEngine / Scheduler` 主链推进。
5. 每次 iteration 完成后：
   - 从引擎输出中获取新增 token
   - 更新服务态 metrics
   - 如果是流式请求，则立即推送增量结果
   - 如果请求结束，则写入最终 summary 并释放上下文

这个设计的好处是：

- 服务层足够薄
- 不破坏现有 runtime 结构
- 请求生命周期与执行生命周期天然对齐
- 后续调试时可以直接把服务层事件映射到引擎 trace

## 8. 服务控制面策略

## 8.1 Admission 控制

建议至少支持以下限制：

- 最大并发请求数
- 最大 batch token 数
- 最大 prompt token 数
- 最大生成 token 数
- 超长请求拒绝
- 单次请求参数合法性校验

Admission 的目标不是“拦得越多越好”，而是防止：

- 单个极长请求破坏整体服务延迟
- 多请求同时进入时把显存和批处理上限挤爆

## 8.2 排队策略

初期建议使用简单可解释的策略：

- FIFO 为主
- 配合 `arrival_iteration` 或到达时间排序
- 必要时给超长 prompt 设置软限制，避免挤占全部调度机会

原因是：

- 你当前项目的亮点是引擎与调度本身
- 不需要在这个阶段引入复杂的优先级系统，反而会增加说明成本

## 8.3 超时与取消

建议支持两类超时：

- admission / 排队超时
- 请求执行总时长超时

取消至少支持：

- 客户端显式取消
- 服务端因超时主动取消

取消后必须完成：

- 状态转移
- 结果标记
- 资源回收
- block 释放
- 指标统计更新

## 9. 流式输出设计

流式输出是该项目从“推理程序”转向“推理服务”的关键能力之一。

推荐方案：

- 使用 `SSE`
- 每当 decode iteration 产生新 token，就推送一条增量消息
- 最终输出一条结束消息，包含：
  - `request_id`
  - `finish_reason`
  - `generated_tokens`
  - `ttft_ms`
  - `tpot_ms`
  - `request_total_latency_ms`

这样设计的优势：

- 协议简单
- 便于本地调试
- 更容易让面试官感知“它真的能被上层业务接”

## 10. 指标与可观测性设计

这是整个企业接轨叙事能否成立的关键。

## 10.1 请求级指标

每个请求至少记录：

- `queue_wait_ms`
- `ttft_ms`
- `tpot_ms`
- `request_total_latency_ms`
- `generated_tokens`
- `finish_reason`
- `cancelled`
- `timeout`

## 10.2 迭代级指标

每轮 iteration 至少记录：

- `batch_kind`
- `decode_request_count`
- `prefill_chunk_count`
- `metadata_bytes`
- `metadata_copy_count`
- `device_bytes_h2d`
- `device_bytes_d2h`
- `decode_cuda_graph_used`
- `prefill_cuda_graph_used`
- `packed_prefill_cuda_graph_used`

## 10.3 资源级指标

至少记录：

- `peak_memory_mb`
- `runtime_block_allocation_count`
- `peak_active_physical_block_count`
- `peak_live_token_count`
- `peak_slack_token_count`
- `slack_ratio`

## 10.4 服务级指标

至少记录：

- `requests_total`
- `requests_inflight`
- `requests_completed`
- `requests_cancelled`
- `requests_timeout`
- `requests_failed`
- `requests_rejected`

## 11. 压测与报告设计

服务化以后，压测不能再只是“脚本跑一组数据”，而要成为一个标准证据入口。

建议保留并扩展当前已有：

- `resume_metrics`
- `local_validation`
- `nsys_hotspot`

新增服务侧视角的报告层：

- 服务压测 workload 描述
- 并发数 sweep
- 混合长短文本测试
- 流式与非流式输出对比
- 请求级汇总指标

最终输出：

- `summary.json`
- `summary.md`
- 原始 steps / trace

这样一来，你可以在面试中明确说：

“这不是一次性 benchmark，我有一套面向服务原型的可复现压测和报告机制。”

## 12. 交付物设计

最终应该形成的可展示交付物包括：

1. 可启动服务程序
2. 请求示例
3. 压测脚本
4. 报告生成脚本
5. 服务启动说明
6. 限制说明
7. 项目包装与面试证据文档

交付物不要求像工业生产系统那样完备，但必须做到：

- 不是只有作者自己知道怎么跑
- 别人能按照文档启动
- 别人能得到一份结构化结果

## 13. 分阶段落地路线

这个设计不建议一次性全部实现，而应拆成四个子阶段。

### 阶段 A：服务壳

目标：

- 文本请求入口
- 非流式返回
- 基础流式返回

完成后效果：

- 项目从“程序”变成“服务”

### 阶段 B：请求控制面

目标：

- admission
- queue
- timeout
- cancel
- 服务态状态机

完成后效果：

- 项目从“服务 demo”变成“内部服务原型”

### 阶段 C：服务级指标与压测

目标：

- 请求级指标
- 服务级指标
- 统一压测出口
- 统一服务报告

完成后效果：

- 项目从“能跑”变成“能证明”

### 阶段 D：部署与材料闭环

目标：

- 配置文件
- 启动脚本
- 部署说明
- 故障说明

完成后效果：

- 项目从“作者会用”变成“团队可接”

## 14. 风险与规避

### 风险 1：服务层过厚，掩盖引擎亮点

规避：

- 服务层只做最小闭环
- 不在本阶段引入多模型路由、鉴权、前端 UI 等平台化功能

### 风险 2：接口做出来了，但没有真实指标

规避：

- 所有服务输出必须绑定已有 runtime telemetry
- 服务报告必须复用现有 benchmark / validation 框架

### 风险 3：把项目包装成生产平台，导致面试风险升高

规避：

- 明确定位为“企业内部推理服务原型”
- 强调可落地、可压测、可验证，而不是生产级 HA 平台

## 15. 设计结论

本设计的核心结论是：

`mytrue_vllm` 下一步最值得补的不是更多底层花哨机制，而是**最小但完整的服务化闭环**。  
只有当它具备：

- 请求入口
- 生命周期管理
- 流式输出
- 服务级指标
- 压测与报告

这五个能力后，它才会从“强技术 demo”真正升级成“企业内部高并发推理服务原型”。

同时，该设计仍然保留项目当前最强的亮点：

- 自研 C++/CUDA 引擎
- vLLM 核心机制复现与优化
- 单卡受限显存下的高并发调度与显存控制
- 可复现 benchmark 与 profiling 证据链

这也是后续简历、面试和工程实施应始终围绕的主线。
