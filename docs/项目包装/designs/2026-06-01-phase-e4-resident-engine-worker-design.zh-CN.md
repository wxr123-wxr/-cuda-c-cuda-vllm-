# Phase E4 常驻 Engine Worker / Resident Model Process 设计

## 1. 背景

`mytrue_vllm` 当前已经具备一条可工作的服务化路径：

- `FastAPI /generate` 负责接收同步与流式生成请求
- `InferenceService` 负责请求注册、排队、批量窗口、取消与指标统计
- `BatchWindow` 负责把短时间内到达的请求聚合成 batch
- service 调度线程在取出一个 `ready_batch` 后，通过 `engine_bridge.run_batch_and_stream_events(...)`
  启动一次 `qwen_infer`
- `qwen_infer` 读取本批请求 JSON，执行推理，输出事件与最终结果，然后退出

这条路径已经能证明：

- 底层 C++/CUDA 引擎可以通过服务入口对外暴露
- Paged KV-Cache、Continuous Batching、Chunked Prefill、Packed Prefill、CUDA Graph 等能力能被服务层承接
- 项目已经不再只是离线推理 demo，而是具备了最小可用的在线服务原型

但当前 service 仍存在一个很明显的工程瓶颈：

- 每个 batch 都要重新启动一次 `qwen_infer`
- 每个 batch 都要重新加载模型
- 每个 batch 都要重新建立 CUDA 上下文与运行时状态
- 每个 batch 都要重复承担一段固定冷启动成本

这意味着当前服务更像：

`HTTP 外壳 + 批处理 CLI 回放器`

而不是：

`模型常驻、可持续接单的在线推理服务`

因此本阶段的目标，是把当前 service 从“每批拉起一次引擎进程”的模式，升级为“启动一次常驻 worker，后续重复复用”的模式。

## 2. 目标

本阶段要实现以下能力：

1. 服务启动时拉起一个常驻的 engine worker 子进程
2. worker 在启动阶段只执行一次模型加载与 CUDA 初始化
3. service 后续每次形成新 batch 时，不再重新 `Popen qwen_infer`
4. service 通过本地协议把 batch 提交给 resident worker
5. worker 持续回传 request 级事件与 batch 最终结果
6. service 保持现有同步/流式接口语义不变
7. worker 崩溃时，service 能识别异常、标记在途 batch 失败，并拉起新的 worker 恢复后续服务
8. 提供 resident 模式的测试、验证脚本和性能对比证据

完成后，项目对外的定位将从：

`带 HTTP 包装的本地批量推理程序`

升级为：

`具备常驻模型进程、批量提交协议与基本恢复能力的在线推理服务原型`

## 3. 非目标

为了控制本阶段复杂度，下列内容明确不纳入本次实现：

- 多 worker 并行负载均衡
- 多 GPU / 分布式推理
- 运行中请求抢占（running request preemption）
- 单 worker 内多 batch 并发执行
- 跨 batch 的请求级断点恢复与自动重放
- 请求级细粒度中断
- 多租户鉴权、配额、审计
- 完整的生产级 RPC 框架
- 以 resident worker 为基础直接改造成真正的 iteration 级 engine online loop

本阶段只聚焦一件事：

`去掉每批冷启动，让同一个模型进程连续处理多个 batch`

## 4. 方案选择

本阶段评估过三种方向：

### 4.1 方案 A：服务内嵌引擎线程

把推理引擎直接嵌入 Python service 进程中，由线程或绑定层直接调用引擎对象。

优点：

- 路径最短
- 避免子进程通信

缺点：

- Python 与 C++/CUDA 生命周期耦合更强
- 异常恢复困难
- 资源泄漏与崩溃隔离较差
- 改造跨度大，不利于复用当前 `qwen_infer` 边界

### 4.2 方案 B：独立常驻子进程 worker

服务启动时拉起一个长期存活的 `qwen_infer` resident 模式子进程，通过本地协议向它提交 batch。

优点：

- 与当前工程边界最兼容
- 复用现有 `qwen_infer`、`LLMEngine`、`GenerateBatch(...)` 主路径
- 崩溃隔离清晰
- 便于后续加入自动重启与健康检查

缺点：

- 需要设计本地通信协议
- 需要额外的进程管理逻辑

### 4.3 方案 C：socket/RPC 风格独立服务端

单独实现 C++ 常驻推理守护进程，再让 Python service 通过 socket/RPC 调用它。

优点：

- 中长期扩展性最好

缺点：

- 首阶段工程量过大
- 会引入与当前项目不匹配的额外基础设施复杂度

### 4.4 结论

本阶段采用：

`方案 B：独立常驻子进程 worker`

并且第一版通信协议选择：

`stdin/stdout JSONL`

原因：

- Windows 环境下最稳妥
- 不依赖额外 socket 框架
- 与当前 `--stream-events-jsonl -` 的输出风格天然一致
- 可以最小改动复用现有 `qwen_infer` 主程序

## 5. 总体架构

升级后的服务结构如下：

`HTTP API`
-> `InferenceService`
-> `BatchWindow`
-> `ResidentWorkerClient`
-> `Resident qwen_infer worker`
-> `LLMEngine`
-> `Scheduler / BatchMetadata / GPUWorker / ModelRunner / CUDA kernels`

职责划分如下：

### 5.1 InferenceService

继续负责控制面：

- 接收 HTTP 请求
- prompt tokenization
- 创建 `ServiceRequestContext`
- 请求注册与状态查询
- batch window 聚合
- queue timeout / reject / cancel
- SSE 流式输出
- 指标统计与汇总

不再直接负责：

- 为每个 batch 单独拉起 `qwen_infer`

### 5.2 ResidentWorkerClient

新增的 service 侧桥接层，负责：

- 启动 resident worker 子进程
- 等待 worker ready 握手
- 发送 batch 提交命令
- 异步读取 worker stdout 事件
- 将 request 级事件路由回 `ServiceRequestContext`
- 检测 worker 退出、断流、超时
- 标记在途 batch 失败
- 自动重启 worker

### 5.3 Resident Engine Worker

常驻执行面，负责：

- 启动一次模型加载
- 初始化 CUDA 上下文
- 构建 `LLMEngine`
- 持续接收多个 batch
- 调用现有 `GenerateBatch(...)`
- 输出 request 级事件与 batch 最终结果

### 5.4 LLMEngine 与现有核心执行链路

底层推理主路径尽量不改：

- `LLMEngine`
- `Scheduler`
- `BatchMetadata`
- `GPUWorker`
- `ModelRunner`
- 各 CUDA kernel

resident worker 方案的核心不是重写引擎，而是改变“引擎进程如何被 service 使用”。

## 6. 数据流设计

### 6.1 请求进入 service

单个请求继续沿用当前路径：

`/generate`
-> `InferenceService._submit_request()`
-> `tokenize_prompt(...)`
-> `ServiceRequestContext`
-> `ServiceRequestRegistry.register()`
-> `BatchWindow.submit()`

这一阶段内：

- `ServiceRequestContext` 仍然是 service 控制面的真相来源
- `request_id`、状态、事件队列、ttft/tpot/latency 都仍在 service 侧维护

### 6.2 调度线程形成 ready batch

`InferenceService._dispatch_loop()` 继续负责：

- 处理 queue timeout
- 从 `BatchWindow` 提取 `ready_batch`
- 过滤已终态请求
- 生成 `batch_id`

不同点在于：

旧路径：

- 写 `requests_json`
- `Popen(qwen_infer ...)`

新路径：

- 调用 `ResidentWorkerClient.submit_batch(...)`

### 6.3 service -> worker 提交协议

第一版采用 JSONL 协议，每行一条 JSON 消息。

service 提交 batch 时，消息结构示意如下：

```json
{
  "type": "submit_batch",
  "batch_id": "batch_001",
  "requests": [
    {
      "request_id": "req_a",
      "token_ids": [1, 2, 3],
      "max_new_tokens": 32
    }
  ],
  "engine_config": {
    "max_running_requests": 8,
    "max_batch_tokens": 256,
    "prefill_chunk_tokens": 128,
    "kv_cache_backend": "paged"
  }
}
```

这里传递的是“已 tokenized 的 prompt + batch 执行配置”，而不是 prompt 原文。

### 6.4 worker -> service 事件协议

第一版只定义最小闭环所需的消息类型：

- `worker_ready`
- `batch_started`
- `request_event`
- `batch_finished`
- `batch_failed`
- `worker_fatal`

其中 `request_event` 用于承载现有 request 级阶段事件：

- `admitted`
- `prefill`
- `decode`
- `finished`

这样 service 侧可以继续复用：

- `mark_admitted(...)`
- `mark_running_phase(...)`
- `append_event(...)`
- `mark_finished(...)`
- `mark_failed(...)`

### 6.5 结果回填与接口保持不变

当 worker 完成 batch 后：

- `ResidentWorkerClient` 收到 batch 最终结果
- 把 `generated_token_ids`、validation、finish reason 合并进对应的 `ServiceRequestContext`
- `InferenceService._finalize_metrics(...)` 记录指标

对外接口保持不变：

- `generate_sync()` 仍等待 `ctx.completion_event`
- `generate_stream()` 仍从 `ctx.events` 推送 SSE
- `/metrics` 仍从当前 registry 聚合

## 7. resident worker 生命周期

### 7.1 启动

服务启动时：

1. `InferenceService` 创建 `ResidentWorkerClient`
2. `ResidentWorkerClient` 启动 resident `qwen_infer`
3. worker 进入 resident 模式并执行：
   - 构建 `LLMEngine`
   - `LoadModel(model_dir)`
   - CUDA 上下文初始化
4. worker 向 stdout 发出 `worker_ready`
5. client 收到 `worker_ready` 后，将 worker 标记为可用

### 7.2 运行

worker 在单进程内持续循环：

- 读取一条 `submit_batch`
- 转换为 `BatchRequestInput`
- 调用现有 `GenerateBatch(...)`
- 在执行过程中持续输出 request 事件
- 输出 batch 最终结果
- 等待下一条 `submit_batch`

### 7.3 关闭

服务关闭时：

- `InferenceService.close()` 通知 `ResidentWorkerClient.close()`
- client 发送关闭命令或直接终止子进程
- worker 清理并退出

第一版允许关闭路径偏保守：

- 优先尝试优雅关闭
- 超时后强制 kill

## 8. 异常处理与恢复策略

### 8.1 worker 启动失败

如果 worker 在启动阶段出现：

- 模型路径错误
- 可执行文件缺失
- 权重加载失败
- CUDA 初始化失败

则 service 直接启动失败。

第一版不做降级运行，因为执行面不可用意味着服务本身不可用。

### 8.2 worker 运行中崩溃

如果 worker 在某个 batch 执行过程中异常退出：

1. `ResidentWorkerClient` 检测到子进程退出或 stdout 断流
2. 将“已提交但未完成”的 batch 标记为失败
3. 对 batch 中每个未终态 `ServiceRequestContext`：
   - `mark_failed(...)`
   - 追加 `failed` 事件
4. 记录 crash 指标
5. 自动重新拉起 worker

第一版明确不对已执行中的 batch 做透明重试，避免重复生成与状态不一致。

### 8.3 队列超时

请求仍可在提交给 worker 之前因为排队过久而被标记为：

- `timeout`

该逻辑继续沿用当前 `BatchWindow` + queue timeout 机制。

### 8.4 执行超时

新增 batch 级执行超时语义：

- 如果一个 batch 提交后长时间没有完成
- client 认为 worker 可能卡死
- 终止该 worker
- 将该 batch 内请求标记为失败或超时
- 拉起新 worker 恢复服务

第一版以 worker 为恢复单位，不做请求级单独中断。

### 8.5 取消语义

沿用并明确当前语义：

- `queued` 请求可取消
- `已提交给 worker 且正在执行` 的请求不支持中途抢占
- 已终态请求不可取消

对外需要保持明确返回：

- `queued request cancelled`
- `running request preemption is not supported in resident-worker phase`

## 9. 文件与模块落点

### 9.1 修改 `src/main.cpp`

为 `qwen_infer` 增加 resident 模式 CLI，例如：

- `--resident-worker-stdio`

其 resident 模式职责：

- 启动时一次性 `LoadModel(...)`
- stdout 输出 `worker_ready`
- 循环读取 stdin JSONL 命令
- 收到 `submit_batch` 后执行 `GenerateBatch(...)`
- 持续输出 `request_event`
- 输出 batch 最终结果

### 9.2 新增 `service/engine_protocol.py`

负责定义与封装协议：

- service -> worker 命令结构
- worker -> service 事件结构
- JSON 编解码辅助
- 协议字段校验

### 9.3 新增 `service/resident_worker_client.py`

负责：

- 拉起 resident worker
- 等待 ready
- 提交 batch
- reader thread 读取 stdout
- 将事件路由回 request context
- 维护 in-flight batch
- crash/timeout/restart 处理

### 9.4 修改 `service/api.py`

主要改动：

- `InferenceService.__init__()` 中初始化 resident worker client
- `_dispatch_loop()` 中不再直接调用一次性 `run_batch_and_stream_events(...)`
- 改为将 batch 提交给 resident worker client

其余上层 API 行为尽量保持不变。

### 9.5 收缩 `service/engine_bridge.py`

保留通用逻辑，例如：

- 构造 batch request payload
- tokenized request 转换

移除或弱化“一次性启动子进程执行单 batch”的核心职责。

### 9.6 修改 `scripts/run_inference_service.py`

增加 service engine mode 相关参数，例如：

- `--service-engine-mode oneshot|resident`

推荐保留 `oneshot` 作为回归与对比基线，默认值可以切换到 `resident`。

### 9.7 测试与脚本

新增或修改：

- `tests/python/test_resident_worker_protocol.py`
- `tests/python/test_resident_worker_client.py`
- `tests/python/test_service_validation_runner.py`
- `tests/python/test_service_benchmark.py`
- `scripts/run_service_validation.ps1`
- `scripts/benchmark_inference_service.py`
- `scripts/run_interview_evidence_bundle.ps1`

## 10. 验证策略

### 10.1 单元测试

需要覆盖：

- protocol 编解码
- worker ready 握手
- 提交 batch 后事件正确回填到 `ServiceRequestContext`
- worker crash 时 in-flight batch 被标记失败
- queued cancel 语义不回退

### 10.2 集成测试

需要继续验证：

- service 正常启动
- `/healthz` 正常
- `/generate` 同步请求正常
- `/generate` SSE 流式请求正常
- `/metrics` 汇总正常
- 混合同步/流式 workload 可完整跑通

### 10.3 端到端验证

通过 `run_service_validation.ps1` 跑完整验证链路，并对比：

- `oneshot` 模式
- `resident` 模式

重点对比指标：

- `total_wall_time_ms`
- `request_throughput_rps`
- `output_tokens_per_s`
- `latency_ms_p50 / p95`
- `stream_ttft_ms_p50 / p95`

本阶段的主要预期是：

- TTFT 下降
- 总 wall time 下降
- 请求吞吐上升
- 服务尾延迟更稳定

如果 TPOT 变化不明显，也属于合理结果，因为 resident worker 主要消除的是“批次固定启动成本”，不是每 token 的解码算子耗时。

## 11. 风险与边界

### 11.1 协议风险

如果 JSONL 字段定义松散，容易出现 service/worker 两端解释不一致。

缓解方式：

- 由 `engine_protocol.py` 统一协议字段
- 单测覆盖协议编解码

### 11.2 worker 卡死风险

resident 模式相比 oneshot 模式更容易遇到“进程还活着但不再前进”的情况。

缓解方式：

- 增加 batch execution timeout
- 超时后直接 kill worker 并恢复

### 11.3 资源泄漏风险

长时间常驻后，若 CUDA/host 资源释放不完整，可能导致 resident 模式越跑越差。

缓解方式：

- 第一版先以“多 batch 连续运行 + 验证脚本”证明可用
- 后续再考虑 soak test 与更长时段稳定性验证

### 11.4 范围膨胀风险

resident worker 很容易被继续扩展成：

- 请求抢占
- 真正的持续 iteration online loop
- 多 worker 池

这些方向都合理，但不应混入本阶段。

## 12. 里程碑结果

如果本设计按预期落地，应得到如下结果：

1. service 层不再为每个 batch 冷启动 `qwen_infer`
2. 模型加载与 CUDA 初始化成本被摊销到服务启动阶段
3. resident worker 能持续处理多个 batch
4. 服务保留现有同步/流式语义
5. resident worker 崩溃后后续服务可恢复
6. benchmark 与 validation 报告中可量化地看到 resident 模式优于 oneshot 模式

## 13. 结论

`Phase E4` 的核心价值不是引入新的模型算法能力，而是把现有高性能 C++/CUDA 引擎包装成更像真实在线系统的服务形态。

这一步完成后，`mytrue_vllm` 的项目叙事会更完整：

- 底层有自研推理引擎、分页 KV-Cache、动态调度与 CUDA 优化
- 中层有请求控制面、服务化接入与批量执行路径
- 上层有常驻模型进程、验证脚本、benchmark 报告与工程化恢复机制

这会让项目更接近：

`实验室 / 研究所 / 企业内部高并发文本生成服务原型`

而不只是：

`单次离线回放的底层推理 demo`
