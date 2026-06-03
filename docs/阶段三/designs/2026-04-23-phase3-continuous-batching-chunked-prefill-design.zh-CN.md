# Qwen2.5-0.5B 第三阶段设计：Continuous Batching、Chunked Prefill 与多请求调度

> 日期：2026-04-23
> 当前状态：第二阶段 `Paged KV-Cache + Decode Paged Attention` 已完成并通过全量验证
> 第三阶段范围：聚焦单机单 GPU 下的多请求调度语义，不提前混入 `Token Packing / BatchMetadata async 下发 / GPUWorker`

## 1. 背景

第二阶段已经把最关键的内存与 decode 热路径底座搭好了：

- 默认后端已切到 `PagedKVCache`
- decode 已切到 `PagedAttention`
- `ContinuousKVCache` 仍保留为回归后端
- 当前系统可以稳定完成单请求 `prefill -> multi-step decode -> HF argmax 对齐`

但它仍然有三个明显限制：

1. `PagedKVCache` 仍然是“单请求 block table”语义，不能真正承载多请求并发
2. `LLMEngine` 仍然是“一次只服务一个请求”的同步生成循环，没有 scheduler
3. 长 prompt 一次性 prefill 会独占运行时，无法体现 `Continuous Batching` 的迭代级调度价值

所以第三阶段的核心任务，不再是“继续做单请求正确性”，而是把运行时从“单请求执行器”升级为“多请求调度器 + 共享分页显存池”。

## 2. 目标

第三阶段的目标是：

1. 把当前单请求 `PagedKVCache` 演进为“共享物理块池 + 每请求独立 block table”的多请求缓存结构
2. 引入 iteration-level scheduler，让请求可以在每一轮迭代动态加入、继续或完成
3. 实现 `Chunked Prefill`，避免长 prompt 一次性占满调度窗口
4. 在 correctness-first 前提下完成 `Continuous Batching` 的运行时语义闭环
5. 保持每个请求的生成结果与单独执行时一致，继续以 HuggingFace reference 作为对齐基准

## 3. 非目标

第三阶段明确不做：

- `Token Packing`
- `BatchMetadata` 异步批量下发
- `GPUWorker`
- fused multi-request CUDA kernel
- speculative decoding
- 量化
- 服务化部署

换句话说，这一阶段先解决“多请求如何共存、如何被调度、如何共享分页显存池”，而不追求最终的极限吞吐。

## 4. 方案比较

### 方案 A：直接把当前 `ModelRunner` 升级成真正 batched kernel 入口

优点：

- 架构上更接近最终高性能形态
- 后续可能更容易承接 token packing

缺点：

- 变量太多，涉及 `QwenModel / DecoderLayer / attention / cache / scheduler` 同时重构
- 一旦结果不对，很难区分是调度问题、cache 问题还是 batched 执行问题
- 对当前 correctness-first 基线风险过高

### 方案 B：先做 CPU 侧 scheduler 与共享 paged cache，再把批处理语义逐步压到 runtime

优点：

- 风险最低，最适合在当前代码状态下演进
- 可以先把“多请求调度语义”与“共享 block 生命周期”做正确
- 即使内部仍是 correctness-first 路径，也能先验证 `Continuous Batching + Chunked Prefill` 机制本身

缺点：

- 第三阶段的吞吐提升不会是最终形态
- 后续仍需要第四阶段继续把 batch metadata 与更高性能执行路径补上

### 方案 C：直接把 `Continuous Batching + Chunked Prefill + Token Packing` 一次性做完

优点：

- 功能形态最接近简历里的完整项目描述

缺点：

- 过于激进
- 难以定位错误
- 与当前项目“先打底、再叠功能”的演进路线不匹配

## 5. 选型结论

第三阶段采用 **方案 B**。

也就是：

- 先把 `PagedKVCache` 升级为共享物理块池
- 再引入 `RequestState + Scheduler + IterationPlan`
- 再接 `Continuous Batching + Chunked Prefill`
- 保持模型执行链路以 correctness-first 为主，不立即引入复杂 batch kernel

这是当前风险最低、验证闭环最清晰、也最符合你整个复现路线的方案。

## 6. 关键设计决策

### 6.1 `PagedKVCache` 从“单请求对象”升级为“共享显存池管理器”

第二阶段的 `PagedKVCache` 仍然内含：

- 单个 `seq_len`
- 单个 `logical_to_physical_block`

第三阶段要改成：

- 全局共享的 `physical block pool`
- 每个请求独立维护：
  - `seq_len`
  - `logical block table`
  - 当前写入位置

也就是说，`PagedKVCache` 不再等价于“一个请求的 KV 缓存”，而是等价于“整个运行时的分页显存池管理器”。

### 6.2 每个请求拥有独立的 `RequestState`

当前 `Request` 只够表达单请求生成循环。

第三阶段需要显式引入 `RequestState`，至少包含：

- `request_id`
- `prompt_token_ids`
- `generated_token_ids`
- `num_prompt_tokens`
- `num_prompt_tokens_consumed`
- `cur_seq_len`
- `max_new_tokens`
- `finished`
- `finish_reason`
- `scheduler_state`
- 与 paged cache 关联的 `sequence/block table handle`

这样 scheduler 才能真正区分：

- 等待进入 prefill 的请求
- 正在做 chunked prefill 的请求
- 已经 ready to decode 的请求
- 已完成、可释放 block 的请求

### 6.3 调度单位采用 iteration-level，而不是 static batch

第三阶段 scheduler 的最小语义是：

- 每一轮 iteration 都重新挑选“本轮要执行的请求集合”
- decode 请求按“每请求 1 token”参与调度
- prefill 请求按“chunk token 数”参与调度

这意味着：

- 新请求不需要等整批完成才能插入
- 已完成请求可以立即释放资源
- 长 prompt 不会因为一次性 prefill 阻塞后续 decode

### 6.4 `Chunked Prefill` 通过 token budget 控制，而不是通过复杂优先级系统

第三阶段不引入复杂优先级模型，先采用简单稳定的策略：

- 每轮 iteration 有固定 `max_batch_tokens`
- 所有 decode-ready 请求优先占用 1 token 配额
- 剩余 token 配额再分配给 waiting/running prefill 请求
- 单个 prefill 请求每轮最多消耗 `prefill_chunk_tokens`

这个策略的好处是：

- 足够简单
- 容易测试
- 能直接体现 chunked prefill 的核心价值

### 6.5 对外接口先走“离线多请求 JSON 驱动”

为了便于验证和测试，第三阶段建议先扩展 CLI：

- 保留现有单请求 `--tokens-json`
- 新增多请求 `--requests-json`

输入 JSON 中每个请求至少包含：

- `request_id`
- `tokens_json` 或直接 token ids
- `max_new_tokens`

输出 JSON 则按请求维度汇总：

- 每个请求的 generated tokens
- 每个请求的 steps
- scheduler iteration trace

这样多请求行为就能被 Python integration tests 直接驱动，而不需要先做在线服务层。

## 7. 建议的架构拆分

### 7.1 Memory 层

保留：

- `PagedKVCache`

但职责升级为：

- 共享物理块池
- 多请求 block 分配与释放
- 每请求 block table / seq_len 管理

### 7.2 Engine 层

新增：

- `RequestState`
- `SchedulerConfig`
- `Scheduler`
- `IterationPlan`

职责：

- 维护 waiting / running / finished 请求
- 生成每一轮 iteration 的执行计划
- 驱动 `Chunked Prefill + Decode`

### 7.3 Runtime / Model 层

修改：

- `ModelRunner`
- `QwenModel`
- `DecoderLayer`

职责：

- 支持“只 prefill 一个 prompt chunk”
- 支持“针对某个请求 sequence handle 做 decode step”
- 从“全局单请求 kv_cache”语义切到“共享 paged cache + per-request sequence handle”

## 8. 测试策略

第三阶段继续沿用“先校验正确性，再谈性能”的策略。

测试分四层：

### 8.1 Memory 单测

验证：

- 多请求 block 分配
- 请求完成后的 block 回收
- 新请求能复用释放后的 physical block

### 8.2 Scheduler 单测

验证：

- decode 请求优先于 prefill chunk
- 长 prompt 被切分成多个 chunk
- 新请求能在中途插入 iteration

### 8.3 Python 集成测试

验证：

- 多请求混合负载下结果仍正确
- 同一请求在 batched 调度下与单独执行结果一致
- block 释放与复用不破坏输出

### 8.4 CLI 级回归测试

验证：

- 单请求路径继续可用
- 多请求 `--requests-json` 路径可用
- scheduler trace 输出结构稳定

## 9. 阶段完成标准

第三阶段完成时，应满足：

1. `PagedKVCache` 支持多请求共享 block pool 与 per-request block table
2. `LLMEngine` 支持多请求 iteration-level 调度
3. `Chunked Prefill` 已接入调度循环
4. decode 请求可以在 prefill 尚未完全结束时继续推进
5. 多请求执行结果与单请求独立执行保持一致
6. 第一、二阶段已有测试继续通过
7. 新增 scheduler / shared cache / chunked prefill 测试通过

## 10. 与后续阶段的衔接

第三阶段完成后，第四阶段就有了真正可复用的三个底座：

- 共享分页显存池
- 迭代级调度器
- chunked prefill 运行时语义

这时再继续做：

- `Token Packing`
- `BatchMetadata` 异步批量下发
- `GPUWorker`
- 更高性能 batched kernel

会自然很多，也更符合你一开始设定的“从 naive 架构逐步演进到高性能分页架构”的路线。
