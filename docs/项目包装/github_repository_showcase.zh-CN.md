# GitHub 仓库展示说明

## 这份文档是做什么的

这份文档说明当前 `mytrue_vllm` GitHub 仓库为什么采用“英文首页 + 中文深度材料”的结构，以及在对外展示、写简历、面试回答时，哪些内容可以直接引用，哪些内容必须保留验证边界。

它的目标不是解释运行时细节，而是帮助你把仓库展示成一个更像“企业 / 研究型高性能推理原型”的项目，而不是零散的阶段实验记录。

## 当前仓库的对外定位

建议将这个仓库定位为：

> 基于 `C++/CUDA` 从零构建的高性能大模型推理原型，复现并工程化落地 `vLLM` 风格的分页式 KV 缓存、连续批处理、Chunked / Packed Prefill、CUDA Graph 和常驻推理服务工作进程。

这个定位有几个关键点：

- 它是 `runtime / systems` 项目，而不是单纯模型调用脚本。
- 它强调的是“工程原型 + 可验证结果”，而不是“已经是完整生产平台”。
- 它适合讲“单机单卡原型如何逐步接近企业内部推理服务形态”。

## 为什么首页改成英文

根 `README.md` 是 GitHub 首屏，通常需要在几十秒内完成三件事：

1. 让第一次打开仓库的人知道项目是什么。
2. 让人快速看到实现能力和已验证结果。
3. 让人相信这个项目有清晰边界，不是随意堆术语。

因此首页更适合使用英文、短段落、能力模块化叙述。

而中文材料继续保留在 `docs/`，用于：

- 深入讲运行时链路
- 梳理阶段演进
- 准备面试与简历表达

## 现在首页重点强调什么

新的首页重点强调以下四件事：

### 1. 项目定位

这是一个：

- `C++ / CUDA`
- `decoder-only inference runtime`
- `paged memory + dynamic scheduling`
- `enterprise-internal inference prototype`

### 2. 核心能力

首页不再按阶段写，而是按能力写：

- `Paged KV-Cache`
- `Continuous Batching`
- `Chunked Prefill`
- `Token Packing`
- `CUDA Graph`
- `Resident inference worker`

### 3. 已验证结果

首页现在集中展示你当前最有说服力、也最安全的数字：

- `RTX 3080 Ti`
- `Qwen2.5-1.5B-Instruct`
- `FP16`
- `13` 并发混合请求
- `18.73 tokens/s`
- `TTFT 951.79 ms`
- `TPOT 272.88 ms/token`
- `peak paged memory 7263 MB`
- `slack ratio 0.321`
- resident worker 相对 oneshot 的服务吞吐 / 时延改善

### 4. 当前边界

首页会明确告诉读者：

- 这是单机单卡验证结果
- `Llama` 当前是共享 decoder-only runtime 兼容路径，不是完整大规模性能结论
- `A100 80G`、`Llama-2-7B`、`multi-GPU`、`quantization` 不能直接从当前仓库状态认领

## 哪些内容适合在简历 / 面试中直接引用

下面这些内容适合直接引用，前提是带上必要上下文：

- `RTX 3080 Ti + Qwen2.5-1.5B-Instruct + FP16` 这一组本地验证环境
- `13` 并发混合请求场景
- `18.73 tokens/s`
- `TTFT 951.79 ms`
- `TPOT 272.88 ms/token`
- `peak paged memory 7263 MB`
- `slack ratio 0.321`
- `+47.24% throughput vs static replay baseline`
- resident worker 相对 oneshot 的吞吐与延迟改善

推荐表达方式是：

> 在 `RTX 3080 Ti (FP16)` 上，基于 `Qwen2.5-1.5B-Instruct` 对 13 路长短文本混合并发进行本地压测，系统总吞吐达到 `18.73 tokens/s`，相对静态回放基线提升 `47.24%`，Paged 主路径峰值显存约 `7.26 GB`，运行期块内空闲比例约 `0.321`。

## 哪些内容必须带边界条件

这些内容不是不能讲，而是必须讲清楚边界：

### `Llama`

当前更安全的说法是：

- “实现了共享 decoder-only runtime 的 `Qwen + Llama` 兼容路径”
- “当前仓库中 `Llama` 侧主要通过 `toy_llama` fixture 做正确性与结构兼容验证”

不建议直接说成：

- “已经在本机完成 `Llama-2-7B` 高性能部署验证”

### `服务化`

当前更安全的说法是：

- “完成了企业内部文本生成服务原型”
- “具备 `FastAPI + resident inference worker` 的接入与验证闭环”

不建议直接说成：

- “已经是支持多租户、高可用、分布式扩容的生产服务平台”

### `Profiling / Nsight`

如果讲 `Nsight Systems` 的发现，建议说明：

- 这是本地小算子 / 小 batch 场景下的 profiling 结论
- 目标是解释 host 轮询和 API 下发开销，而不是泛化到所有部署环境

## 面试官看到这个仓库后，希望形成什么印象

理想情况下，新的仓库展示层应该让面试官快速得到下面几个判断：

- 这个人不是只会“调库跑模型”，而是真的在做推理运行时。
- 这个项目覆盖了“调度、显存、kernel、graph、服务化、验证”的完整链路。
- 项目叙事克制，知道哪些能 claim，哪些不能 claim，这反而更可信。

## 推荐阅读顺序

如果你要带着仓库去面试，推荐自己按这个顺序准备：

1. [项目首页 README](../../README.md)
2. [框架总览](../框架总览/llm_implementation_framework.md)
3. [详细框架说明](../框架总览/mytrue_vllm_framework_overview_detailed.zh-CN.md)
4. [项目包装与面试证据包](./mytrue_vllm_interview_package.zh-CN.md)
5. 各阶段设计 / 计划 / 总结文档

这样你在回答“这项目整体做了什么”和“某个能力是怎么一步步做出来的”时，会更自然。
