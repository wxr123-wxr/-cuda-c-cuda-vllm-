# mytrue_vllm 项目包装与面试证据包

本文档的目标不是“把项目吹成生产平台”，而是把 `mytrue_vllm` 准确包装成一个更像实验室/研究型系统工程项目的推理基础设施原型。所有对外表述都尽量绑定仓库内已经落地的 benchmark、validation 和 Nsight 产物，避免在面试中被一句追问打穿。

## 服务壳 Phase E1 已落地

当前仓库已经不只是“离线引擎原型”，而是补齐了一层可以直接对接上层应用的最小服务壳：

- C++ 主执行链新增 `BatchRequestEvent / BatchGenerationObserver`，`qwen_infer` 支持 `--stream-events-jsonl` 增量事件输出
- Python 侧新增 `mytrue_vllm/service/`，包含请求上下文、短批窗口、引擎桥接、基础指标与 `FastAPI` API
- 服务入口脚本为 `mytrue_vllm/scripts/run_inference_service.py`，支持 `/generate`、`/healthz`、`/metrics` 与 SSE 流式输出
- Phase E2 进一步补齐了请求控制面，新增 `GET /requests/{request_id}` 与 `POST /requests/{request_id}/cancel`，并支持 queued cancel、queue timeout、admission rejection 与对应服务级计数
- Phase E3 又补齐了服务级证据闭环，新增 `mytrue_vllm/scripts/run_service_validation.ps1` 与 `benchmark_inference_service.py`，可以回放混合同步 / SSE 请求、统计客户端 TTFT / total latency，并与 `/metrics` 合并出服务级报告
- 当前服务热路径已经进一步改成“常驻 tokenizer encode/decode 复用”，避免每个请求都重新拉起独立 tokenize 子进程；在本地最新 service validation 中，请求墙钟总耗时从约 `41.80s` 下降到 `37.46s`，但主瓶颈仍然是每个 batch 冷启动 `qwen_infer` 并重新加载模型

这意味着项目现在可以更稳地包装成“企业内部高并发文本生成服务原型”或“服务 + 引擎一体化推理原型”，而不只是单一的 CUDA 推理 demo。

需要明确说明的边界是：

- 当前控制面可以管理“排队中的请求”
- 对已经进入 `prefill/decode` 的请求，当前阶段只提供状态可观测，不提供真正的运行中抢占
- 因此这一阶段适合表述为“具备基础控制面的内部服务原型”，而不是“完整在线调度平台”

## 1. 建议对外定位

最推荐的定位是：

- 面向单卡受限显存环境的高性能 LLM 推理系统原型
- 面向在线推理场景的研究型 C++/CUDA 推理引擎
- 复现并验证 vLLM 关键系统机制的实验室级推理基础设施项目

不建议直接定位成：

- 大规模生产推理平台
- 多租户企业级服务系统
- 已在多卡大模型线上环境验证的工业系统

原因很简单：当前仓库已经具备较完整的 runtime、benchmark、validation 与 Nsight 证据链，但还没有把服务治理、生产部署、故障恢复、多租户隔离、多卡扩展这些“平台级能力”做成主叙事。把项目说成“研究型系统工程项目”反而更稳，也更符合现在的证据边界。

## 2. 推荐简历表述

### 2.1 详细版

**基于 C++/CUDA 的高性能 LLM 推理系统原型（Qwen/Llama 兼容）** 2025.11 - 2026.04  
面向单卡受限显存下的在线推理场景，从零实现兼容 Qwen/Llama decoder-only 架构的轻量级 LLM 推理引擎，围绕 Paged KV-Cache、Continuous Batching、Chunked Prefill、Token Packing 与 CUDA Graph 构建统一 runtime，复现并验证 vLLM 的关键系统机制。

- 自主实现基于物理块的 `Paged KV-Cache` 与序列级 `block table`，支持运行期块分配、回收与复用；在 `RTX 3080 Ti 12GB / FP16 / Qwen2.5-1.5B-Instruct / 13` 并发混合负载下，Paged 主路径峰值显存稳定在 `7.26 GB`，块内 `slack ratio` 降至 `0.321`。
- 实现 `iteration-level continuous batching`、`chunked prefill` 与 `packed prefill` 路径，缓解静态批处理队头阻塞与 padding 算力浪费；本地 `13` 序列长短文本混合并发压测中，总吞吐达到 `18.73 tokens/s`，相较静态回放基线提升 `47.24%`，`TTFT` 为 `951.79 ms`，`TPOT` 为 `272.88 ms/token`。
- 构建 `BatchMetadata -> ExecutionMetadataArena -> GPUWorker -> ModelRunner` 的执行链路，并通过 Nsight Systems + runtime telemetry 观测控制面瓶颈；在 decode eager 单请求热点中，Host 侧 `cudaMemcpyAsync` API 时间占比为 `56.8%`，GPU memcpy 时间中 `H2D` 占比为 `99.1%`，据此补齐 metadata 批量下发与 graph telemetry 机制。
- 搭建本地可复现的结果验证体系，统一产出 `resume_metrics / local_validation / service_validation / nsys_hotspot` 报告，形成“模型-硬件-负载-指标-报告”闭环。

### 2.2 精简版

**基于 C++/CUDA 的高性能 LLM 推理系统原型** 2025.11 - 2026.04  
面向单卡受限显存的在线推理场景，从零实现兼容 Qwen/Llama 的 decoder-only 推理引擎，复现 vLLM 的 Paged KV-Cache、Continuous Batching、Chunked Prefill、Token Packing 与 CUDA Graph 等关键机制，并建立本地可复现 benchmark / Nsight 证据链。基于 `RTX 3080 Ti + FP16 + Qwen2.5-1.5B-Instruct` 的 `13` 并发混合负载测试中，总吞吐 `18.73 tokens/s`，相较静态回放基线提升 `47.24%`，峰值显存 `7.26 GB`。

## 3. 哪些可以直接写，哪些只能写成“能力/兼容”

### 3.1 已经完成本机验证，可以直接认领

- 硬件与环境：`RTX 3080 Ti 12GB + FP16 + Qwen2.5-1.5B-Instruct`
- 核心结果：`18.73 tokens/s`、`TTFT 951.79 ms`、`TPOT 272.88 ms/token`、`峰值显存 7263 MB`
- Paged 主路径运行期块利用指标：`slack ratio 0.321`
- Continuous vs static replay 相对收益：`47.24%`
- Nsight Systems 观察值：
  - `cudaMemcpyAsync` 在当前 decode eager 单请求热点的 Host CUDA API 时间中占比 `56.8%`
  - GPU memcpy 时间中 `Host-to-Device` 占比 `99.1%`

### 3.2 更适合写成“架构兼容/系统设计能力”

- `Qwen + Llama` 兼容
- 统一 decoder-only runtime 设计
- `Paged KV-Cache + Continuous Batching + Chunked Prefill + Packed Prefill + CUDA Graph` 的组合式系统实现
- `BatchMetadata / PredictedDecodeBatchMetadata / ExecutionMetadataArena` 这类控制面抽象设计

这一类表述强调“你做了兼容与统一设计”，而不是强行宣称“已经在同口径下把所有模型都完整测过一遍”。

### 3.3 当前不建议直接认领

- `A100 80G` 上的吞吐数字
- `Llama-2-7B` 在当前仓库里的同口径实测吞吐/显存数字
- 多卡并行、量化、生产级服务治理
- “企业级大规模线上部署”这种需要运维与服务证据支撑的说法

## 4. benchmark 口径与基线定义

这一节非常重要。它决定面试官追问“你的 47.24% 是怎么来的”时，你能不能答得稳。

### 4.1 环境口径

- GPU：`NVIDIA GeForce RTX 3080 Ti`
- 精度：`FP16`
- 模型：`Qwen2.5-1.5B-Instruct`
- 主二进制：`mytrue_vllm/build/Release/qwen_infer.exe`
- 报告入口脚本：
  - `mytrue_vllm/scripts/run_resume_metrics.ps1`
  - `mytrue_vllm/scripts/run_local_validation.ps1`

### 4.2 混合并发负载是怎么构造的

`mytrue_vllm/scripts/benchmark_resume_metrics.py` 中的 `build_sweep_payload(...)` 会按并发度构造一组混合请求：

- prompt 从以下三个文件轮换：
  - `mytrue_vllm/tests/fixtures/prompts/edge.txt`
  - `mytrue_vllm/tests/fixtures/prompts/block_boundary.txt`
  - `mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt`
- 偶数索引请求 `max_new_tokens = 2`
- 奇数索引请求 `max_new_tokens = 4`
- 前半请求 `arrival_iteration = 0`
- 后半请求 `arrival_iteration = 1`

这个设计不是“完美模拟线上流量”，但足以构造出：

- 长短 prompt 混合
- 输出长度混合
- 分批到达
- prefill / decode 并发交错

### 4.3 指标定义

- `tokens/s`：总生成 token 数除以本轮 batch 总耗时
- `TTFT`：请求从 admission 到 first token 的时间
- `TPOT`：first token 之后，单个输出 token 的平均时间
- `peak_memory_mb`：运行期间显存采样峰值
- `slack ratio`：Paged block 已分配容量中、峰值时刻块内空闲 token 容量的比例

### 4.4 “静态回放基线”具体是什么

当前 `continuous_vs_static` 对比不是拿另一个框架来比，而是在同一工程内部比较两种调度口径：

1. `continuous`
- 用 paged backend
- 整个请求集一次送入同一条批处理主路径
- 请求按 `arrival_iteration` 动态加入
- 调度器逐轮推进 prefill / decode

2. `static replay`
- 仍使用 paged backend
- 先按 `arrival_iteration` 把请求拆成多个 arrival group
- 每个 group 单独执行
- 后一组请求的 `TTFT` 会额外加上前面所有 group 的累计等待时间

代码上对应：

- `run_continuous_vs_static_benchmark(...)`
- `run_static_replay_groups(...)`
- `emulate_static_replay_summary(...)`

这意味着当前的“静态基线”更准确的名字应该是：

**“按到达轮次拆分后的静态回放基线”**

这样写比笼统写“传统 static batching”更严谨，也更能经得住追问。

### 4.5 “paged vs continuous” 目前的边界

`paged vs continuous` 这组对比当前不是完整的多请求批处理同口径 A/B。

原因是：

- `GenerateBatch` 当前要求 `paged` backend
- 因此 `continuous` backend 的批量多请求主路径没有完全对齐

所以脚本会在不能直接批量对比时，回退到：

- `paged` 批量主路径
- `continuous` 单请求 regression proxy

这也是为什么简历里更适合强调：

- paged 主路径的显存行为与并发扩展能力
- continuous scheduling 相对 static replay 的收益

而不要把 `paged vs continuous` 写成完全同口径的批量 A/B 结果。

## 5. 当前仓库里最重要的证据文件

### 5.1 简历指标主报告

- `mytrue_vllm/reports/resume_metrics/2026-05-09_15-48-59/summary.md`
- `mytrue_vllm/reports/resume_metrics/2026-05-09_15-48-59/summary.json`
- `mytrue_vllm/reports/resume_metrics/2026-05-09_15-48-59/continuous_vs_static.json`

### 5.2 本地运行时验证报告

- `mytrue_vllm/reports/local_validation/2026-05-14_20-55-35/summary.md`
- `mytrue_vllm/reports/local_validation/2026-05-14_20-55-35/summary.json`

### 5.3 Nsight Systems 热点报告

- `mytrue_vllm/reports/nsys_hotspot/2026-05-11_17-06-21/nsys_summary.json`
- `mytrue_vllm/reports/nsys_hotspot/2026-05-11_17-06-21/profiles/`

## 6. 一键生成新的面试证据包

新增脚本：

- `mytrue_vllm/scripts/run_interview_evidence_bundle.ps1`

推荐命令：

```powershell
mytrue_vllm/scripts/run_interview_evidence_bundle.ps1 `
  -ModelDir E:\VLLM_program\vllm\vllm-main\mytrue_vllm\models\Qwen2.5-1.5B-Instruct
```

脚本会统一生成：

- `resume_metrics`
- `local_validation`
- `service_validation`
- `bundle_summary.md`
- `bundle_index.json`

这样你以后无论是改简历、准备面试问答，还是给老师/面试官展示项目，都有统一出口。

## 7. 面试时的讲法建议

最稳的讲法是：

- 先把项目说成“面向单卡受限显存环境的研究型推理系统原型”
- 再强调“不是单纯调 kernel，而是做了调度、显存管理、metadata、执行链路和 profiling 闭环”
- 最后用本机实测数字收尾

不要一上来就说：

- “我做了一个企业级平台”
- “性能接近 vLLM”
- “这个数字说明我已经达到工业级”

前一种说法会让项目显得更真实，也更强。
