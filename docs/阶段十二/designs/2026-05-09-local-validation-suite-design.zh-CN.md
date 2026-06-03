# Phase 12 设计：本地结果验证套件（RTX 3080Ti / Qwen2.5-0.5B）

阶段文档命名日期：2026-05-09

适用范围：`mytrue_vllm/`

阶段主题：为当前 `mytrue_vllm` 工程补齐一套面向本地单卡环境的“结果验证层”，把已经完成的 `Paged KV-Cache`、`Continuous Batching`、`chunked prefill`、`packed-prefill`、`decode/prefill/packed-prefill CUDA graph` 等机制，沉淀为可重复执行、可自动出报告、可支撑项目表述的本地证据链。

当前默认验证环境：

- GPU：`RTX 3080Ti`
- 精度：`FP16`
- 主验证模型：`Qwen2.5-0.5B-Instruct`
- Llama 侧定位：仅保留 `toy_llama` 功能正确性验证，不进入主性能报告
- 默认运行强度：`medium`

本文档定义的是阶段设计，不是最终性能结论。阶段产物的目标是形成一套稳固的本地验证基础设施，而不是预先承诺某组尚未实测的数字。

## 1. 背景与问题定义

截至当前阶段，`mytrue_vllm` 已经具备以下核心能力：

- `paged` 作为默认 runtime backend
- `PagedKVCache` 及每请求序列状态管理
- `chunked prefill + decode-time paged attention`
- iteration-level 调度与 mixed short/long requests 执行路径
- `packed-prefill` 的 `serial / group / cuda` 执行模式
- `decode CUDA graph`
- `prefill CUDA graph`
- `packed-prefill CUDA graph`（当前仅限 `group_cuda_baseline` 的 graph-safe 路径）
- `Qwen + Llama` 兼容主线，其中 Llama 当前以 `toy_llama` correctness fixture 为主

这些能力已经可以证明“机制实现层面”取得了明显进展，但仍然缺少一层统一的结果验证体系。当前存在的主要缺口是：

1. benchmark、显存采样、Nsight Systems、batch trace 分散在不同脚本和临时产物中，没有统一入口。
2. 报告口径没有固化，容易把“已实现能力”“已本机验证能力”“仍需重测的原始数字”混在一起。
3. 现有 trace 虽然已经包含较多 execution telemetry，但还不能稳定产出 `TTFT`、`TPOT`、请求级首 token 延迟、运行期显存峰值等本地报告核心指标。
4. 现有 profiling 脚本主要聚焦于阶段性 packed-prefill 工作，尚未提升成一个“阶段收口可交付”的本地验证套件。

因此，Phase 12 的目标不是继续扩功能，而是把当前工程已经具备的能力转化为一套能反复运行、能自动出正式报告、能直接支撑项目总结与简历改写的“结果验证层”。

## 2. 验证目标与非目标

## 2.1 目标

Phase 12 需要回答以下四个问题：

1. 当前工程在 `RTX 3080Ti + FP16 + Qwen2.5-0.5B-Instruct` 环境下，是否已经具备项目描述中的关键机制能力。
2. 这些机制在本地是否能形成稳定、可重复执行的性能与运行时证据。
3. 哪些结果已经可以写成“本机实测版本”的项目表述。
4. 哪些原始项目描述仍然不能按原句认领，必须调整口径。

围绕这些问题，Phase 12 的结果验证层需要至少覆盖：

- `Paged KV-Cache` 的运行时行为、块级利用情况与动态申请行为
- `Continuous Batching` 在 mixed workload 下的吞吐与延迟表现
- `chunked prefill` 的执行路径与调度收益
- `packed-prefill` 的 `serial / group / cuda` 路径对比
- `decode / prefill / packed-prefill CUDA graph` 的 capture、cache-hit、fallback 行为
- `Qwen2.5-0.5B-Instruct` 在 `3080Ti` 上的 `tokens/s`、`TTFT`、`TPOT`、显存峰值
- Nsight Systems 维度的 API / kernel / launch / memcpy 热点观测

## 2.2 非目标

本阶段明确不追求以下方向：

- 复现 `A100 80G` 上的原始结果
- 直接验证 `Llama-2-7B` 的真实生产级吞吐与显存结论
- 直接认领 `47GB 连续显存池` 一类与当前硬件不匹配的表述
- 新增 `quantization`
- 新增 `multi-GPU`
- 新增整层 fused execution
- 把整个 benchmark / profiling 逻辑内嵌进 `qwen_infer` 主体并长期耦合

## 3. 方案对比与推荐

## 3.1 方案 A：Python 总控 + PowerShell 一键入口 + 少量运行时埋点

做法：

- 保留 `qwen_infer` 作为实际执行主体
- 新增 Python orchestrator 统一编排 benchmark、显存采样、Nsight profile 与报告生成
- 新增 PowerShell 一键入口用于本地 Windows 环境直接执行
- 仅为真正需要精确定义的指标补少量 runtime telemetry

优点：

- 最容易复用现有脚本与 `--dump-steps-json`
- 报告组织能力强，最适合输出 `JSON + Markdown`
- 侵入性低，不会把 `qwen_infer` 变成一个“带大量验证副作用的巨型工具”
- 便于后续持续重跑与阶段化扩展

缺点：

- 需要补一层验证专用 telemetry
- 需要把现有若干散装 benchmark/profile 脚本统一整理

这是推荐方案。

## 3.2 方案 B：纯脚本编排，不补运行时埋点

优点：

- 改动最小

缺点：

- `TTFT`、`TPOT`、请求级首 token 延迟只能粗算
- 很难保证本地报告结果足够稳
- 未来每次改 workload 都容易破坏统计口径

不推荐。

## 3.3 方案 C：把 benchmark / profile / report 深度内建进 C++ runtime

优点：

- 表面上入口最统一

缺点：

- 侵入性强
- 推理逻辑与验证逻辑耦合过深
- 不利于后续维护与阶段边界控制

不推荐。

## 4. 最终架构

推荐采用“PowerShell 一键入口 + Python 总控 + C++ 少量埋点 + 外部系统工具”的分层方案。

## 4.1 入口层

新增：

- `mytrue_vllm/scripts/run_local_validation.ps1`

职责：

- 检查输出目录
- 校验模型目录、可执行文件、`nvidia-smi`、可选的 `nsys`
- 组装默认运行参数
- 调用 Python orchestrator
- 输出最终报告目录与关键结果摘要

## 4.2 编排层

新增：

- `mytrue_vllm/scripts/verify_local_runtime.py`

职责：

- 统一组织所有 workload
- 管理原始步骤 JSON、显存采样、profile 产物目录
- 调度不同 benchmark 任务与对比实验
- 汇总结果并调用报告渲染器

该脚本是 Phase 12 的执行核心，但不负责自己做“高精度 runtime 计时”。所有真正与推理时序强相关的指标，都应尽量读取 `qwen_infer` 的 runtime telemetry，而不是依赖 Python 层粗粒度外部计时。

## 4.3 运行时层

在 `qwen_infer` / `LLMEngine` / `GPUWorker` 现有 trace 能力之上，补充一组最小且稳定的 validation telemetry。

职责：

- 输出 batch 级时间边界
- 输出 iteration 级耗时
- 输出 request 级 admission / first-token / finish 时间
- 输出更明确的 paged block 利用与动态显存申请行为统计

## 4.4 观测层

新增：

- `mytrue_vllm/scripts/sample_gpu_memory.py`
- `mytrue_vllm/scripts/render_validation_report.py`

并复用：

- `nvidia-smi`
- `nsys profile`
- `nsys stats`

## 4.5 产物层

每次执行统一输出到：

- `mytrue_vllm/reports/local_validation/<timestamp>/`

产物包括：

- `summary.json`
- `summary.md`
- `environment.json`
- `workloads.json`
- `benchmark_results.json`
- `memory_samples.json`
- `nsys_summary.json`
- `raw_steps/`
- `profiles/`

## 5. 工作负载设计

默认运行强度固定为 `medium`，目标是得到比 smoke 更像正式报告、但又不至于耗时过长的验证结果。

## 5.1 单请求 decode-heavy workload

目的：

- 测 `decode tokens/s`
- 测请求级 `TTFT / TPOT`
- 测 `decode CUDA graph` 是否命中与带来收益

特点：

- prompt 较短
- `max_new_tokens` 较长
- 重点看 decode 稳态吞吐

## 5.2 单请求 prefill-heavy workload

目的：

- 测 `full prefill` / `chunked prefill`
- 测 `prefill CUDA graph`
- 看长 prompt 场景下的首 token 延迟与 prefill 行为

特点：

- prompt 较长
- decode 长度适中
- 重点看 prefill 侧 graph 与 chunking 路径

## 5.3 Mixed short/long batch workload

目的：

- 测 iteration-level scheduling
- 测 `Continuous Batching`
- 看长短文本混合场景下的调度行为

特点：

- 同时包含短请求与长请求
- 包含 `arrival_iteration`
- 允许观察动态插入、剥离与不同 iteration 的请求组成

## 5.4 Packed-prefill ablation workload

目的：

- 在相同请求集上对比 `serial / group / cuda`
- 验证 token packing runtime integration 是否带来更好的执行路径

特点：

- workload 复用 mixed prompt 组
- 统一 `paged` backend
- 重点观察 `tokens/s`、device transfer telemetry、graph 命中情况

## 5.5 Paged vs Continuous regression workload

目的：

- 用于证明 `paged` 已经成为主路径，且在目标场景中具有更合理的运行时行为

注意：

- `continuous` 在当前工程中是 regression backend，不应被包装成长期主路径
- 该对比重点是“本地代理指标”与“运行期行为差异”，而不是虚构大模型绝对数值

## 5.6 Graph off vs auto 对比

目的：

- 验证 graph 并非只存在于 trace 字段中，而是能形成真实的 capture/cache-hit 行为差异

至少覆盖：

- `decode graph off vs auto`
- `prefill graph off vs auto`
- `packed-prefill graph off vs auto`（仅在当前 graphable 边界内）

## 6. 指标定义

报告中出现的关键指标必须有稳定、可解释的定义，不允许混用粗算和精算口径。

## 6.1 总吞吐 `tokens/s`

定义：

- `总生成 token 数 / batch 总耗时`

说明：

- 用于主报告中表达整体生成吞吐
- 可以按 workload 输出，也可以输出总览表

## 6.2 `TTFT`

定义：

- `request_first_token_ready_time - request_admission_time`

说明：

- admission 时间指请求真正进入运行时调度域的时间，而不是 Python 发起子进程的时间
- first token ready 时间指第一个生成 token 被 runtime 标记为完成的时间

## 6.3 `TPOT`

定义：

- 当请求至少生成 2 个 token 时，
  `request_finish_time - request_first_token_ready_time`
  除以
  `remaining_generated_token_count`

说明：

- `remaining_generated_token_count = max(generated_tokens - 1, 1)` 的变体需要在实现中统一
- 报告中应明确说明计算时是否将首 token 排除

## 6.4 iteration latency

定义：

- 单轮 iteration 的起止时间差

用途：

- 观察调度波动
- 对比 graph 命中与非命中的行为差异

## 6.5 显存峰值

定义：

- 验证运行期间由 `nvidia-smi` 轮询采样得到的最大显存占用

说明：

- 这是“进程外观测值”，适合作为报告展示指标
- 不能等同于 runtime 内部 allocator 的精确碎片分析

## 6.6 paged block slack ratio

定义：

- `活跃块总容量 - live token 数` 占 `活跃块总容量` 的比例

用途：

- 作为本地“分页内部空洞/利用率”代理指标
- 支撑“分页式 KV 管理改善内存利用与调度效率”的本地结论

说明：

- 该指标不能直接冒充“原项目中的显存碎片率 <1%”
- 但可以形成一条更诚实且更可验证的本地证据链

## 6.7 运行期动态显存申请次数

定义：

- 在 generation 主路径中发生的关键 device allocation 计数

用途：

- 支撑“生成期没有频繁动态显存申请”的机制结论

## 6.8 graph telemetry

继续复用并汇总当前工程已有字段：

- `decode_cuda_graph_used`
- `decode_cuda_graph_cache_hit`
- `decode_cuda_graph_captured`
- `decode_cuda_graph_fallback_reason`
- `prefill_cuda_graph_used`
- `prefill_cuda_graph_cache_hit`
- `prefill_cuda_graph_captured`
- `prefill_cuda_graph_fallback_reason`
- `packed_prefill_cuda_graph_used`
- `packed_prefill_cuda_graph_cache_hit`
- `packed_prefill_cuda_graph_captured`
- `packed_prefill_cuda_graph_fallback_reason`

## 7. 运行时埋点设计

## 7.1 需要新增的时间戳

建议新增：

- batch start timestamp
- batch finish timestamp
- iteration start timestamp
- iteration finish timestamp
- request admission timestamp
- request first token ready timestamp
- request finish timestamp

这些字段应使用统一的单调时钟来源，避免 wall clock 波动影响统计。

## 7.2 需要新增的 request 级统计

建议新增：

- `generated_token_count`
- `first_token_emitted`
- `request_completed`

并确保这些信息能稳定进入 batch 结果 JSON，而不是只留在内部临时对象里。

## 7.3 需要新增的 paged memory 统计

建议新增：

- active logical block count
- active physical block count
- active block capacity tokens
- live KV token count
- generation-time allocation count

目的不是做一套完整 allocator profiler，而是为本地报告提供最必要的块利用与动态申请证据。

## 7.4 为什么不在 Python 层粗测 `TTFT / TPOT`

原因：

- Python 层只能看到进程启动和进程退出，无法准确界定请求何时真正进入调度域
- iteration-level batching、graph hit、chunked prefill 都会让外部时间与内部事件错位
- 如果让报告同时混用“外部粗测”和“内部精测”，最终口径会变得不可维护

因此，`TTFT / TPOT / request first token timing` 应由 runtime 原生给出。

## 8. 显存采样设计

## 8.1 采样方式

通过 `nvidia-smi` 周期性轮询，记录：

- 时间戳
- GPU 名称
- 当前显存占用
- GPU 利用率
- 温度（可选）

## 8.2 输出形式

生成：

- `memory_samples.json`

并在 `summary.json` / `summary.md` 中汇总：

- baseline memory
- peak memory
- run-end memory

## 8.3 采样边界

显存采样应覆盖：

- benchmark 启动前短暂预热期
- benchmark 执行期
- benchmark 结束后的短暂回落期

这样可以避免只记录到一个瞬时峰值，而看不到运行前后变化。

## 9. Nsight Systems 集成设计

## 9.1 覆盖目标

Nsight Systems 侧至少覆盖两类 workload：

- decode-heavy workload
- prefill-heavy 或 packed-prefill workload

## 9.2 产物

每组 profile 至少保存：

- 原始 `.nsys-rep`
- 对应命令行
- `nsys stats` 文本摘要
- 提炼后的 JSON 摘要

## 9.3 报告中提取的关键点

主报告中重点抽取：

- CUDA API top items
- `cudaMemcpyAsync` 占比
- kernel top items
- graph replay 是否出现
- CPU 侧 wait / launch / runtime API 热点

## 9.4 结果口径

Nsight 报告必须坚持“本机实测优先”原则：

- 如果本机 profile 跑出的比例与原始项目描述不同，报告只写本机结果
- 不允许沿用旧的 `91.3%`、`84.7%` 等数字充当当前项目事实
- 若本机缺少 `nsys`，则报告明确标记为 `partial verification`，而不是静默跳过

## 10. 报告组织设计

## 10.1 输出目录

每次执行输出到：

- `mytrue_vllm/reports/local_validation/<timestamp>/`

目录内建议组织为：

- `summary.json`
- `summary.md`
- `environment.json`
- `workloads.json`
- `benchmark_results.json`
- `memory_samples.json`
- `nsys_summary.json`
- `raw_steps/`
- `profiles/`

## 10.2 `summary.json`

用于机器可读结果聚合，至少包含：

- 环境信息
- 各 workload 指标
- graph telemetry 汇总
- memory 统计
- Nsight 摘要
- 简历映射结论

## 10.3 `summary.md`

用于人类阅读的正式验证报告，固定包含以下六段：

1. 环境摘要
2. 核心结果
3. 机制验证结论
4. 对比实验
5. Nsight 摘要
6. 项目表述映射建议

## 11. 与项目描述的映射规则

报告必须显式区分三类结论：

## 11.1 已本地验证

可直接落在当前工程与当前机器上的结论，例如：

- `Qwen2.5-0.5B-Instruct` 在 `RTX 3080Ti` 上的显存占用
- 单请求 decode 速度
- mixed workload 下的 `TTFT / TPOT / tokens/s`
- `Paged KV-Cache`、`Continuous Batching`、`chunked prefill`、`packed-prefill`、`CUDA graph` 的本地执行证据

## 11.2 可替代表述验证

不直接照搬原句，但可由本地证据支撑的结论，例如：

- “分页式 KV 管理消除了生成期频繁动态显存申请，并改善块利用与调度效率”
- “在 mixed workload 下，iteration-level scheduling 和 chunked prefill 减轻了长短请求相互干扰”
- “通过 graph capture / replay 与 metadata batching 降低了部分 launch 和控制流开销”

## 11.3 当前仍不可按原句认领

例如：

- `A100 80G` 上的吞吐结果
- `Llama-2-7B` 的特定单算子时延与带宽数字
- `47GB 连续显存池`
- 未在本机重现的 Nsight 百分比

报告末尾必须输出一段“逐条映射建议”，明确哪些表述现在能写，哪些应改写，哪些仍不能写。

## 12. 风险与应对

## 12.1 风险：指标定义漂移

应对：

- 在设计文档中固化 `TTFT / TPOT / tokens/s` 定义
- 实现中避免混用 runtime 时间和 Python 外部时间

## 12.2 风险：验证脚本变成一次性临时工具

应对：

- 强制统一输出目录结构
- 让 orchestrator 成为唯一推荐入口
- 报告渲染逻辑独立成脚本

## 12.3 风险：本地环境缺少 `nsys`

应对：

- 工具检查前置
- 缺失时不阻断整套验证
- 明确报告为 `partial verification`

## 12.4 风险：本地数据被误写成原项目原句

应对：

- 报告必须分层表达结论
- 在映射部分明确禁止直接继承与本机无关的旧数字

## 13. 完成标准

Phase 12 完成时，至少应满足：

1. 一条命令可以执行完整本地验证套件。
2. 自动生成带时间戳的统一报告目录。
3. 报告中稳定包含：
   - `tokens/s`
   - `TTFT`
   - `TPOT`
   - 显存峰值
4. 报告中包含：
   - `serial / group / cuda` packed-prefill 对比
   - `graph off vs auto` 对比
   - `paged vs continuous` 或等价 regression 对比
5. 报告中包含 decode / prefill / packed-prefill graph 使用情况。
6. 报告中包含 Nsight 摘要或明确的缺失说明。
7. 报告结尾给出“与目标项目描述逐条对齐”的映射建议。

## 14. 推荐落地方向

基于当前工程边界，Phase 12 的推荐落地方向是：

- 以 `Qwen2.5-0.5B-Instruct` 为主做完整本地性能报告
- 以 `toy_llama` 保持功能正确性验证，不强行纳入主性能报告
- 先把“本地验证基础设施”做扎实，再决定如何把结果改写进项目总结和简历表述

这会形成一个比“直接套用旧数字”更稳、更可持续的工程叙事：

- 机制已经实现
- 本机已经验证
- 报告自动生成
- 与原始项目描述的差异是显式、可解释、可继续推进的

