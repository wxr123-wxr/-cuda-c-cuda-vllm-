# Phase 13 设计：Qwen2.5-1.5B 简历指标补齐与实验验证

阶段文档日期：2026-05-09

适用范围：`mytrue_vllm/`

## 1. 背景

截至当前阶段，`mytrue_vllm` 已经完成以下核心能力闭环：

- `Paged KV-Cache`
- `Continuous Batching`
- `Chunked Prefill`
- `Packed-Prefill`
- `decode / prefill / packed-prefill CUDA Graph`
- `Qwen` 真模型推理闭环
- `Llama` compatibility / correctness 主线
- 本地验证套件与报告输出链路

这些能力已经足以支撑“机制层”项目描述，但与最初那版偏结果导向的项目描述相比，仍然存在一个关键缺口：

**当前工程缺的不是功能名词，而是一套统一、可信、可重复执行的数字实验体系。**

此前的主要问题是：

1. 正式指标仍以 `Qwen2.5-0.5B-Instruct` 为主，离原始项目叙事中的“更强模型规模 + 更完整性能故事”还有距离。
2. `Llama` 当前更偏 compatibility / correctness 叙事，不适合作为第一版主性能指标载体。
3. 原始项目描述中的多个数字来自更大模型或不同显卡，不能直接照搬到 `RTX 3080 Ti`。
4. 现有 benchmark、validation、profile 能力分散在多个脚本中，尚未收敛为一套专门服务“简历数字补齐”的实验流程。

因此，Phase 13 的任务不是扩展新的推理功能，而是把当前工程已经具备的机制能力，重新组织为一套面向：

- `Qwen2.5-1.5B-Instruct`
- `RTX 3080 Ti 12GB`
- `FP16`

的正式数字实验与项目表述映射体系。

## 2. 目标

Phase 13 的目标是：

1. 把正式性能实验主模型统一切到 `Qwen2.5-1.5B-Instruct`。
2. 保留 `Qwen2.5-0.5B-Instruct` 作为快速回归基线，不再作为最终简历主指标来源。
3. 保留 `Llama` 作为架构兼容主线叙事，不强行让其承担第一版主性能数字。
4. 产出一组能够替代原项目描述中关键数字位置的本地可验证指标。
5. 最终生成一版新的“项目描述 + 数字指标 + 映射建议”，其所有数字均可在当前机器上追溯到具体实验产物。

## 3. 非目标

本阶段明确不追求以下内容：

- 在当前机器上复现 `A100 80G` 结果
- 在当前机器上强行复现 `Llama-2-7B` 生产级性能结果
- 引入 `quantization`
- 引入 `multi-GPU`
- 引入新的整层 fused execution
- 为了追数字而大幅改写已稳定的 runtime 主链

这意味着 Phase 13 的产物是一套：

- 基于当前工程真实能力
- 基于当前机器真实硬件边界
- 可直接服务简历改写

的实验与报告体系，而不是一次新的大规模内核研发阶段。

## 4. 方案对比

### 4.1 方案 A：继续使用 0.5B，直接改写简历

做法：

- 不新增实验
- 继续使用现有 `Qwen2.5-0.5B-Instruct + RTX 3080 Ti` 数字
- 只做表述替换

优点：

- 最快
- 几乎无额外工程成本

缺点：

- 数字说服力偏弱
- 和原始“高性能推理框架”的叙事距离较远
- 很难支撑更强的“高并发 / 动态调度 / 显存管理收益”表述

不推荐。

### 4.2 方案 B：统一到 1.5B，补齐简历数字实验

做法：

- 正式实验统一切到 `Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16`
- 复用当前 validation / benchmark / profiling 基础设施
- 新增专门面向简历结果的 benchmark harness 与报告产物

优点：

- 数字更接近原始项目叙事
- 工程投入适中
- 与当前已有实现和脚本体系最容易对齐

缺点：

- 需要额外补一轮稳定性检查、显存边界检查和 profiling

这是推荐方案。

### 4.3 方案 C：同时给 Qwen 和 Llama 都补第一版主性能数字

优点：

- “Llama + Qwen 双架构”叙事最完整

缺点：

- 周期更长
- 风险更高
- 会稀释当前最重要的 1.5B 指标补齐主线

当前不推荐。

## 5. 最终设计

本阶段采用 **方案 B：以 `Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16` 为正式实验主线，补齐简历数字实验与结果映射。**

### 5.1 结果口径

最终所有正式指标均遵循以下优先级：

1. `Qwen2.5-1.5B-Instruct + RTX 3080 Ti + FP16` 实测结果
2. 若某项结果在 1.5B 上无法稳定完成，则缩小 workload 强度或并发规模，并在最终文字中使用真实稳定配置
3. 不再引用旧硬件、旧模型或未复现的历史数字

### 5.2 Llama 口径

最终项目描述仍保留：

- “兼容 `Llama` 与 `Qwen` 架构”

但第一版主结果不再写成：

- “`Llama-2-7B` 在当前机器上实测得到 xxx”

而改写为：

- `Qwen2.5-1.5B-Instruct` 承担主性能数字
- `Llama` 承担统一 runtime、权重加载、兼容主线、正确性路径叙事

后续如果更大 `Llama` 模型在新机器或新阶段可稳定跑通，再单独升级项目描述。

## 6. 实验工作流设计

本阶段实验分成五组。

### 6.1 实验 A：1.5B 可运行性与显存边界预检查

目的：

- 确认 `Qwen2.5-1.5B-Instruct` 在 `RTX 3080 Ti 12GB` 上可稳定运行
- 评估单请求、mixed workload、packed-prefill、CUDA Graph 下的显存边界

输出：

- 单请求 decode smoke
- 单请求 prefill smoke
- mixed workload smoke
- 峰值显存
- 最大稳定 `max_running_requests`
- 最大稳定 `max_batch_tokens`

设计选择：

- 本阶段不预先把“13 序列并发”写死
- 先做稳定性 sweep，在候选集合 `{4, 8, 10, 13}` 中寻找最高稳定 mixed concurrency
- 最终简历表述使用该最高稳定值，不保留未经验证的 `13 序列`

这是一条显式规则，而不是运行时临时拍脑袋调整。

### 6.2 实验 B：Paged KV-Cache 数字实验

目的：

- 为“分页显存管理收益”补齐本机数字支撑

对比维度：

- `paged` vs `continuous`
- 单请求 decode-heavy
- mixed workload

输出指标：

- `tokens/s`
- `TTFT`
- `TPOT`
- iteration `p50 / p95` 执行时延
- `runtime_block_allocation_count`
- `peak_active_physical_block_count`
- `peak_live_token_count`
- `peak_slack_token_count`
- `slack_ratio = slack / active_capacity`

最终表述目标：

- 不再强行照搬“`47GB` 连续显存池”或“碎片率 `<1%`”
- 改为当前机器上可以自证的分页 block 利用、动态分配消除、decode 阶段稳定性收益

### 6.3 实验 C：Continuous Batching vs Static Baseline

目的：

- 为“解决 Static Batching 队头阻塞”补齐 A/B 指标

这里有三种可能实现方式：

1. 直接在 runtime 内新增 `static scheduling mode`
2. 在 benchmark harness 外部模拟 fixed-batch 回放
3. 只用 trace 做推导

本阶段采用 **方式 2：外部 benchmark harness 模拟 fixed-batch 回放**。

原因：

- 它能提供足够可信的对照数据
- 不会侵入当前稳定 runtime 主线
- 更适合服务简历结果实验，而不是扩散系统复杂度

static baseline 的定义固定为：

- 将 mixed workload 按 arrival group 切分
- 每个 group 单独执行
- 后续 group 必须等待前一 group 完全结束
- 汇总总耗时、请求等待时间与生成时延

continuous baseline 的定义固定为：

- 直接使用当前 runtime 的 iteration-level scheduler

输出指标：

- 总吞吐 `tokens/s`
- `TTFT`
- `TPOT`
- 相对 static baseline 的提升百分比
- mixed workload 下的请求完成顺序与排队行为摘要

### 6.4 实验 D：Packed-Prefill / Token Packing / Kernel 模式实验

目的：

- 为“Token Packing 消除 padding 浪费”“packed-prefill 路径提升效率”补齐量化结果

对比维度：

- `serial`
- `group`
- `cuda`
- `baseline`
- `auto`
- `specialized`

复用基础：

- `benchmark_packed_prefill.py`
- 现有 `packed_prefill_execution_backend`
- 现有 `packed_prefill_cuda_kernel_variant`
- 现有 `packed_prefill_cuda_kernel_fallback_reason`

输出指标：

- `serial -> group` 提升
- `serial -> cuda` 提升
- `baseline -> auto` 提升
- `baseline -> specialized` 提升
- `device_bytes_h2d / d2h`
- `packed_prefill_group_execution_count`

最终表述目标：

- 把“Token Packing 机制成立”升级成“Token Packing 机制成立且具备明确收益数字”

### 6.5 实验 E：Nsight Systems 剖析实验

目的：

- 为“系统级性能剖析与调优”补齐本机热路径证据

目标 workload：

- decode-heavy
- mixed batch
- packed-prefill cuda

输出指标：

- CPU runtime API 热点占比
- `cudaMemcpyAsync` 热点占比
- kernel top items
- graph replay 是否出现
- launch-bound / memcpy-bound / CPU wait 迹象

边界说明：

- 若当前机器 `nsys` 不可用，则 Phase 13 不能声称完成 profiling 数字补齐
- 这种情况下可先完成 benchmark 组结果，但最终项目描述中 profiling 数字部分必须降级表述

## 7. 指标定义

### 7.1 总吞吐 `tokens/s`

定义：

- `generated_token_count / total_elapsed_time`

分别保留：

- 端到端 wall-clock 版本
- runtime `batch_duration_us` 版本

最终简历主指标优先使用：

- runtime 版本

### 7.2 `TTFT`

定义：

- `first_token_time_us - admission_time_us`

### 7.3 `TPOT`

定义：

- `(finish_time_us - first_token_time_us) / max(generated_token_count - 1, 1)`

### 7.4 decode step latency

定义：

- 从 iteration trace 中提取 decode iteration 的 `iteration_execute_duration_us`

输出：

- `p50`
- `p95`
- `avg`

它将作为原项目“单算子执行时长”类数字的本机替代指标。

### 7.5 paged slack ratio

定义：

- `peak_slack_token_count / peak_active_block_capacity_tokens`

用途：

- 表达分页块利用率和内部空洞程度

### 7.6 峰值显存

定义：

- 来自 `nvidia-smi` 轮询采样的 `peak_memory_mb`

### 7.7 mixed concurrency

定义：

- 候选集合 `{4, 8, 10, 13}` 中在当前机器上最高稳定通过的 mixed workload 并发规模

这是本阶段用于替代“固定 13 序列”表述的正式口径。

## 8. 脚本与产物设计

本阶段不建议继续向 `verify_local_runtime.py` 塞入过多简历专用逻辑，而是新增一套更明确的结果实验 harness，并复用已有 helper。

建议新增：

- `mytrue_vllm/scripts/benchmark_resume_metrics.py`
- `mytrue_vllm/scripts/run_resume_metrics.ps1`
- `mytrue_vllm/scripts/render_resume_metrics_report.py`

建议复用：

- `runtime_validation_common.py`
- `sample_gpu_memory.py`
- `benchmark_packed_prefill.py`
- `verify_local_runtime.py` 中已有 workload/materialization 逻辑

建议输出目录：

- `mytrue_vllm/reports/resume_metrics/<timestamp>/`

建议核心产物：

- `summary.json`
- `summary.md`
- `paged_vs_continuous.json`
- `continuous_vs_static.json`
- `packed_prefill_modes.json`
- `memory_samples.json`
- `nsys_summary.json`
- `resume_mapping.json`

## 9. 完成标准

Phase 13 完成时，至少需要满足：

1. `Qwen2.5-1.5B-Instruct` 在 `RTX 3080 Ti + FP16` 上完成正式实验主线。
2. 得到一组新的可追溯数字，覆盖：
   - `tokens/s`
   - `TTFT`
   - `TPOT`
   - 峰值显存
   - `paged vs continuous` 对比
   - `continuous vs static` 对比
   - `serial/group/cuda` 对比
   - `baseline/auto/specialized` 对比
3. 若 `nsys` 可用，则补齐 profiling 数字；若不可用，则在结论中显式标明未完成项。
4. 生成一版新的项目描述，其所有数字均能对应到本地实验产物。
5. 输出一份“原始项目描述 -> 当前可认领表述”的映射建议。

## 10. 风险与应对

### 10.1 风险：1.5B 在高并发下显存不足

应对：

- 先做并发 sweep
- 最终使用最高稳定并发值
- 不把未通过的 `13` 硬写进简历

### 10.2 风险：static baseline 模拟不可信

应对：

- 明确定义 fixed-batch 回放规则
- 在报告中显式写明 static baseline 是“外部固定批回放基线”
- 避免把它包装成 runtime 原生 static mode

### 10.3 风险：`nsys` 不可用

应对：

- profiling 与 benchmark 解耦
- 先完成 benchmark 数字
- profiling 数字段落单独标记状态

### 10.4 风险：为了追数字破坏当前稳定主链

应对：

- 优先通过脚本与外部 benchmark harness 补实验
- 尽量避免侵入已有 runtime 主路径
- 如必须加开关，默认保持关闭并保证现有回归不退化

## 11. 推荐落地方向

推荐执行顺序如下：

1. 先下载并跑通 `Qwen2.5-1.5B-Instruct`
2. 先做 1.5B 显存与 workload 稳定性 sweep
3. 再补 `paged vs continuous`
4. 再补 `continuous vs static`
5. 再迁移 `packed-prefill` benchmark 到 1.5B
6. 最后做 `nsys` profiling 与最终简历映射

这个顺序的好处是：

- 先解决“1.5B 能不能稳定跑”的根问题
- 再逐层补数字
- 最后统一改写项目描述

这样产出的不是一版“看起来像原项目”的文字，而是一版：

- 由当前工程真实能力支撑
- 由当前硬件真实结果支撑
- 可在当前仓库中反复复现

的正式项目结果叙事。
