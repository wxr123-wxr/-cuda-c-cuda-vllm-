# Qwen2.5-0.5B 第三阶段成果记录

> 日期：2026-04-23
> 阶段名称：Continuous Batching、Chunked Prefill 与多请求调度

## 1. 阶段目标

第三阶段聚焦把运行时从“单请求 paged decode 执行器”升级成“共享分页显存池 + iteration-level 调度器”。

本阶段目标：

- 共享 `PagedKVCache`
- `RequestState / Scheduler / IterationPlan`
- `Continuous Batching`
- `Chunked Prefill`
- 多请求 CLI 与集成回归

本阶段明确不包含：

- `Token Packing`
- `BatchMetadata` 异步批量下发
- `GPUWorker`
- fused multi-request CUDA kernel
- 量化与服务化

## 2. 已完成能力

- `PagedKVCache` 已支持多请求共享物理 block pool 与独立 sequence state。
- `LLMEngine` 已支持多请求 `GenerateBatch(...)`，并保留单请求 `Generate(...)`。
- `Scheduler` 已支持 decode 优先、chunked prefill、长短请求混合调度。
- CLI 已支持 `--requests-json`、`--max-running-requests`、`--max-batch-tokens`、`--prefill-chunk-tokens`。
- 批处理输出已包含 per-request 结果和 iteration trace。
- block 释放与复用已经可观测，并通过集成测试验证。
- `arrival_order` 与 `arrival_iteration` 已完成语义拆分，避免提交顺序和到达轮次混用。

## 3. 当前架构状态

当前运行时主路径已经是：

`CLI -> LLMEngine -> Scheduler -> ModelRunner -> QwenModel -> DecoderLayer -> CUDA kernels`

其中：

- cache 默认后端为 `paged`
- decode 路径默认使用 `PagedAttention`
- prefill 支持单请求与多请求调度下的 chunked 推进
- `ContinuousKVCache` 仍保留为回归后端

## 4. 关键验证结果

本阶段收口后重新跑过的验证如下：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --no-project pytest mytrue_vllm/tests/python -v
```

结果：

- C++ 测试：`11 / 11` 通过
- Python 测试：`14 / 14` 通过

## 5. 阶段产物

本阶段新增或强化的重点模块：

- `include/engine/request_state.h`
- `include/engine/scheduler.h`
- `include/memory/paged_kv_cache.h`
- `src/engine/llm_engine.cpp`
- `src/runtime/model_runner.cpp`
- `tests/cpp/test_shared_paged_kv_cache.cpp`
- `tests/cpp/test_scheduler.cpp`
- `tests/python/test_chunked_prefill_integration.py`
- `tests/python/test_continuous_batching_mixed_requests.py`
- `tests/python/test_request_block_reuse_integration.py`

## 6. 已知边界

第三阶段已经把“调度语义”和“共享分页显存池”做正确，但控制面到计算面的 metadata 链路还没有显式抽象出来。

当前缺口主要是：

- `SchedulerOutput -> BatchMetadata -> AttentionMetadata` 仍未成型
- decode 路径的 block table 仍在执行层按 request 即时拼装
- 还没有减少控制流碎片传输的统一 host/device metadata 层

## 7. 下一阶段建议

建议将后续工作收窄为 `Phase 4A`：

- 先实现 `BatchMetadata + AttentionMetadata`
- 先把控制面 metadata 从运行时内部状态中显式抽离出来
- 暂不引入 `GPUWorker`
- 暂不做真正异步 H2D 批量下发
- 暂不做 fused multi-request kernel

这样可以先把“控制面抽象”补齐，再继续推进更强的执行优化。
