# Qwen2.5-0.5B 第三阶段实现计划：Continuous Batching、Chunked Prefill 与多请求调度

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在第二阶段 `Paged KV-Cache + Decode Paged Attention` 基线之上，完成单机单 GPU 的多请求调度、共享分页显存池、`Continuous Batching` 与 `Chunked Prefill`，并保持每个请求的生成结果与单独执行一致。

**Architecture:** 第三阶段不直接跳到最终高性能 batch kernel，而是先把运行时升级为“共享 paged cache + per-request block table + iteration-level scheduler”。运行时每轮 iteration 先调度 decode，再利用剩余 token budget 执行 prefill chunk；模型执行路径继续 correctness-first，但语义上已经具备 continuous batching 能力。

**Tech Stack:** C++17、CUDA C++、CMake、cuBLAS、Python 3.12（通过 `uv`）、PyTorch、Transformers、pytest、ctest

---

## 范围边界

本计划只覆盖：

- 共享 `PagedKVCache`
- `RequestState / Scheduler / IterationPlan`
- 多请求 `LLMEngine`
- `Continuous Batching`
- `Chunked Prefill`
- 多请求 CLI / integration tests

明确不包含：

- `Token Packing`
- `BatchMetadata` 异步批量下发
- `GPUWorker`
- fused multi-request CUDA kernel
- speculative decoding
- 量化
- 服务化

## 成功标准

第三阶段完成时，必须满足：

1. `PagedKVCache` 支持多请求共享 block pool 与 per-request block table
2. `LLMEngine` 支持多请求 iteration-level 调度
3. `Chunked Prefill` 已接入 scheduler
4. 单请求老路径继续可用
5. 多请求混合负载下，每个请求结果与单独执行保持一致
6. 新增 shared cache / scheduler / chunked prefill / multi-request integration 测试通过
7. 第一、二阶段全部测试继续通过

## 文件规划

### 新增文件

- `mytrue_vllm/include/engine/request_state.h`
- `mytrue_vllm/src/engine/request_state.cpp`
- `mytrue_vllm/include/engine/scheduler.h`
- `mytrue_vllm/src/engine/scheduler.cpp`
- `mytrue_vllm/tests/cpp/test_shared_paged_kv_cache.cpp`
- `mytrue_vllm/tests/cpp/test_scheduler.cpp`
- `mytrue_vllm/tests/python/test_chunked_prefill_integration.py`
- `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`
- `mytrue_vllm/tests/python/test_request_block_reuse_integration.py`
- `mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
- `mytrue_vllm/tests/fixtures/requests/interleaved_arrival.json`

### 修改文件

- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/include/memory/paged_kv_cache.h`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `mytrue_vllm/include/engine/request.h`
- `mytrue_vllm/src/engine/request.cpp`
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/src/main.cpp`
- `mytrue_vllm/README.md`

---

### Task 1：把 `PagedKVCache` 升级为共享 block pool 与 per-request sequence state

**Files:**
- Create: `mytrue_vllm/tests/cpp/test_shared_paged_kv_cache.cpp`
- Modify: `mytrue_vllm/include/memory/paged_kv_cache.h`
- Modify: `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 shared paged cache 的失败单测**
  - 覆盖以下行为：
    - 同一 cache 上创建两个 sequence
    - 两个 sequence 的 logical block table 彼此独立
    - 某个 sequence 结束后其 physical blocks 会回收到 freelist
    - 新 sequence 可以复用已释放的 physical block

- [ ] **Step 2: 运行单测，确认当前红灯正确**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_shared_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R shared_paged_kv_cache -V -C Release
```

预期：
- 编译失败或测试失败，原因是当前 `PagedKVCache` 仍然只有单请求 `seq_len + block_table`

- [ ] **Step 3: 重构 `PagedKVCache` 为共享物理块池**
  - 移除“cache 只服务一个请求”的默认假设
  - 新增 per-sequence 状态，至少包含：
    - `sequence_id`
    - `seq_len`
    - `logical_to_physical_block`
  - 新增 sequence 级接口，至少支持：
    - `CreateSequence(...)`
    - `AppendTokenSlot(sequence_id)`
    - `ReleaseSequence(sequence_id)`
    - `SequenceSeqLen(sequence_id)`
    - `LogicalBlockCount(sequence_id)`
  - 保留第二阶段已有单请求行为所需的最小兼容层，避免一下子把所有调用点打碎

- [ ] **Step 4: 重新构建并运行 shared cache 单测**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_shared_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R shared_paged_kv_cache -V -C Release
```

预期：
- `shared_paged_kv_cache` PASS

---

### Task 2：引入 `RequestState` 与 `Scheduler`

**Files:**
- Create: `mytrue_vllm/include/engine/request_state.h`
- Create: `mytrue_vllm/src/engine/request_state.cpp`
- Create: `mytrue_vllm/include/engine/scheduler.h`
- Create: `mytrue_vllm/src/engine/scheduler.cpp`
- Create: `mytrue_vllm/tests/cpp/test_scheduler.cpp`
- Modify: `mytrue_vllm/include/engine/request.h`
- Modify: `mytrue_vllm/src/engine/request.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 scheduler 的失败单测**
  - 覆盖以下行为：
    - decode-ready 请求优先于 prefill chunk
    - 长 prompt 会被切成多个 chunk
    - 新请求可以在已有请求 decode 过程中被纳入下一轮 iteration
    - iteration 的 token budget 不会超限

- [ ] **Step 2: 运行 scheduler 单测，确认红灯**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_scheduler
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R scheduler -V -C Release
```

预期：
- FAIL，因为当前没有 `RequestState / Scheduler / IterationPlan`

- [ ] **Step 3: 实现 `RequestState`**
  - 在 `Request` 的基础上补齐 scheduler 所需状态，至少包括：
    - `num_prompt_tokens_consumed`
    - `scheduler_state`
    - `arrival_order`
    - `sequence_id`
  - 明确状态迁移：
    - `waiting_prefill`
    - `running_prefill`
    - `ready_decode`
    - `finished`

- [ ] **Step 4: 实现 `Scheduler` 与 `IterationPlan`**
  - `SchedulerConfig` 至少包含：
    - `max_running_requests`
    - `max_batch_tokens`
    - `prefill_chunk_tokens`
  - 每一轮 iteration 产出：
    - decode request 列表
    - prefill chunk 列表
    - 本轮总 token 数

- [ ] **Step 5: 运行 scheduler 单测回归**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_scheduler
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R scheduler -V -C Release
```

预期：
- `scheduler` PASS

---

### Task 3：把 runtime 从“单请求 cache 语义”迁移到“共享 paged cache + per-request sequence”

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Create: `mytrue_vllm/tests/python/test_chunked_prefill_integration.py`

- [ ] **Step 1: 先写 chunked prefill 的失败集成测试**
  - 构造一个 prompt 足够长的请求
  - 验证：
    - prefill 可以分两轮以上完成
    - 每轮只推进 `prefill_chunk_tokens`
    - 最终结果与整段一次性 prefill 的参考结果一致

- [ ] **Step 2: 运行集成测试，确认红灯**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
```

预期：
- FAIL，因为当前 runtime 只支持一次性完整 prefill

- [ ] **Step 3: 为 `ModelRunner / QwenModel` 增加“prefill chunk”接口**
  - 新接口至少能表达：
    - 对某个 request 的 prompt 区间 `[start, end)` 做 prefill
    - 写入对应 sequence 的 paged KV
    - 在 chunk 完成后推进 request 的 `num_prompt_tokens_consumed`
  - 不要提前把接口做成复杂 batch kernel 形态，先服务 scheduler 语义

- [ ] **Step 4: 为 decode 保持 per-request sequence 语义**
  - `RunDecodeStep(...)` 不再依赖“全局唯一请求的 seq_len”
  - 改为显式接受某个 request/sequence 上下文
  - 每次 decode 后只推进该 request 的 sequence 状态

- [ ] **Step 5: 运行 chunked prefill 集成测试**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_chunked_prefill_integration.py -v -m integration
```

预期：
- `chunked_prefill_integration` PASS

---

### Task 4：实现多请求 `LLMEngine` 与 `Continuous Batching`

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Create: `mytrue_vllm/tests/fixtures/requests/mixed_short_long.json`
- Create: `mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py`

- [ ] **Step 1: 先写多请求 mixed workload 的失败集成测试**
  - 至少包含：
    - 一个短 prompt 请求
    - 一个长 prompt 请求
    - 两者 `max_new_tokens` 不同
  - 验证：
    - 两个请求都能完成
    - 每个请求的生成结果与单独执行一致
    - 长 prompt prefill 不会阻塞短请求 decode 全程停滞

- [ ] **Step 2: 运行 mixed workload 测试，确认红灯**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

预期：
- FAIL，因为当前 `LLMEngine` 仍然只有单请求 `Generate(...)`

- [ ] **Step 3: 扩展 `LLMEngine` 到多请求接口**
  - 新增多请求入口，例如：
    - `GenerateBatch(...)`
  - 引擎内部维护：
    - waiting queue
    - running set
    - finished results
  - 每一轮 iteration：
    - 从 scheduler 拿 `IterationPlan`
    - 对 decode request 执行 1 token
    - 对 prefill request 执行 1 个 chunk

- [ ] **Step 4: 保持单请求入口兼容**
  - 现有 `Generate(...)` 应该退化为“只传 1 个 request 给 batch engine”
  - 避免双套逻辑长期并存

- [ ] **Step 5: 运行 mixed workload 集成测试**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

预期：
- `continuous_batching_mixed_requests` PASS

---

### Task 5：增加 block 释放复用与请求中途插入验证

**Files:**
- Create: `mytrue_vllm/tests/fixtures/requests/interleaved_arrival.json`
- Create: `mytrue_vllm/tests/python/test_request_block_reuse_integration.py`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/engine/scheduler.cpp`
- Modify: `mytrue_vllm/src/memory/paged_kv_cache.cpp`

- [ ] **Step 1: 先写“请求完成后 block 释放、后续请求复用”的失败测试**
  - 构造三类请求：
    - 先到达并很快完成的短请求
    - 持续运行的长请求
    - 中途插入的新请求
  - 验证：
    - 已完成请求的 blocks 会被释放
    - 新请求可以复用释放后的 blocks
    - 复用不会污染其他仍在运行请求的输出

- [ ] **Step 2: 运行该测试，确认红灯**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

预期：
- FAIL，因为当前还没有完整的“完成即释放 + 中途插入 + 复用验证”链路

- [ ] **Step 3: 在 engine/scheduler 中补齐完成即释放语义**
  - 请求进入 `finished` 后立即调用 `ReleaseSequence(sequence_id)`
  - 下一轮 iteration 允许新请求进入 running set
  - 明确 request 生命周期收口，避免“结果已产出但 blocks 未释放”

- [ ] **Step 4: 运行 block 复用集成测试**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
```

预期：
- `request_block_reuse_integration` PASS

---

### Task 6：扩展 CLI、多请求 JSON 协议、README 与全量回归

**Files:**
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`

- [ ] **Step 1: 先写 CLI 级失败测试或最小回归脚本**
  - 目标：
    - 保留现有 `--tokens-json`
    - 新增 `--requests-json`
    - 输出按 request 聚合的结果与 steps

- [ ] **Step 2: 修改 CLI 协议**
  - 新增多请求输入路径
  - 输出至少包含：
    - `request_id`
    - `generated_token_ids`
    - `steps`
    - iteration trace（若已提供）

- [ ] **Step 3: 更新 README**
  - 新增说明：
    - 如何运行多请求 mixed workload
    - 如何配置 `max_batch_tokens`
    - 如何配置 `prefill_chunk_tokens`
    - 如何观察请求中途插入与 block 复用行为

- [ ] **Step 4: 运行阶段性全量验证**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --no-project pytest mytrue_vllm/tests/python -v
```

预期：
- 第一、二阶段老测试继续 PASS
- 第三阶段新增 scheduler / chunked prefill / mixed workload / block reuse 测试 PASS

---

## 自检

### 规格覆盖检查

- 共享 `PagedKVCache`：Task 1、Task 5
- `RequestState / Scheduler / IterationPlan`：Task 2
- `Chunked Prefill`：Task 3
- `Continuous Batching`：Task 4
- CLI / 文档 / 全量回归：Task 6

### 完整性检查

- 计划中没有引入 `Token Packing / BatchMetadata / GPUWorker`
- 没有把最终高性能 batch kernel 与第三阶段的调度语义混在一起
- 没有出现待定语句或未完成标记

### 执行顺序建议

建议严格按以下顺序推进：

1. 先把 shared paged cache 打稳
2. 再把 scheduler 语义打稳
3. 再接 chunked prefill
4. 再接 multi-request engine
5. 最后做 block 释放复用与 CLI 收口

只有这个顺序能把“多请求语义”“内存生命周期”“生成结果正确性”三个维度拆开验证。
