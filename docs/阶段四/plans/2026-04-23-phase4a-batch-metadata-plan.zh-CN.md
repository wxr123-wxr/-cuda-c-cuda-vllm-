# Qwen2.5-0.5B 第四阶段 A 子阶段实现计划：BatchMetadata 与 AttentionMetadata

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在第三阶段多请求调度已经稳定的基础上，补齐 `Scheduler/LLMEngine` 到模型执行层之间的控制面 metadata 抽象，为后续 metadata batching、token packing 和 `GPUWorker` 奠定接口基础。

**Architecture:** 本子阶段不追求最终吞吐优化，而是先显式引入 `BatchMetadata` 与 `AttentionMetadata`。当前版本优先覆盖 decode 可见的 block table / query position / kv seq len 信息；prefill 先记录 chunk 级元信息，不提前把 slot reservation、异步拷贝和 fused kernel 混在一起。

**Tech Stack:** C++17、CUDA C++、CMake、cuBLAS、Python 3.12（通过 `uv`）、pytest、ctest

---

## 范围边界

本计划只覆盖：

- `runtime/batch_metadata.h/.cpp`
- `runtime/attention_metadata.h`
- 批次类型 `prefill-only / decode-only / mixed`
- decode request 的 block table 扁平化
- prefill chunk 的 chunk 级 metadata 记录
- `LLMEngine` 侧 iteration trace 接入
- C++ 单元测试

明确不包含：

- `GPUWorker`
- 真正异步 `cudaMemcpyAsync` batching
- prefill slot reservation
- fused multi-request CUDA kernel
- token packing

## 成功标准

第四阶段 A 子阶段完成时，必须满足：

1. `BatchMetadata` 能从 iteration plan 中构造出稳定的 batch kind 与扁平 block table
2. `AttentionMetadata` 能从 `BatchMetadata` 中提取 decode attention 所需最小视图
3. `LLMEngine` iteration trace 能暴露本轮 batch kind
4. 新增 metadata C++ 单测通过
5. 第三阶段全部 C++ / Python 回归继续通过

## 文件规划

### 新增文件

- `mytrue_vllm/include/runtime/batch_metadata.h`
- `mytrue_vllm/include/runtime/attention_metadata.h`
- `mytrue_vllm/src/runtime/batch_metadata.cpp`
- `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`

### 修改文件

- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/main.cpp`
- `mytrue_vllm/README.md`

---

### Task 1：先把 metadata 抽象做成可测试的独立模块

**Files:**
- Create: `mytrue_vllm/include/runtime/batch_metadata.h`
- Create: `mytrue_vllm/include/runtime/attention_metadata.h`
- Create: `mytrue_vllm/src/runtime/batch_metadata.cpp`
- Create: `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [x] **Step 1: 先写 batch metadata 的失败单测**
- [x] **Step 2: 运行单测确认当前为红灯**
- [x] **Step 3: 实现 `BatchKind / BatchMetadata / DecodeAttentionMetadata`**
- [x] **Step 4: 跑 metadata 单测回归**

### Task 2：把 metadata 接到 iteration trace

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`

- [x] **Step 1: 在 batch iteration trace 中新增 `batch_kind`**
- [x] **Step 2: 每轮 iteration 构造一次 `BatchMetadata` 并写入 trace**
- [x] **Step 3: 更新 batch JSON 输出**
- [x] **Step 4: 运行 mixed-request 与 block-reuse 集成测试**

### Task 3：更新文档并做阶段性全量验证

**Files:**
- Modify: `mytrue_vllm/README.md`

- [x] **Step 1: 更新 README 中的 phase boundary 说明**
- [x] **Step 2: 跑全量构建与测试**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --no-project pytest mytrue_vllm/tests/python -v
```

- [x] **Step 3: 记录本子阶段结果**
