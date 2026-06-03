# Qwen2.5-0.5B 第二阶段实现计划：Paged KV-Cache 与 Decode Paged Attention

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在第一阶段 correctness-first 基线之上，完成 `Paged KV-Cache + decode-time Paged Attention`，让运行时从连续式缓存架构演进到可扩展的分页缓存架构，同时保持单请求逐步 `argmax next token` 与 HuggingFace reference 对齐。

**Architecture:** 第二阶段不引入 batching 和 scheduler，而是先把 KV cache 后端抽象出来，保留 `ContinuousKVCache` 作为对照基线，再新增 `PagedKVCache` 和 `PagedAttention`。prefill 继续使用当前已验证稳定的 dense causal attention，但 K/V 写入改为分页结构；decode 改为通过 block table 读取历史 K/V 并执行 paged attention。

**Tech Stack:** C++17、CUDA C++、CMake、cuBLAS、Python 3.12（通过 `uv`）、PyTorch、Transformers、pytest、ctest

---

## 范围边界

本计划只覆盖：

- `KV cache backend` 抽象
- `PagedKVCache`
- `decode-time Paged Attention`
- 单请求回归验证

明确不包含：

- `Continuous Batching`
- `Chunked Prefill`
- `Scheduler / BatchMetadata / GPUWorker`
- 多请求执行
- 量化
- 服务化

## 成功标准

第二阶段完成时，必须满足：

1. 新增 `PagedKVCache`，支持 block 分配、释放、reset、逻辑块表映射
2. `ModelRunner / QwenModel / DecoderLayer` 能切换到 paged cache 后端
3. decode 路径默认使用 `PagedAttention`
4. 第一阶段全部测试继续通过
5. 新增 paged cache / block boundary / paged attention 测试通过
6. 与 HuggingFace reference 的逐步 `argmax token` 对齐保持通过

## 文件规划

### 新增文件

- `mytrue_vllm/include/memory/kv_cache_backend.h`
- `mytrue_vllm/include/memory/paged_kv_cache.h`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- `mytrue_vllm/src/kernels/paged_attention.cu`
- `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`
- `mytrue_vllm/tests/cpp/test_block_table_boundary.cpp`
- `mytrue_vllm/tests/python/test_paged_decode_step.py`
- `mytrue_vllm/tests/python/test_paged_block_boundary_integration.py`
- `mytrue_vllm/tests/fixtures/prompts/block_boundary.txt`

### 修改文件

- `mytrue_vllm/CMakeLists.txt`
- `mytrue_vllm/include/memory/continuous_kv_cache.h`
- `mytrue_vllm/src/memory/continuous_kv_cache.cpp`
- `mytrue_vllm/include/kernels/launchers.h`
- `mytrue_vllm/include/model/decoder_layer.h`
- `mytrue_vllm/src/model/decoder_layer.cpp`
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
- `mytrue_vllm/src/main.cpp`
- `mytrue_vllm/README.md`

---

### Task 1：抽象 KV Cache Backend，并保留 Continuous 后端作为基线

**Files:**
- Create: `mytrue_vllm/include/memory/kv_cache_backend.h`
- Modify: `mytrue_vllm/include/memory/continuous_kv_cache.h`
- Modify: `mytrue_vllm/src/memory/continuous_kv_cache.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`

- [ ] **Step 1: 先写失败单测，约束统一 backend 的最小接口**
  - 新增一个 C++ 测试，验证 cache backend 至少具备：
    - `Allocate(...)`
    - `Reset()`
    - `seq_len()`
    - `max_seq_len()`
    - `num_layers()`
  - 失败点应明确落在接口尚不存在或类型不兼容

- [ ] **Step 2: 运行单测，确认当前红灯正确**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V -C Release
```

预期：

- 编译失败，原因是 backend 抽象接口尚不存在

- [ ] **Step 3: 定义统一 cache backend 接口，并让 `ContinuousKVCache` 实现它**
  - `KVCacheBackend` 只暴露第二阶段真正需要的最小能力
  - 不提前引入多请求引用计数、租约系统或调度元数据
  - `ModelRunner` 先具备“可选择 backend”的能力，但默认仍保持 continuous 以便回归

- [ ] **Step 4: 重新构建并运行测试**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V -C Release
```

预期：

- continuous cache 相关测试恢复为 PASS

---

### Task 2：实现 `PagedKVCache` 的物理块池、block table 与分配器

**Files:**
- Create: `mytrue_vllm/include/memory/paged_kv_cache.h`
- Create: `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- Create: `mytrue_vllm/tests/cpp/test_paged_kv_cache.cpp`
- Create: `mytrue_vllm/tests/cpp/test_block_table_boundary.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 `PagedKVCache` 的失败单测**
  - 覆盖以下行为：
    - `Allocate(cfg, max_seq_len, block_tokens)`
    - freelist 初始块数正确
    - 追加 token 到 block 边界时会申请新块
    - `Reset()` 会回收全部物理块
  - 单测要明确区分：
    - 逻辑块编号
    - 物理块编号
    - block 内 offset

- [ ] **Step 2: 运行测试，确认当前失败**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R paged_kv_cache -V -C Release
```

预期：

- 编译失败，因为 `PagedKVCache` 尚不存在

- [ ] **Step 3: 实现 `PagedKVCache`**
  - 初始版本建议固定：
    - `block_tokens = 16`
  - 提供：
    - 物理块池
    - freelist
    - block table
    - 当前序列长度
    - 追加 token 时的 block 申请逻辑
  - 这一版先只服务单请求，不要提前加多请求引用计数

- [ ] **Step 4: 运行单测，确认 block 管理语义正确**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_paged_kv_cache
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R paged_kv_cache -V -C Release
```

预期：

- `PagedKVCache` 的 allocator / reset / block-boundary 单测通过

---

### Task 3：把 prefill / decode 写入路径迁移到 paged cache

**Files:**
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Create: `mytrue_vllm/tests/python/test_paged_block_boundary_integration.py`
- Create: `mytrue_vllm/tests/fixtures/prompts/block_boundary.txt`

- [ ] **Step 1: 先写失败集成测试**
  - 构造一个跨越多个 block 的 prompt
  - 验证：
    - prefill 后 block table 长度符合预期
    - decode 继续追加时会进入新 block
    - 生成结果仍能输出完整 `steps`

- [ ] **Step 2: 运行集成测试，确认当前失败**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

预期：

- FAIL，因为当前还未将 cache 写入路径迁移到 paged 结构

- [ ] **Step 3: 修改 prefill 和 decode 的 K/V 写入路径**
  - prefill：
    - 保留现有 dense causal attention
    - 但 `k/v` 输出必须写入 `PagedKVCache`
  - decode：
    - 追加当前 token 的 `k/v`
    - block 满时自动申请新块
  - `ModelRunner` 增加 backend 选择与 paged prepare 流程

- [ ] **Step 4: 运行 block-boundary 集成测试**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
```

预期：

- 跨 block 边界的写入/追加语义验证通过

---

### Task 4：实现 decode-time `Paged Attention`

**Files:**
- Create: `mytrue_vllm/src/kernels/paged_attention.cu`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Create: `mytrue_vllm/tests/python/test_paged_decode_step.py`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 先写 decode paged attention 的失败测试**
  - Python 集成测试至少覆盖：
    - `max_new_tokens=2`
    - `max_new_tokens=4`
    - prompt 跨越 block 边界
  - 核心断言：
    - 与 HuggingFace reference 的逐步 `argmax_token_id` 对齐

- [ ] **Step 2: 运行测试，确认当前失败**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
```

预期：

- FAIL，因为 decode 仍然使用连续视角的 attention 读法

- [ ] **Step 3: 实现 `PagedAttention`**
  - 输入应至少包含：
    - 当前 query
    - block table
    - paged key/value pool
    - 当前有效序列长度
  - 初始实现要求：
    - correctness-first
    - 单请求
    - 单 query decode
  - 不提前做：
    - warp-level 特化
    - fused softmax
    - 多请求 batch kernel

- [ ] **Step 4: 切换 decode 路径到 `PagedAttention` 并回归**

```powershell
uv run --no-project pytest mytrue_vllm/tests/python/test_decode_step.py -v -m integration
uv run --no-project pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
```

预期：

- 第二个 token 对齐继续 PASS
- paged decode 的新增测试 PASS

---

### Task 5：切换默认 paged 后端，并保持第一阶段全量回归通过

**Files:**
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: 先写失败回归测试**
  - 目标：
    - 默认 backend 从 continuous 切到 paged 后
    - 第一阶段现有测试仍然全部通过
  - 失败标准：
    - 任一已有测试退化都算失败

- [ ] **Step 2: 切换默认后端**
  - `ModelRunner` 默认使用 `PagedKVCache`
  - 保留 `ContinuousKVCache` 作为回归后端，不立即删除
  - 如有必要，可通过内部开关保留 debug fallback

- [ ] **Step 3: 运行阶段性全量验证**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --no-project pytest mytrue_vllm/tests/python/test_reference_pipeline.py -v
uv run --no-project pytest mytrue_vllm/tests/python/test_prefill_first_token.py -v -m integration
uv run --no-project pytest mytrue_vllm/tests/python/test_decode_step.py -v -m integration
uv run --no-project pytest mytrue_vllm/tests/python/test_paged_decode_step.py -v -m integration
```

预期：

- 第一阶段老测试继续 PASS
- 第二阶段新增 paged 测试 PASS

---

### Task 6：补充 README、阶段结果记录与性能观察脚本

**Files:**
- Modify: `mytrue_vllm/README.md`
- Create: `mytrue_vllm/scripts/inspect_paged_kv_layout.py`
- Create: `../templates/2026-04-23-phase2-result-template.zh-CN.md`

- [ ] **Step 1: 更新 README**
  - 新增说明：
    - paged backend 的目标与范围
    - block size 设定
    - 如何运行 paged integration tests
    - 如何观察 block boundary 行为

- [ ] **Step 2: 补一个轻量观察脚本**
  - 输出：
    - 当前 prompt/token 长度
    - block table 长度
    - 每个逻辑块映射到的物理块编号
  - 作用：
    - 帮助后续调度阶段排查分页行为

- [ ] **Step 3: 运行最终验证命令**

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --no-project pytest mytrue_vllm/tests/python -v
```

预期：

- C++ 全量测试通过
- Python 全量测试通过
- README 中命令可与当前工程状态一致

---

## 自检

### 规格覆盖检查

- `Paged KV-Cache`：Task 2、Task 3
- `Decode Paged Attention`：Task 4
- 保留第一阶段 correctness 基线：Task 1、Task 5
- block-boundary 验证：Task 2、Task 3、Task 4
- 文档与后续衔接：Task 6

### 占位项检查

- 计划中没有把 `Continuous Batching / Scheduler` 混入第二阶段
- 没有把 prefill 直接升级成 paged attention，以避免范围失控
- 没有出现 `TODO / TBD / implement later`

### 执行顺序建议

建议严格按以下顺序推进：

1. 先做 backend 抽象，保住回归基线
2. 再做 `PagedKVCache`
3. 再迁移写入路径
4. 最后做 decode-time `PagedAttention`
5. 全量验证通过后，再进入第三阶段调度层设计
