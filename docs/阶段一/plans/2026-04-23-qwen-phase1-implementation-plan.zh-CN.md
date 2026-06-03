# Qwen2.5-0.5B 第一阶段基线运行时实现计划（中文）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `mytrue_vllm/` 下完成一个以正确性为优先的 `Qwen2.5-0.5B` 单请求 FP16 推理基线，支持 `prefill + 多步 decode + 连续 KV Cache`，并与 HuggingFace reference 的 `argmax next token` 对齐。

**Architecture:** 第一阶段严格收窄范围：Python 负责模型下载、tokenize 和 HuggingFace reference 生成；C++/CUDA 运行时负责配置解析、safetensors 加载、模型执行、连续 KV Cache 和 greedy decode。主执行链固定为 `CLI -> LLMEngine -> ModelRunner -> QwenModel -> DecoderLayer -> CUDA kernels`，这一阶段唯一的 cache 后端是 `ContinuousKVCache`。

**Tech Stack:** C++17、CUDA C++、CMake、cuBLAS、nlohmann/json、Python 3.12（通过 `uv`）、PyTorch、Transformers、HuggingFace Hub、`pytest`、`ctest`

---

## 使用说明

这份文档是英文本计划 [2026-04-22-qwen-phase1-implementation-plan.md](./2026-04-22-qwen-phase1-implementation-plan.md) 的中文执行版。

为了避免两份计划里的大段代码长期漂移，这份中文文档重点保留：

- 全部任务拆分
- 精确文件路径
- 每一步应该做什么
- 测试命令
- 预期结果
- 关键接口和实现边界

如果你在某一步执行时需要对照完整代码骨架，直接看英文本同编号任务即可。

## 范围边界

这份计划**只覆盖第一阶段基线**，明确不包含：

- `Paged KV-Cache`
- `Paged Attention`
- `Continuous Batching`
- `Chunked Prefill`
- `Scheduler / BatchMetadata / GPUWorker`
- 多请求执行
- 量化
- 服务层

这些内容放到后续阶段单独做，不要混进第一阶段。

## 目录与职责

整个实现都放在 `mytrue_vllm/` 下：

- `mytrue_vllm/CMakeLists.txt`
  - 第一阶段独立构建入口
- `mytrue_vllm/README.md`
  - 本地下载模型、构建、运行、校验的说明
- `mytrue_vllm/scripts/download_qwen_snapshot.py`
  - 下载 HuggingFace 的 `Qwen2.5-0.5B`
- `mytrue_vllm/scripts/tokenize_qwen.py`
  - 文本转 token ids
- `mytrue_vllm/scripts/hf_reference_generate.py`
  - 生成 reference 的逐步 `argmax next token`
- `mytrue_vllm/scripts/compare_next_token.py`
  - 比较 C++/CUDA 引擎结果与 reference
- `mytrue_vllm/scripts/create_toy_qwen_fixture.py`
  - 生成单测用 toy safetensors 夹具
- `mytrue_vllm/include/common/*`
  - 通用枚举、CUDA 工具
- `mytrue_vllm/include/model/*`
  - `ModelConfig`、safetensors 读取器、Qwen 权重、`DecoderLayer`、`QwenModel`
- `mytrue_vllm/include/runtime/*`
  - `TensorView`、`DeviceBuffer`、`WorkspaceManager`、`GemmRunner`、`ModelRunner`
- `mytrue_vllm/include/memory/continuous_kv_cache.h`
  - 第一阶段单请求连续 KV Cache
- `mytrue_vllm/include/engine/*`
  - `Request` 和 `LLMEngine`
- `mytrue_vllm/src/kernels/*`
  - `embedding / RMSNorm / RoPE / sampler / dense_attention`
- `mytrue_vllm/tests/cpp/*`
  - C++ 单元测试
- `mytrue_vllm/tests/python/*`
  - Python 集成校验
- `mytrue_vllm/tests/fixtures/*`
  - prompt、toy config、toy model fixture

## 构建与测试约定

- Python 命令统一走 `uv run ...`
- CMake 配置命令：
  - `cmake -S mytrue_vllm -B mytrue_vllm/build`
- 构建命令：
  - `cmake --build mytrue_vllm/build --config Release`
- C++ 测试：
  - `ctest --test-dir mytrue_vllm/build -V`
- Python 测试：
  - `uv run pytest mytrue_vllm/tests/python -v`
- 真实模型的集成测试依赖：
  - `MYTRUE_VLLM_MODEL_DIR`
- 运行时二进制默认路径：
  - `mytrue_vllm/build/qwen_infer.exe`

---

### 任务 1：准备 Reference 数据与校验脚本

**Files:**
- Create: `mytrue_vllm/scripts/download_qwen_snapshot.py`
- Create: `mytrue_vllm/scripts/tokenize_qwen.py`
- Create: `mytrue_vllm/scripts/hf_reference_generate.py`
- Create: `mytrue_vllm/scripts/compare_next_token.py`
- Create: `mytrue_vllm/tests/python/test_reference_pipeline.py`
- Create: `mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt`
- Create: `mytrue_vllm/tests/fixtures/prompts/bilingual.txt`

- [ ] **Step 1: 先写失败测试，验证 compare 脚本能报出第一处 mismatch**
  - 测试文件：`mytrue_vllm/tests/python/test_reference_pipeline.py`
  - 核心断言：
    - 构造一个 `expected.json`
    - 构造一个第 2 步 token 不同的 `actual.json`
    - 调用 `compare_next_token.py`
    - 断言返回码为 `1`
    - 断言标准输出包含：`step=1 expected=202 actual=999`

- [ ] **Step 2: 运行测试，确认当前确实失败**

```powershell
uv run pytest mytrue_vllm/tests/python/test_reference_pipeline.py::test_compare_script_reports_first_mismatch -v
```

预期：FAIL，提示 `compare_next_token.py` 不存在或无法打开。

- [ ] **Step 3: 实现最小可用脚本与 prompt fixture**
  - `download_qwen_snapshot.py`
    - 下载 `Qwen/Qwen2.5-0.5B-Instruct`
    - 只保留 `json / model / tiktoken / safetensors`
  - `tokenize_qwen.py`
    - 用 HuggingFace tokenizer 把 prompt 转成 token ids
    - 输出 JSON：`prompt / token_ids / num_prompt_tokens`
  - `hf_reference_generate.py`
    - 固定 `do_sample=false`
    - 每一步取 logits 最后一位的 `argmax`
    - 输出 JSON：`prompt / input_token_ids / steps`
  - `compare_next_token.py`
    - 逐步比较 `argmax_token_id`
    - 第一处 mismatch 立即退出并打印
  - fixture：
    - `hello_cuda.txt`
    - `bilingual.txt`

- [ ] **Step 4: 重跑测试，确认 compare 脚本链路通过**

```powershell
uv run pytest mytrue_vllm/tests/python/test_reference_pipeline.py::test_compare_script_reports_first_mismatch -v
```

预期：PASS。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/scripts/download_qwen_snapshot.py mytrue_vllm/scripts/tokenize_qwen.py mytrue_vllm/scripts/hf_reference_generate.py mytrue_vllm/scripts/compare_next_token.py mytrue_vllm/tests/python/test_reference_pipeline.py mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt mytrue_vllm/tests/fixtures/prompts/bilingual.txt
git commit -m "feat: add qwen reference and verification scripts"
```

### 任务 2：搭独立构建系统和最小 C++ 测试骨架

**Files:**
- Create: `mytrue_vllm/CMakeLists.txt`
- Create: `mytrue_vllm/include/common/types.h`
- Create: `mytrue_vllm/include/common/cuda_utils.h`
- Create: `mytrue_vllm/src/main.cpp`
- Create: `mytrue_vllm/tests/cpp/test_smoke.cpp`

- [ ] **Step 1: 写一个最小失败测试**
  - `test_smoke.cpp`
  - 验证：
    - `DType::kFloat16 == 0`
    - `DeviceType::kCUDA == 1`

- [ ] **Step 2: 运行构建和测试，确认当前骨架缺失**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_smoke
ctest --test-dir mytrue_vllm/build -R smoke -V
```

预期：配置或编译失败，因为 `CMakeLists.txt` 和头文件还不存在。

- [ ] **Step 3: 搭最小 build scaffold**
  - `CMakeLists.txt`
    - `project(mytrue_vllm LANGUAGES CXX CUDA)`
    - `CMAKE_CXX_STANDARD 17`
    - `enable_testing()`
    - `find_package(CUDAToolkit REQUIRED)`
    - 注册 `qwen_infer`
    - 注册 `test_smoke`
  - `types.h`
    - 定义 `DType`
    - 定义 `DeviceType`
  - `cuda_utils.h`
    - 定义 `MYTRUE_CUDA_CHECK`
  - `main.cpp`
    - 先只输出 `qwen_infer scaffold ready`

- [ ] **Step 4: 重跑 smoke test**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_smoke
ctest --test-dir mytrue_vllm/build -R smoke -V
```

预期：`smoke` 通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/CMakeLists.txt mytrue_vllm/include/common/types.h mytrue_vllm/include/common/cuda_utils.h mytrue_vllm/src/main.cpp mytrue_vllm/tests/cpp/test_smoke.cpp
git commit -m "feat: scaffold standalone mytrue_vllm build"
```

### 任务 3：补齐配置解析、请求状态和 CLI 契约

**Files:**
- Create: `mytrue_vllm/include/model/model_config.h`
- Create: `mytrue_vllm/src/model/model_config.cpp`
- Create: `mytrue_vllm/include/engine/request.h`
- Create: `mytrue_vllm/src/engine/request.cpp`
- Create: `mytrue_vllm/include/engine/llm_engine.h`
- Create: `mytrue_vllm/src/engine/llm_engine.cpp`
- Create: `mytrue_vllm/tests/cpp/test_config_request.cpp`
- Create: `mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json`
- Modify: `mytrue_vllm/CMakeLists.txt`
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: 写配置和请求状态的失败测试**
  - 用 `toy_qwen_config.json` 校验：
    - `hidden_size == 16`
    - `num_attention_heads == 4`
    - `num_key_value_heads == 2`
  - 构造 `Request`
    - `prompt_token_ids = {11,22,33}`
    - 调用 `AppendGeneratedToken(44)`
    - 校验：
      - `cur_seq_len == 4`
      - `num_generated_tokens == 1`
      - `generated_token_ids.back() == 44`

- [ ] **Step 2: 运行测试，确认当前失败**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_config_request
ctest --test-dir mytrue_vllm/build -R config_request -V
```

预期：编译失败，因为配置、请求和引擎接口还不存在。

- [ ] **Step 3: 实现配置对象、请求对象和 CLI 外壳**
  - `ModelConfig`
    - `hidden_size`
    - `intermediate_size`
    - `num_hidden_layers`
    - `num_attention_heads`
    - `num_key_value_heads`
    - `vocab_size`
    - `max_position_embeddings`
    - `rms_norm_eps`
    - `rope_theta`
  - `Request`
    - `prompt_token_ids`
    - `generated_token_ids`
    - `all_token_ids`
    - `cur_seq_len`
    - `max_new_tokens`
    - `AppendGeneratedToken(...)`
  - `LLMEngine`
    - 先只定义 `LoadModel(...)` 和 `Generate(...)`
  - `main.cpp`
    - 先建立最小 CLI 契约：
      - `--model-dir`
      - `--tokens-json`

- [ ] **Step 4: 重跑 config/request 测试**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_config_request
ctest --test-dir mytrue_vllm/build -R config_request -V
```

预期：`config_request` 通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/model/model_config.h mytrue_vllm/src/model/model_config.cpp mytrue_vllm/include/engine/request.h mytrue_vllm/src/engine/request.cpp mytrue_vllm/include/engine/llm_engine.h mytrue_vllm/src/engine/llm_engine.cpp mytrue_vllm/tests/cpp/test_config_request.cpp mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json mytrue_vllm/CMakeLists.txt mytrue_vllm/src/main.cpp
git commit -m "feat: add config parsing and request contracts"
```

### 任务 4：实现最小 safetensors 读取器和强类型权重加载

**Files:**
- Create: `mytrue_vllm/scripts/create_toy_qwen_fixture.py`
- Create: `mytrue_vllm/include/model/safetensors_reader.h`
- Create: `mytrue_vllm/src/model/safetensors_reader.cpp`
- Create: `mytrue_vllm/include/model/weight_loader.h`
- Create: `mytrue_vllm/src/model/weight_loader.cpp`
- Create: `mytrue_vllm/tests/cpp/test_weight_loader.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 写 weight loader 的失败测试**
  - 读取 `mytrue_vllm/tests/fixtures/toy_qwen`
  - 校验：
    - `layers.size() == 2`
    - `embed_tokens.shape[0] == 64`
    - `layers[0].q_proj.shape[0] == 16`

- [ ] **Step 2: 运行测试，确认当前失败**

```powershell
uv run python mytrue_vllm/scripts/create_toy_qwen_fixture.py --output-dir mytrue_vllm/tests/fixtures/toy_qwen
cmake --build mytrue_vllm/build --config Release --target test_weight_loader
ctest --test-dir mytrue_vllm/build -R weight_loader -V
```

预期：脚本、读取器或权重加载逻辑缺失导致失败。

- [ ] **Step 3: 实现 toy fixture、safetensors 读取器和强类型权重结构**
  - `create_toy_qwen_fixture.py`
    - 写 `config.json`
    - 生成 `model.safetensors`
    - 包含：
      - `embed_tokens`
      - `final norm`
      - `lm_head`
      - 2 层 Qwen 权重
  - `SafeTensorsReader`
    - 能拿到：
      - `TensorDescriptor`
      - 原始字节指针
  - `QwenLayerWeights`
    - `input_norm`
    - `q_proj / k_proj / v_proj / o_proj`
    - `post_attention_norm`
    - `gate_proj / up_proj / down_proj`
  - `QwenWeights`
    - `embed_tokens`
    - `layers`
    - `final_norm`
    - `lm_head`

- [ ] **Step 4: 重跑 fixture 生成和 weight loader 测试**

```powershell
uv run python mytrue_vllm/scripts/create_toy_qwen_fixture.py --output-dir mytrue_vllm/tests/fixtures/toy_qwen
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_weight_loader
ctest --test-dir mytrue_vllm/build -R weight_loader -V
```

预期：`weight_loader` 通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/scripts/create_toy_qwen_fixture.py mytrue_vllm/include/model/safetensors_reader.h mytrue_vllm/src/model/safetensors_reader.cpp mytrue_vllm/include/model/weight_loader.h mytrue_vllm/src/model/weight_loader.cpp mytrue_vllm/tests/cpp/test_weight_loader.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add minimal safetensors reader and weight loader"
```

### 任务 5：搭运行时底座（Tensor / DeviceBuffer / Workspace / GEMM）

**Files:**
- Create: `mytrue_vllm/include/runtime/tensor.h`
- Create: `mytrue_vllm/include/runtime/device_buffer.h`
- Create: `mytrue_vllm/src/runtime/device_buffer.cpp`
- Create: `mytrue_vllm/include/runtime/workspace_manager.h`
- Create: `mytrue_vllm/src/runtime/workspace_manager.cpp`
- Create: `mytrue_vllm/include/runtime/gemm_runner.h`
- Create: `mytrue_vllm/src/runtime/gemm_runner.cpp`
- Create: `mytrue_vllm/tests/cpp/test_runtime_base.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 写 runtime substrate 的失败测试**
  - 目标：
    - `DeviceBuffer` 能分配、拷贝、回拷
    - `GemmRunner` 至少能跑一个 `2x2 x 2x2` 的 `FP32` GEMM
  - 验收：
    - 输出矩阵元素接近 `19` 和 `50`

- [ ] **Step 2: 运行测试，确认底座尚未实现**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_runtime_base
ctest --test-dir mytrue_vllm/build -R runtime_base -V
```

预期：编译失败。

- [ ] **Step 3: 实现底座**
  - `TensorView`
    - `data`
    - `dtype`
    - `device`
    - `shape`
    - `stride`
  - `DeviceBuffer`
    - `AllocateBytes`
    - `CopyFromHost`
    - `CopyToHost`
    - `size_bytes`
  - `WorkspaceManager`
    - `Request(size_t bytes)`
  - `GemmRunner`
    - 初始化和销毁 `cublasHandle_t`
    - 先实现 `MatMulFp32(...)`

- [ ] **Step 4: 重跑 runtime 测试**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_runtime_base
ctest --test-dir mytrue_vllm/build -R runtime_base -V
```

预期：`runtime_base` 通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/runtime/tensor.h mytrue_vllm/include/runtime/device_buffer.h mytrue_vllm/src/runtime/device_buffer.cpp mytrue_vllm/include/runtime/workspace_manager.h mytrue_vllm/src/runtime/workspace_manager.cpp mytrue_vllm/include/runtime/gemm_runner.h mytrue_vllm/src/runtime/gemm_runner.cpp mytrue_vllm/tests/cpp/test_runtime_base.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add runtime substrate for tensors and gemm"
```

### 任务 6：补齐基础 CUDA Kernel（Embedding / RMSNorm / RoPE / Sampler）

**Files:**
- Create: `mytrue_vllm/include/kernels/launchers.h`
- Create: `mytrue_vllm/src/kernels/embedding.cu`
- Create: `mytrue_vllm/src/kernels/rmsnorm.cu`
- Create: `mytrue_vllm/src/kernels/rope.cu`
- Create: `mytrue_vllm/src/kernels/sampler.cu`
- Create: `mytrue_vllm/tests/cpp/test_kernel_primitives.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 写 primitive kernels 的失败测试**
  - 目标：
    - 给定 logits `[1,4,2,3]`
    - 调用 greedy sampler
    - 返回 token id `1`

- [ ] **Step 2: 运行测试，确认 launcher 和 kernel 尚不存在**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_kernel_primitives
ctest --test-dir mytrue_vllm/build -R kernel_primitives -V
```

预期：编译失败。

- [ ] **Step 3: 实现基础 launcher 和 kernel**
  - `LaunchEmbeddingGather(...)`
  - `LaunchRmsNorm(...)`
  - `LaunchRoPE(...)`
  - `LaunchGreedySampleForTest(...)`
  - 第一阶段只要求 correctness-first，不追求 fuse 和性能最优

- [ ] **Step 4: 重跑 primitive kernel 测试**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_kernel_primitives
ctest --test-dir mytrue_vllm/build -R kernel_primitives -V
```

预期：`kernel_primitives` 通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/kernels/launchers.h mytrue_vllm/src/kernels/embedding.cu mytrue_vllm/src/kernels/rmsnorm.cu mytrue_vllm/src/kernels/rope.cu mytrue_vllm/src/kernels/sampler.cu mytrue_vllm/tests/cpp/test_kernel_primitives.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add primitive cuda kernels"
```

### 任务 7：打通 Qwen Prefill 路径和首 token 校验

**Files:**
- Create: `mytrue_vllm/include/model/decoder_layer.h`
- Create: `mytrue_vllm/src/model/decoder_layer.cpp`
- Create: `mytrue_vllm/include/model/qwen_model.h`
- Create: `mytrue_vllm/src/model/qwen_model.cpp`
- Create: `mytrue_vllm/include/runtime/model_runner.h`
- Create: `mytrue_vllm/src/runtime/model_runner.cpp`
- Create: `mytrue_vllm/src/kernels/dense_attention.cu`
- Create: `mytrue_vllm/tests/python/test_prefill_first_token.py`
- Modify: `mytrue_vllm/include/kernels/launchers.h`
- Modify: `mytrue_vllm/src/main.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 写首 token 集成测试**
  - 流程：
    - tokenize prompt
    - 生成 HuggingFace reference
    - 调用 `qwen_infer.exe`
    - 读取 `actual.json`
    - 对比第一步 `argmax_token_id`

- [ ] **Step 2: 运行集成测试，确认当前尚未打通**

```powershell
uv run pytest mytrue_vllm/tests/python/test_prefill_first_token.py::test_prefill_first_token_matches_reference -v -m integration
```

预期：

- 未设置 `MYTRUE_VLLM_MODEL_DIR` 时：SKIP
- 设置真实模型后：因为 prefill 还没实现而 FAIL

- [ ] **Step 3: 实现 prefill 执行链**
  - `ModelRunner`
    - `Load(...)`
    - `RunPrefill(...)`
  - `DecoderLayer`
    - `ForwardPrefill(...)`
  - `QwenModel`
    - `Load(...)`
    - `ForwardPrefillArgmax(...)`
  - `dense_attention.cu`
    - 提供 `LaunchDenseAttentionPrefill(...)`
    - 第一版只支持 `batch_size=1`
    - 因果 mask correctness-first
  - `main.cpp`
    - 补齐 CLI：
      - `--model-dir`
      - `--tokens-json`
      - `--max-new-tokens`
      - `--dump-steps-json`

- [ ] **Step 4: 设置模型目录后重跑首 token 测试**

```powershell
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python/test_prefill_first_token.py::test_prefill_first_token_matches_reference -v -m integration
```

预期：PASS。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/src/kernels/dense_attention.cu mytrue_vllm/tests/python/test_prefill_first_token.py mytrue_vllm/src/main.cpp mytrue_vllm/CMakeLists.txt mytrue_vllm/include/kernels/launchers.h
git commit -m "feat: add qwen prefill path and first-token check"
```

### 任务 8：加入连续 KV Cache 和单步 Decode

**Files:**
- Create: `mytrue_vllm/include/memory/continuous_kv_cache.h`
- Create: `mytrue_vllm/src/memory/continuous_kv_cache.cpp`
- Create: `mytrue_vllm/tests/cpp/test_continuous_kv_cache.cpp`
- Create: `mytrue_vllm/tests/python/test_decode_step.py`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/decoder_layer.h`
- Modify: `mytrue_vllm/src/model/decoder_layer.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: 写 KV Cache 和第二步 decode 的失败测试**
  - C++ 单测：
    - `ContinuousKVCache cache;`
    - `cache.Allocate(cfg, 32);`
    - 断言 `num_layers() == 2`
  - Python 集成测试：
    - 对 reference 跑 `max_new_tokens=2`
    - 跑你的引擎
    - 对齐 `steps[1]["argmax_token_id"]`

- [ ] **Step 2: 运行测试，确认当前失败**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V
uv run pytest mytrue_vllm/tests/python/test_decode_step.py::test_second_token_matches_reference -v -m integration
```

预期：C++ 编译失败，或集成测试在第 2 个 token 上 mismatch。

- [ ] **Step 3: 实现连续 KV Cache，并把 prefill/decode 明确分开**
  - `ContinuousKVCache`
    - `Allocate(...)`
    - `Layer(...)`
    - `num_layers()`
    - `Reset()`
  - `ModelRunner`
    - `RunPrefill(...)`
    - `RunDecodeStep(...)`
    - 内部持有 `ContinuousKVCache`
  - `DecoderLayer`
    - 增加 `ForwardDecode(...)`
  - `QwenModel`
    - 能走单 token decode

- [ ] **Step 4: 重跑 KV cache 单测和第二步 decode 集成测试**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python/test_decode_step.py::test_second_token_matches_reference -v -m integration
```

预期：都通过。

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/memory/continuous_kv_cache.h mytrue_vllm/src/memory/continuous_kv_cache.cpp mytrue_vllm/tests/cpp/test_continuous_kv_cache.cpp mytrue_vllm/tests/python/test_decode_step.py mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add continuous kv cache and decode step"
```

### 任务 9：完成多步生成循环与端到端校验

**Files:**
- Create: `mytrue_vllm/tests/python/test_qwen_generate_integration.py`
- Create: `mytrue_vllm/tests/fixtures/prompts/math.txt`
- Create: `mytrue_vllm/tests/fixtures/prompts/edge.txt`
- Create: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: 写最终多步生成集成测试**
  - prompt 集：
    - `hello_cuda.txt`
    - `bilingual.txt`
    - `math.txt`
  - 流程：
    - tokenize
    - 生成 HuggingFace reference（`max_new_tokens=4`）
    - 跑 `qwen_infer.exe`
    - 用 `compare_next_token.py` 做逐步对比

- [ ] **Step 2: 运行测试，确认当前还没有完整通过**

```powershell
uv run pytest mytrue_vllm/tests/python/test_qwen_generate_integration.py -v -m integration
```

预期：FAIL，因为还没真正完成多步生成循环和停止条件。

- [ ] **Step 3: 实现最终生成循环、step dump 和 README**
  - `LLMEngine`
    - `Generate(...)`
    - 先做一次 `RunPrefill(...)`
    - 然后循环：
      - 取上一步 token
      - 调 `RunDecodeStep(...)`
      - 追加到 `Request`
      - 判断 `EOS / max_new_tokens`
    - 返回：
      - `generated_token_ids`
      - `steps`
  - `GenerationStep`
    - `step`
    - `mode`
    - `argmax_token_id`
    - `processed_tokens`
  - `main.cpp`
    - 把 `result.steps` 序列化到 `--dump-steps-json`
  - `README.md`
    - 说明：
      - 如何下载模型
      - 如何构建
      - 如何跑 reference
      - 如何跑 C++/CUDA runtime
      - 如何比较结果

- [ ] **Step 4: 跑全量本地测试**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release
ctest --test-dir mytrue_vllm/build -V
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python -v -m "not integration"
uv run pytest mytrue_vllm/tests/python/test_qwen_generate_integration.py -v -m integration
```

预期：

- 所有 C++ 测试通过
- 所有非 integration Python 测试通过
- integration prompt 全部能通过 `compare_next_token.py`

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/tests/python/test_qwen_generate_integration.py mytrue_vllm/tests/fixtures/prompts/math.txt mytrue_vllm/tests/fixtures/prompts/edge.txt mytrue_vllm/README.md mytrue_vllm/include/engine/llm_engine.h mytrue_vllm/src/engine/llm_engine.cpp mytrue_vllm/src/main.cpp
git commit -m "feat: finish qwen phase1 generate loop"
```

## 自检

### 规格覆盖检查

- 模型下载、tokenize、reference 输出：任务 1、任务 9
- `Qwen2.5-0.5B` 配置解析与直接 safetensors 加载：任务 3、任务 4
- 运行时底座：任务 5
- 基础 kernel：任务 6
- prefill 首 token 正确性：任务 7
- 连续 KV Cache + 单步 decode：任务 8
- 单请求多步生成 + `argmax next token` 对齐：任务 9

### 占位项检查

- 没有保留 `TODO / TBD / implement later`
- 所有任务都给出了明确文件路径
- 所有任务都给出了命令和预期结果

### 类型一致性检查

- `ModelConfig`
- `Request`
- `GenerationConfig`
- `GenerationResult`
- `GenerationStep`
- `ModelRunner`
- `ContinuousKVCache`
- `ModelStepOutput`

以上命名在整份中文计划中与英文本保持一致，没有另起一套术语。

## 建议执行顺序

如果你是自己按中文计划推进，我建议严格按下面顺序走：

1. 先做任务 1 到任务 4，把输入、reference、配置、权重加载全搞稳
2. 再做任务 5 和任务 6，把运行时底座和基础 kernel 搭起来
3. 再做任务 7，只盯住 prefill 首 token 对齐
4. 然后做任务 8，把连续 KV Cache 和第二步 decode 跑通
5. 最后做任务 9，完成多步生成和端到端验证

不要跳步，也不要提前把 `Paged KV / Scheduler / BatchMetadata` 混进来。
