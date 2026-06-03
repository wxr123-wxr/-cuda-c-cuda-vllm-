# Qwen2.5-0.5B 第一阶段成果记录

> 日期：2026-04-23
> 范围：`mytrue_vllm/`

## 1. 阶段目标

第一阶段的目标是完成一套“正确性优先”的单请求推理基线：

- 模型：`Qwen2.5-0.5B-Instruct`
- 精度：当前计算链路以 correctness-first 为主，围绕 FP16/BF16 权重加载 + FP32 计算基线搭建
- 能力：`prefill + multi-step decode + continuous KV cache`
- 校验：与 HuggingFace reference 的 `argmax next token` 逐步对齐

这一阶段不追求最终高性能，而是优先把执行链路、权重格式、KV cache 语义和测试闭环全部打通。

## 2. 已完成的核心实现

### 2.1 工程与构建体系

- 搭建了独立于上层仓库的大模型推理子工程：
  - `mytrue_vllm/CMakeLists.txt`
  - `mytrue_vllm/build/`
- 形成了清晰的执行链路：
  - `CLI -> LLMEngine -> ModelRunner -> QwenModel -> DecoderLayer -> CUDA kernels`
- 已产出可执行文件：
  - `mytrue_vllm/build/Release/qwen_infer.exe`

### 2.2 模型资产与参考校验链路

已实现完整的 Python 辅助工具链：

- 模型下载：
  - `mytrue_vllm/scripts/download_qwen_snapshot.py`
- 文本转 token ids：
  - `mytrue_vllm/scripts/tokenize_qwen.py`
- HuggingFace reference 逐步生成：
  - `mytrue_vllm/scripts/hf_reference_generate.py`
- 逐步 `argmax token` 结果对比：
  - `mytrue_vllm/scripts/compare_next_token.py`

当前本地真实模型已放在：

- `mytrue_vllm/models/Qwen2.5-0.5B-Instruct`

### 2.3 模型配置、权重加载与运行时底座

已完成以下底层能力：

- `config.json` 配置解析
- 最小 `safetensors` 读取器
- 类型化 `Qwen` 权重加载器
- `TensorView / DeviceBuffer / WorkspaceManager / GemmRunner`
- 基础 CUDA launcher 接口

同时补齐了真实 Qwen 权重兼容细节：

- 支持 `tied embedding` 回退为 `lm_head`
- 支持 `q_proj / k_proj / v_proj` bias 加载

### 2.4 模型前向与单请求生成能力

当前已经实现：

- `prefill` 首 token 推理
- `ContinuousKVCache`
- 单步 decode
- 多步生成循环
- `steps` JSON 序列化输出

也就是说，当前运行时已经具备：

- 真实模型加载
- prompt prefill
- KV cache 写入与读取
- 多步 token 生成
- 逐步结果导出与对比

### 2.5 已完成的核心算子路径

已打通的核心算子/模块：

- `Embedding`
- `RMSNorm`
- `RoPE`
- `Dense Attention`
- `Greedy Sampler`
- `DecoderLayer`
- `QwenModel`

其中 attention 已覆盖：

- `prefill` 的 dense causal attention
- 基于 continuous KV cache 的 decode attention

### 2.6 测试体系

已建立 C++ + Python 双层测试闭环。

当前 C++ 测试包括：

- `test_smoke.cpp`
- `test_config_request.cpp`
- `test_weight_loader.cpp`
- `test_runtime_base.cpp`
- `test_kernel_primitives.cpp`
- `test_continuous_kv_cache.cpp`

当前 Python 测试包括：

- `test_reference_pipeline.py`
- `test_prefill_first_token.py`
- `test_decode_step.py`
- `test_qwen_generate_integration.py`

## 3. 第一阶段验证结果

以下命令已经在当前环境中实际运行并通过：

### 3.1 全量 C++ 测试

```powershell
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
```

结果：

- `6/6` 通过

### 3.2 全量 Python 测试

```powershell
uv run --no-project pytest mytrue_vllm/tests/python -v
```

结果：

- `7/7` 通过

### 3.3 逐步对齐结果

当前已验证通过的对齐能力：

- 首 token `prefill` 对齐 HuggingFace reference
- 第二个 token `decode` 对齐 HuggingFace reference
- 多步 `argmax next token` 对齐 HuggingFace reference

已覆盖 prompt：

- `hello_cuda.txt`
- `bilingual.txt`
- `math.txt`
- `edge.txt`

## 4. 第一阶段产出价值

这一阶段的主要价值不是“性能极致”，而是建立了一个稳定、可信、可继续演化的推理基线：

- 跑通了真实模型而不是 toy mock
- 建立了端到端 reference 校验链路
- 明确了 `prefill / decode / KV cache / step dump` 的语义
- 为第二阶段的分页显存、分页 attention 和调度器演进打下了稳定底座

## 5. 当前局限

第一阶段仍然明确存在以下限制：

- 仅支持单请求执行
- 尚未实现 `Paged KV-Cache`
- 尚未实现 `Paged Attention`
- 尚未实现 `Continuous Batching`
- 尚未实现 `Chunked Prefill`
- 尚未实现 `Scheduler / BatchMetadata / GPUWorker`
- 当前仍以 correctness-first 为主，尚不是最终高性能版

## 6. 第二阶段的直接输入

第二阶段可以直接建立在当前产物之上，最重要的已有基础是：

- 稳定的 `QwenModel / DecoderLayer / ModelRunner` 链路
- 已通过验证的 `continuous KV cache` 语义
- 可用于回归对比的 HuggingFace reference 和本地测试集
- 可运行的 CLI 与 JSON 输出协议

因此，第二阶段不需要重做第一阶段的正确性基线，而是可以直接聚焦：

- `Paged KV-Cache`
- `Decode Paged Attention`

并继续保持逐步对齐验证。
