# Phase 11A 总结

阶段文档命名日：2026-05-08

## 本阶段目标

在不回退现有 `paged attention`、`chunked prefill`、`packed-prefill` 与批处理执行路径的前提下，
把工程从 `Qwen-only` 原型推进到 `Qwen + Llama` 兼容主线，并补齐最小可回归的
`toy_llama` 测试素材。

## 本阶段落地点

- 新增 `toy_llama_config.json`，提供最小 `Llama` 配置样例
- 新增 `create_toy_llama_fixture.py`，测试时动态生成 `config.json + model.safetensors`
- 新增 `test_llama_toy_integration.py`，通过 `qwen_infer.exe` 验证最小 CLI 路径
- 新增 `LlamaModel` 薄封装，优先复用共享 decoder-only 基础设施，避免复制一套执行内核

## 边界说明

- 本阶段是 `Qwen + Llama` 兼容主线，不是全量 HuggingFace Llama 生态适配
- 重点是最小可运行、可回归、可持续扩展的主链路
- `CUDA Graph`、量化、multi-GPU、全量变体兼容仍然留在后续阶段

## 验证

- Python integration:
  - `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_llama_toy_integration.py -v -m integration`

## 说明

- `toy_llama` fixture 设计为测试时动态生成，避免把额外的二进制 `safetensors` 提交进仓库
- `LlamaModel` 复用的是现有 decoder-only 数学与 kernel 主链路，模型族差异尽量收敛在装配层
