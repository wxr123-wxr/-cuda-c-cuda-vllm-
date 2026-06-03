# Phase 11A Llama Compatibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保持 `Phase 10A` 的 paged attention / packed-prefill / specialized-kernel / batch trace 能力不回退的前提下，为 `mytrue_vllm/` 补齐 `Llama` 架构兼容能力，并提供最小可验证的 `Llama` 运行链路。

**Architecture:** 先在 `ModelConfig` 中显式引入 `ModelFamily`，再把 `ModelRunner` 从硬编码持有 `QwenModel`，重构为依赖统一 `CausalLMModel` 接口。随后拆出共享的 decoder-only 权重结构和模型基类，让 `QwenModel` 与 `LlamaModel` 共用底层层实现、KV cache、attention kernel、packed-prefill 链路，只在配置识别、权重映射和模型装配层体现差异。

**Tech Stack:** C++17、CUDA、现有 `PagedKVCache` / `DecoderLayer` / `QwenModel` runtime、PowerShell、`uv`、CMake、ctest、pytest、safetensors、toy fixture 生成脚本。

---

执行注记：

- 当前工作区没有 `.git`；本计划把“提交”步骤统一替换为“写入阶段检查点日志”。
- 检查点日志统一写入 `mytrue_vllm/tmp_phase11a_execution_checkpoints.log`。
- 除非任务内另有说明，所有 C++ 验证都使用：
  - `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target <target>`
  - `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "<regex>"`
- 由于 `Phase 11A` 只覆盖 `Llama` 兼容，不覆盖 `CUDA Graph`、整层 `fused`、quantization、multi-GPU，执行中如果出现这些方向的分支需求，应视为越界并停止扩展。

## Scope Check

这份 spec 只覆盖一个子系统：`Qwen-only` 推理引擎向 `Qwen + Llama` 双模型族兼容的演进。它不同时展开 `CUDA Graph`、整层 `fused`、quantization、multi-GPU，因此可以用一份实现计划落地，不需要再拆成多份子计划。

## File Map

### 模型族配置与抽象边界

- Modify: `mytrue_vllm/include/model/model_config.h`
  - 引入 `ModelFamily`，让 `ModelConfig` 带显式模型族语义。
- Modify: `mytrue_vllm/src/model/model_config.cpp`
  - 基于 `model_type` / `architectures` 识别 `Qwen` 与 `Llama`。
- Create: `mytrue_vllm/include/model/causal_lm_model.h`
  - 定义 runtime 统一模型接口，供 `ModelRunner` 持有。

### 共享权重结构与模型实现

- Modify: `mytrue_vllm/include/model/weight_loader.h`
  - 提取共享 `DecoderLayerWeights` / `DecoderOnlyWeights`，新增 `LoadLlamaWeights(...)`。
- Modify: `mytrue_vllm/src/model/weight_loader.cpp`
  - 落地 `Llama` 权重命名映射与通用加载辅助逻辑。
- Create: `mytrue_vllm/include/model/decoder_only_model_base.h`
  - 抽取 `Qwen` 与 `Llama` 共用的 forward / load-to-device 基类。
- Create: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
  - 承接当前 `QwenModel` 中的共享推理数学路径与 tensor 转换辅助逻辑。
- Modify: `mytrue_vllm/include/model/qwen_model.h`
  - 让 `QwenModel` 继承统一接口并变成 `Qwen` 装配薄封装。
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
  - 仅保留 `Qwen` 专属装配逻辑，重用共享 base。
- Create: `mytrue_vllm/include/model/llama_model.h`
  - 新增 `LlamaModel`，实现统一接口。
- Create: `mytrue_vllm/src/model/llama_model.cpp`
  - 负责 `Llama` 权重装配，并复用共享 base。

### Runtime 接线

- Modify: `mytrue_vllm/include/runtime/model_runner.h`
  - 把 `QwenModel model_` 替换成 `std::unique_ptr<CausalLMModel>`。
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
  - 根据 `ModelFamily` 构造 `QwenModel` 或 `LlamaModel`。

### Fixture 与测试

- Create: `mytrue_vllm/tests/fixtures/configs/toy_llama_config.json`
  - 最小 `Llama` 配置样例。
- Create: `mytrue_vllm/scripts/create_toy_llama_fixture.py`
  - 生成 `tests/fixtures/toy_llama/` 所需的 `config.json` 与 `model.safetensors`。
- Modify: `mytrue_vllm/tests/cpp/test_config_request.cpp`
  - 验证 `ModelFamily` 识别与 `Request` 兼容。
- Modify: `mytrue_vllm/tests/cpp/test_weight_loader.cpp`
  - 新增 `LoadLlamaWeights(...)` 覆盖。
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
  - 验证 `ModelRunner` 的 `Llama` 加载与 prefill 主链路。
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
  - 验证 `GPUWorker` 可直接加载 `toy_llama` 并执行最小迭代。
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`
  - 验证 `LLMEngine` batch 路径在 `toy_llama` 上不崩溃且 trace 自洽。
- Create: `mytrue_vllm/tests/python/test_llama_toy_integration.py`
  - 通过 `qwen_infer.exe` 走最小 CLI 端到端 `Llama` 验证。

### 文档与阶段收口

- Modify: `mytrue_vllm/README.md`
  - 把项目描述从 `Qwen-only` 更新为 `Qwen + Llama` 双模型族兼容。
- Modify: `mytrue_vllm/docs/README.md`
  - 增加 `Phase 11A` 设计 / 计划 / 总结入口。
- Create: `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11a-summary.zh-CN.md`
  - 记录 `Llama` 兼容完成边界、验证矩阵与后续 `Phase 11B` 衔接点。

## Task 1: 引入 ModelFamily 并建立配置识别回归

**Files:**
- Modify: `mytrue_vllm/include/model/model_config.h`
- Modify: `mytrue_vllm/src/model/model_config.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_config_request.cpp`
- Create: `mytrue_vllm/tests/fixtures/configs/toy_llama_config.json`

- [ ] **Step 1: 先写会失败的配置识别测试**

在 `mytrue_vllm/tests/cpp/test_config_request.cpp` 把现有单个 `Qwen` 配置断言扩成 `Qwen + Llama` 双配置断言：

```cpp
#include <stdexcept>

#include "engine/request.h"
#include "model/model_config.h"

int main() {
  auto qwen_cfg = mytrue_vllm::LoadModelConfig(
      "mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json");
  if (qwen_cfg.family != mytrue_vllm::ModelFamily::kQwen) {
    throw std::runtime_error("toy_qwen config should be recognized as qwen");
  }
  if (qwen_cfg.hidden_size != 16 || qwen_cfg.num_attention_heads != 4 ||
      qwen_cfg.num_key_value_heads != 2) {
    throw std::runtime_error("qwen model config parsed incorrectly");
  }

  auto llama_cfg = mytrue_vllm::LoadModelConfig(
      "mytrue_vllm/tests/fixtures/configs/toy_llama_config.json");
  if (llama_cfg.family != mytrue_vllm::ModelFamily::kLlama) {
    throw std::runtime_error("toy_llama config should be recognized as llama");
  }
  if (llama_cfg.hidden_size != 16 || llama_cfg.num_attention_heads != 4 ||
      llama_cfg.num_key_value_heads != 2) {
    throw std::runtime_error("llama model config parsed incorrectly");
  }

  mytrue_vllm::Request req;
  req.request_id = "req-1";
  req.prompt_token_ids = {11, 22, 33};
  req.all_token_ids = req.prompt_token_ids;
  req.num_prompt_tokens = 3;
  req.max_new_tokens = 4;
  req.AppendGeneratedToken(44);

  if (req.cur_seq_len != 4 || req.num_generated_tokens != 1 ||
      req.generated_token_ids.back() != 44) {
    throw std::runtime_error("request state update failed");
  }
  return 0;
}
```

- [ ] **Step 2: 添加最小 toy_llama_config fixture**

新建 `mytrue_vllm/tests/fixtures/configs/toy_llama_config.json`：

```json
{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-06,
  "rope_theta": 10000.0
}
```

- [ ] **Step 3: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_config_request
```

Expected:

- 编译失败，提示 `ModelFamily` 或 `family` 字段尚未定义。

- [ ] **Step 4: 在 ModelConfig 中定义 ModelFamily**

把 `mytrue_vllm/include/model/model_config.h` 改成：

```cpp
#pragma once

#include <cstdint>
#include <string>

namespace mytrue_vllm {

enum class ModelFamily : std::int32_t {
  kUnknown = 0,
  kQwen = 1,
  kLlama = 2,
};

inline const char* ModelFamilyName(ModelFamily family) {
  switch (family) {
    case ModelFamily::kUnknown:
      return "unknown";
    case ModelFamily::kQwen:
      return "qwen";
    case ModelFamily::kLlama:
      return "llama";
  }
  return "unknown";
}

struct ModelConfig {
  ModelFamily family = ModelFamily::kUnknown;
  std::int32_t hidden_size = 0;
  std::int32_t intermediate_size = 0;
  std::int32_t num_hidden_layers = 0;
  std::int32_t num_attention_heads = 0;
  std::int32_t num_key_value_heads = 0;
  std::int32_t vocab_size = 0;
  std::int32_t max_position_embeddings = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
};

ModelConfig LoadModelConfig(const std::string& path);

}  // namespace mytrue_vllm
```

- [ ] **Step 5: 在配置解析中识别模型族**

在 `mytrue_vllm/src/model/model_config.cpp` 增加模型族提取辅助逻辑：

```cpp
std::string ExtractStringField(const std::string& text, const std::string& key) {
  const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    return "";
  }
  return match[1].str();
}

bool ContainsText(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

ModelFamily DetectModelFamily(const std::string& text) {
  const std::string model_type = ExtractStringField(text, "model_type");
  if (model_type == "qwen2") {
    return ModelFamily::kQwen;
  }
  if (model_type == "llama") {
    return ModelFamily::kLlama;
  }
  if (ContainsText(text, "Qwen2ForCausalLM")) {
    return ModelFamily::kQwen;
  }
  if (ContainsText(text, "LlamaForCausalLM")) {
    return ModelFamily::kLlama;
  }
  throw std::runtime_error("unsupported or unknown model family in config");
}
```

并在 `LoadModelConfig(...)` 里先写入：

```cpp
  ModelConfig cfg;
  cfg.family = DetectModelFamily(text);
  cfg.hidden_size = ExtractIntField(text, "hidden_size");
```

- [ ] **Step 6: 重新运行配置测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_config_request
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "config_request"
```

Expected:

- `test_config_request` 编译通过
- `config_request` 通过

- [ ] **Step 7: 记录 Task 1 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11a_execution_checkpoints.log "Task 1 complete: model family detection and config regression passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 `Task 1` 记录。

## Task 2: 引入共享 DecoderOnlyWeights 与 Llama 权重加载、toy_llama fixture

**Files:**
- Modify: `mytrue_vllm/include/model/weight_loader.h`
- Modify: `mytrue_vllm/src/model/weight_loader.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_weight_loader.cpp`
- Create: `mytrue_vllm/scripts/create_toy_llama_fixture.py`

- [ ] **Step 1: 先写 Llama 权重加载失败测试**

把 `mytrue_vllm/tests/cpp/test_weight_loader.cpp` 改成：

```cpp
#include <stdexcept>

#include "model/weight_loader.h"

int main() {
  auto qwen_weights = mytrue_vllm::LoadQwenWeights("mytrue_vllm/tests/fixtures/toy_qwen");
  if (qwen_weights.layers.size() != 2) {
    throw std::runtime_error("unexpected qwen layer count");
  }
  if (qwen_weights.embed_tokens.shape.at(0) != 64 ||
      qwen_weights.layers[0].q_proj.shape.at(0) != 16) {
    throw std::runtime_error("unexpected qwen tensor shape");
  }

  auto llama_weights =
      mytrue_vllm::LoadLlamaWeights("mytrue_vllm/tests/fixtures/toy_llama");
  if (llama_weights.layers.size() != 2) {
    throw std::runtime_error("unexpected llama layer count");
  }
  if (llama_weights.embed_tokens.shape.at(0) != 64 ||
      llama_weights.layers[0].k_proj.shape.at(0) != 8) {
    throw std::runtime_error("unexpected llama tensor shape");
  }
  return 0;
}
```

- [ ] **Step 2: 运行测试，确认它先失败**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_weight_loader
```

Expected:

- 编译失败，提示 `LoadLlamaWeights(...)` 尚未定义，或缺少 `toy_llama` fixture。

- [ ] **Step 3: 在权重头文件中引入共享结构和 Llama loader**

将 `mytrue_vllm/include/model/weight_loader.h` 调整为：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

struct HostTensor {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

struct DecoderLayerWeights {
  HostTensor input_norm;
  HostTensor q_proj;
  HostTensor q_proj_bias;
  HostTensor k_proj;
  HostTensor k_proj_bias;
  HostTensor v_proj;
  HostTensor v_proj_bias;
  HostTensor o_proj;
  HostTensor post_attention_norm;
  HostTensor gate_proj;
  HostTensor up_proj;
  HostTensor down_proj;
};

struct DecoderOnlyWeights {
  HostTensor embed_tokens;
  std::vector<DecoderLayerWeights> layers;
  HostTensor final_norm;
  HostTensor lm_head;
};

using QwenLayerWeights = DecoderLayerWeights;
using QwenWeights = DecoderOnlyWeights;
using LlamaLayerWeights = DecoderLayerWeights;
using LlamaWeights = DecoderOnlyWeights;

QwenWeights LoadQwenWeights(const std::string& model_dir);
LlamaWeights LoadLlamaWeights(const std::string& model_dir);

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 在 cpp 中实现共享 loader 辅助与 LoadLlamaWeights**

在 `mytrue_vllm/src/model/weight_loader.cpp` 引入统一 helper：

```cpp
DecoderOnlyWeights LoadDecoderOnlyWeights(
    const std::string& model_dir,
    const ModelConfig& cfg) {
  SafeTensorsReader reader((fs::path(model_dir) / "model.safetensors").string());

  DecoderOnlyWeights out;
  out.embed_tokens = CopyTensor(reader, reader.Get("model.embed_tokens.weight"));
  out.final_norm = CopyTensor(reader, reader.Get("model.norm.weight"));
  if (reader.Contains("lm_head.weight")) {
    out.lm_head = CopyTensor(reader, reader.Get("lm_head.weight"));
  }
  out.layers.resize(cfg.num_hidden_layers);

  for (std::int32_t layer_idx = 0; layer_idx < cfg.num_hidden_layers; ++layer_idx) {
    const std::string prefix = "model.layers." + std::to_string(layer_idx);
    auto& layer = out.layers[layer_idx];
    layer.input_norm = CopyTensor(reader, reader.Get(prefix + ".input_layernorm.weight"));
    layer.q_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.q_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.q_proj.bias")) {
      layer.q_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.q_proj.bias"));
    }
    layer.k_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.k_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.k_proj.bias")) {
      layer.k_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.k_proj.bias"));
    }
    layer.v_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.v_proj.weight"));
    if (reader.Contains(prefix + ".self_attn.v_proj.bias")) {
      layer.v_proj_bias = CopyTensor(reader, reader.Get(prefix + ".self_attn.v_proj.bias"));
    }
    layer.o_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.o_proj.weight"));
    layer.post_attention_norm =
        CopyTensor(reader, reader.Get(prefix + ".post_attention_layernorm.weight"));
    layer.gate_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.gate_proj.weight"));
    layer.up_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.up_proj.weight"));
    layer.down_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.down_proj.weight"));
  }
  return out;
}
```

并把两个导出函数写成：

```cpp
QwenWeights LoadQwenWeights(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  return LoadDecoderOnlyWeights(model_dir, cfg);
}

LlamaWeights LoadLlamaWeights(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  return LoadDecoderOnlyWeights(model_dir, cfg);
}
```

- [ ] **Step 5: 新增 toy_llama fixture 生成脚本**

新建 `mytrue_vllm/scripts/create_toy_llama_fixture.py`：

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--intermediate-size", type=int, default=32)
    parser.add_argument("--num-hidden-layers", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--num-key-value-heads", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--max-position-embeddings", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    head_dim = args.hidden_size // args.num_attention_heads
    kv_hidden_size = args.num_key_value_heads * head_dim

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_hidden_layers": args.num_hidden_layers,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "vocab_size": args.vocab_size,
        "max_position_embeddings": args.max_position_embeddings,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    tensors = {
        "model.embed_tokens.weight": torch.arange(
            args.vocab_size * args.hidden_size, dtype=torch.float16
        ).reshape(args.vocab_size, args.hidden_size),
        "model.norm.weight": torch.ones(args.hidden_size, dtype=torch.float16),
        "lm_head.weight": torch.arange(
            args.vocab_size * args.hidden_size, dtype=torch.float16
        ).reshape(args.vocab_size, args.hidden_size),
    }
    for layer_idx in range(args.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = torch.ones(
            args.hidden_size, dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.ones(
            (args.hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.ones(
            (kv_hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.ones(
            (kv_hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.ones(
            (args.hidden_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(
            args.hidden_size, dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.gate_proj.weight"] = torch.ones(
            (args.intermediate_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.up_proj.weight"] = torch.ones(
            (args.intermediate_size, args.hidden_size), dtype=torch.float16
        )
        tensors[f"{prefix}.mlp.down_proj.weight"] = torch.ones(
            (args.hidden_size, args.intermediate_size), dtype=torch.float16
        )

    save_file(tensors, str(output_dir / "model.safetensors"))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 生成 toy_llama fixture**

Run:

```powershell
uv run --python 3.12 --no-project --with torch --with safetensors python mytrue_vllm/scripts/create_toy_llama_fixture.py --output-dir mytrue_vllm/tests/fixtures/toy_llama
```

Expected:

- 生成：
  - `mytrue_vllm/tests/fixtures/toy_llama/config.json`
  - `mytrue_vllm/tests/fixtures/toy_llama/model.safetensors`

- [ ] **Step 7: 重新运行权重加载测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_weight_loader
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "weight_loader"
```

Expected:

- `test_weight_loader` 编译通过
- `weight_loader` 通过

- [ ] **Step 8: 记录 Task 2 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11a_execution_checkpoints.log "Task 2 complete: shared decoder weights, llama loader, and toy fixture passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 `Task 2` 记录。

## Task 3: 抽出统一 CausalLMModel 接口与共享 DecoderOnlyModelBase，保持 Qwen 路径不回退

**Files:**
- Create: `mytrue_vllm/include/model/causal_lm_model.h`
- Create: `mytrue_vllm/include/model/decoder_only_model_base.h`
- Create: `mytrue_vllm/src/model/decoder_only_model_base.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`

- [ ] **Step 1: 为 ModelRunner 的抽象改造先补失败测试**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 增加一段最小断言，验证 `Qwen` 路径在接口抽象后仍保持：

```cpp
    mytrue_vllm::ModelRunner runner;
    runner.Load("mytrue_vllm/tests/fixtures/toy_qwen");
    if (runner.config().family != mytrue_vllm::ModelFamily::kQwen) {
      throw std::runtime_error("model runner should preserve qwen family after load");
    }
```

并保留现有 `RunPrefillChunk(...)` 流和 packed-prefill 测试不变。

- [ ] **Step 2: 运行测试，确认重构前的抽象点还不存在**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
```

Expected:

- 编译失败，后续在将 `ModelRunner` 切到抽象接口时需要补齐相关类型和成员访问。

- [ ] **Step 3: 新建统一模型接口**

新建 `mytrue_vllm/include/model/causal_lm_model.h`：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "memory/kv_cache_backend.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/attention_metadata.h"

namespace mytrue_vllm {

struct ModelStepOutput;
struct PackedPrefillSegmentForwardInput;

class CausalLMModel {
 public:
  virtual ~CausalLMModel() = default;

  virtual void Load(const std::string& model_dir) = 0;
  virtual ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) = 0;
  virtual ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillDeviceTransferStats* device_transfer) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) = 0;
  virtual const ModelConfig& config() const = 0;
};

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 抽出共享 DecoderOnlyModelBase**

新建 `mytrue_vllm/include/model/decoder_only_model_base.h`：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "model/causal_lm_model.h"
#include "model/decoder_layer.h"
#include "model/weight_loader.h"
#include "runtime/gemm_runner.h"
#include "runtime/workspace_manager.h"

namespace mytrue_vllm {

class DecoderOnlyModelBase : public CausalLMModel {
 public:
  const ModelConfig& config() const override { return cfg_; }

  ModelStepOutput ForwardPrefillArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) override;
  ModelStepOutput ForwardPrefillChunkArgmax(
      const std::vector<std::int32_t>& prompt_token_ids,
      std::int32_t start,
      std::int32_t end,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) override;
  std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream) override;
  std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(
      const std::vector<PackedPrefillSegmentForwardInput>& segments,
      const std::vector<std::int32_t>& packed_token_ids,
      const std::vector<std::int32_t>& packed_token_positions,
      PagedKVCache& kv_cache,
      cudaStream_t compute_stream,
      PackedPrefillCudaKernelMode cuda_kernel_mode,
      PackedPrefillDeviceTransferStats* device_transfer) override;
  ModelStepOutput ForwardDecodeArgmax(
      std::int32_t token_id,
      std::int32_t position,
      const DecodeAttentionMetadata& attention_metadata,
      KVCacheBackend& kv_cache,
      cudaStream_t compute_stream,
      std::int32_t sequence_id) override;

 protected:
  void LoadDecoderOnlyWeights(const ModelConfig& cfg, const DecoderOnlyWeights& weights);

  ModelConfig cfg_;
  std::vector<float> embedding_table_host_;
  DeviceBuffer embedding_table_device_;
  std::vector<float> final_norm_weight_;
  DeviceBuffer final_norm_weight_device_;
  DeviceLinear lm_head_;
  std::vector<DecoderLayer> layers_;
  GemmRunner gemm_;
  WorkspaceManager input_workspace_;
  WorkspaceManager output_workspace_;
};

}  // namespace mytrue_vllm
```

并在 `decoder_only_model_base.cpp` 中把当前 `QwenModel.cpp` 里的这些共享逻辑迁进去：

- `ConvertHostTensorToFloat(...)`
- `CopyVectorToDeviceBuffer(...)`
- `RunLinearHost(...)`
- 所有通用 `ForwardPrefill*` / `ForwardDecode*` / packed-prefill forward 数学路径
- `LoadDecoderOnlyWeights(...)`

这一任务的目标是：**先把共享数学路径抽出来，不在 `QwenModel` 里继续塞模型族差异。**

- [ ] **Step 5: 让 QwenModel 变成薄封装**

将 `mytrue_vllm/include/model/qwen_model.h` 改成：

```cpp
#pragma once

#include <string>

#include "model/decoder_only_model_base.h"

namespace mytrue_vllm {

class QwenModel final : public DecoderOnlyModelBase {
 public:
  void Load(const std::string& model_dir) override;
};

}  // namespace mytrue_vllm
```

将 `mytrue_vllm/src/model/qwen_model.cpp` 收缩为：

```cpp
#include "model/qwen_model.h"

#include <filesystem>

#include "model/model_config.h"
#include "model/weight_loader.h"

namespace fs = std::filesystem;

namespace mytrue_vllm {

void QwenModel::Load(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  if (cfg.family != ModelFamily::kQwen) {
    throw std::runtime_error("QwenModel received a non-qwen config");
  }
  const QwenWeights weights = LoadQwenWeights(model_dir);
  LoadDecoderOnlyWeights(cfg, weights);
}

}  // namespace mytrue_vllm
```

- [ ] **Step 6: 把 ModelRunner 改成依赖抽象接口**

在 `mytrue_vllm/include/runtime/model_runner.h` 中：

```cpp
#include "model/causal_lm_model.h"
#include "model/model_config.h"

// ...
  const ModelConfig& config() const {
    if (model_ == nullptr) {
      throw std::runtime_error("model is not loaded");
    }
    return model_->config();
  }

// ...
  std::unique_ptr<CausalLMModel> model_;
```

在 `mytrue_vllm/src/runtime/model_runner.cpp` 中，将 `Load(...)` 改为：

```cpp
void ModelRunner::Load(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  switch (cfg.family) {
    case ModelFamily::kQwen:
      model_ = std::make_unique<QwenModel>();
      break;
    case ModelFamily::kLlama:
      model_ = std::make_unique<LlamaModel>();
      break;
    default:
      throw std::runtime_error("unsupported model family");
  }
  model_->Load(model_dir);
}
```

并把所有原来 `model_.Forward...` 调用改成 `model_->Forward...`。

- [ ] **Step 7: 重新运行 Qwen focused runner 回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream"
```

Expected:

- Qwen 现有 `prefill_chunk_stream` 覆盖全部通过
- 新增 `runner.config().family == kQwen` 断言通过

- [ ] **Step 8: 记录 Task 3 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11a_execution_checkpoints.log "Task 3 complete: causal lm interface and shared decoder base preserved qwen path on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 `Task 3` 记录。

## Task 4: 新增 LlamaModel 与 C++ 主链路回归

**Files:**
- Create: `mytrue_vllm/include/model/llama_model.h`
- Create: `mytrue_vllm/src/model/llama_model.cpp`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_gpu_worker.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp`

- [ ] **Step 1: 先写会失败的 Llama runner / worker / batch 回归**

在 `mytrue_vllm/tests/cpp/test_model_runner_prefill_chunk_stream.cpp` 增加：

```cpp
    mytrue_vllm::ModelRunner llama_runner;
    llama_runner.Load("mytrue_vllm/tests/fixtures/toy_llama");
    llama_runner.Prepare(16, mytrue_vllm::KVCacheBackendType::kPaged);
    const std::int32_t sequence_id = llama_runner.CreateSequence();
    const mytrue_vllm::ModelStepOutput prefill_output =
        llama_runner.RunPrefillChunk({1, 2, 3, 4}, 0, 4, sequence_id);
    if (llama_runner.config().family != mytrue_vllm::ModelFamily::kLlama) {
      throw std::runtime_error("llama runner should expose llama family");
    }
    if (prefill_output.processed_tokens != 4 ||
        prefill_output.attention_backend.empty()) {
      throw std::runtime_error("llama runner should execute a prefill chunk");
    }
```

在 `mytrue_vllm/tests/cpp/test_gpu_worker.cpp` 增加最小 smoke：

```cpp
    mytrue_vllm::GPUWorker llama_worker;
    llama_worker.LoadModel("mytrue_vllm/tests/fixtures/toy_llama");
    llama_worker.Prepare(16, mytrue_vllm::KVCacheBackendType::kPaged);
    if (llama_worker.config().family != mytrue_vllm::ModelFamily::kLlama) {
      throw std::runtime_error("gpu worker should expose llama family");
    }
```

在 `mytrue_vllm/tests/cpp/test_llm_engine_batch.cpp` 增加最小 batch 覆盖：

```cpp
      mytrue_vllm::LLMEngine llama_engine;
      llama_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_llama");

      mytrue_vllm::BatchRequestInput llama_request;
      llama_request.request_id = "llama-short";
      llama_request.prompt_token_ids = {1, 2, 3, 4};
      llama_request.max_new_tokens = 1;

      mytrue_vllm::GenerationConfig llama_cfg;
      llama_cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      llama_cfg.prefill_chunk_tokens = 8;

      const mytrue_vllm::BatchGenerationResult llama_result =
          llama_engine.GenerateBatch({llama_request}, llama_cfg, 1, 8);
      if (llama_result.requests.size() != 1 || llama_result.iterations.empty()) {
        throw std::runtime_error("llama batch path should produce one request and non-empty iterations");
      }
```

- [ ] **Step 2: 运行测试，确认 LlamaModel 还不存在**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
```

Expected:

- 编译失败，提示 `LlamaModel` 尚未定义或 `ModelRunner` 工厂未接入 `kLlama`。

- [ ] **Step 3: 新增 LlamaModel 薄封装**

新建 `mytrue_vllm/include/model/llama_model.h`：

```cpp
#pragma once

#include <string>

#include "model/decoder_only_model_base.h"

namespace mytrue_vllm {

class LlamaModel final : public DecoderOnlyModelBase {
 public:
  void Load(const std::string& model_dir) override;
};

}  // namespace mytrue_vllm
```

新建 `mytrue_vllm/src/model/llama_model.cpp`：

```cpp
#include "model/llama_model.h"

#include <filesystem>
#include <stdexcept>

#include "model/model_config.h"
#include "model/weight_loader.h"

namespace fs = std::filesystem;

namespace mytrue_vllm {

void LlamaModel::Load(const std::string& model_dir) {
  const ModelConfig cfg =
      LoadModelConfig((fs::path(model_dir) / "config.json").string());
  if (cfg.family != ModelFamily::kLlama) {
    throw std::runtime_error("LlamaModel received a non-llama config");
  }
  const LlamaWeights weights = LoadLlamaWeights(model_dir);
  LoadDecoderOnlyWeights(cfg, weights);
}

}  // namespace mytrue_vllm
```

- [ ] **Step 4: 把 LlamaModel 接入 ModelRunner 工厂**

在 `mytrue_vllm/src/runtime/model_runner.cpp` 增加：

```cpp
#include "model/llama_model.h"
#include "model/qwen_model.h"
```

并确认 `Load(...)` 的 `switch (cfg.family)` 已完整包含：

```cpp
    case ModelFamily::kQwen:
      model_ = std::make_unique<QwenModel>();
      break;
    case ModelFamily::kLlama:
      model_ = std::make_unique<LlamaModel>();
      break;
```

- [ ] **Step 5: 重新运行 C++ 主链路回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
```

Expected:

- `Qwen` 现有路径不回退
- `Llama` 的最小 `runner / worker / batch` 覆盖通过

- [ ] **Step 6: 记录 Task 4 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11a_execution_checkpoints.log "Task 4 complete: llama model and c++ runtime path regression passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 `Task 4` 记录。

## Task 5: 补齐 CLI / Python integration / 文档收口

**Files:**
- Create: `mytrue_vllm/tests/python/test_llama_toy_integration.py`
- Modify: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/docs/README.md`
- Create: `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11a-summary.zh-CN.md`

- [ ] **Step 1: 先写最小 Llama CLI integration**

新建 `mytrue_vllm/tests/python/test_llama_toy_integration.py`：

```python
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_toy_llama_cli_path_produces_non_empty_steps(tmp_path: Path) -> None:
    tokens_json = tmp_path / "toy_llama_tokens.json"
    actual_json = tmp_path / "toy_llama_actual.json"
    tokens_json.write_text(
        json.dumps({"token_ids": [1, 2, 3, 4]}, indent=2), encoding="utf-8"
    )

    subprocess.run(
        [
            "mytrue_vllm/build/Release/qwen_infer.exe",
            "--model-dir",
            "mytrue_vllm/tests/fixtures/toy_llama",
            "--tokens-json",
            str(tokens_json),
            "--max-new-tokens",
            "1",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    assert payload["generated_token_ids"]
    assert payload["steps"]
    assert all("attention_backend" in step for step in payload["steps"])
```

- [ ] **Step 2: 运行 integration，确认它先失败**

Run:

```powershell
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_llama_toy_integration.py -v -m integration
```

Expected:

- 若前面 `Llama` runtime 链路仍有缺口，这里会失败；失败点应出现在 CLI 加载或执行路径，而不是测试文件本身语法。

- [ ] **Step 3: 把 README 更新到 Phase 11A 边界**

在 `mytrue_vllm/README.md` 的 runtime snapshot / phase boundary 段落补充：

```md
- the runtime now recognizes both `Qwen` and `Llama` decoder-only model families
- `ModelRunner` no longer hard-codes a `QwenModel`; the runtime selects a model implementation from `ModelFamily`
- `toy_llama` fixture provides a correctness-first regression path for the `Llama` compatibility layer
```

并新增一条最小示例：

```powershell
mytrue_vllm/build/Release/qwen_infer.exe --model-dir mytrue_vllm/tests/fixtures/toy_llama --tokens-json mytrue_vllm/tmp_toy_llama_tokens.json --max-new-tokens 1 --dump-steps-json mytrue_vllm/tmp_toy_llama_actual.json
```

- [ ] **Step 4: 更新 docs 索引并写 Phase 11A summary**

在 `mytrue_vllm/docs/README.md` 的 latest / 快速入口中挂出：

```md
- [阶段十一设计（11A）](./阶段十一/designs/2026-05-08-phase11a-llama-compatibility-design.zh-CN.md)
- [阶段十一计划（11A）](./阶段十一/plans/2026-05-08-phase11a-llama-compatibility-plan.zh-CN.md)
- [阶段十一总结（11A）](./阶段十一/summaries/2026-05-08-phase11a-summary.zh-CN.md)
```

新建 `mytrue_vllm/docs/阶段十一/summaries/2026-05-08-phase11a-summary.zh-CN.md`：

```md
# Phase 11A 总结

阶段文档命名日：2026-05-08

完整验证与收口完成日：2026-05-08

## 本阶段完成内容

- runtime 现已支持识别 `Qwen` 与 `Llama` 两类 decoder-only 模型族
- `ModelRunner` 已从硬编码 `QwenModel` 演进为基于 `ModelFamily` 的模型实例选择
- `LlamaModel` 已接入现有 paged KV、packed-prefill、specialized-kernel 运行主链路
- `toy_llama` fixture 与 CLI integration 已提供最小可回归验证

## 验证矩阵

- C++:
  - `config_request`
  - `weight_loader`
  - `model_runner_prefill_chunk_stream`
  - `test_gpu_worker`
  - `llm_engine_batch`
- Python:
  - `test_llama_toy_integration.py`

## 阶段边界

- 本阶段完成的是 `Llama` 兼容主线
- 本阶段不包含 `CUDA Graph`、整层 `fused`、quantization、multi-GPU
```

- [ ] **Step 5: 重新跑 focused C++ / Python 验证**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_config_request test_weight_loader test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "config_request|weight_loader|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_llama_toy_integration.py -v -m integration
```

Expected:

- 所有 focused C++ 通过
- `test_llama_toy_integration.py` 通过

- [ ] **Step 6: 记录 Task 5 检查点**

Run:

```powershell
Add-Content mytrue_vllm/tmp_phase11a_execution_checkpoints.log "Task 5 complete: llama cli integration and docs closeout passed on $(Get-Date -Format o)"
```

Expected:

- 检查点日志新增 `Task 5` 记录。

## Verification Commands

完整执行本计划时，至少应保留以下命令输出：

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_config_request test_weight_loader test_model_runner_prefill_chunk_stream test_gpu_worker test_llm_engine_batch
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release -R "config_request|weight_loader|model_runner_prefill_chunk_stream|test_gpu_worker|llm_engine_batch"
$env:UV_OFFLINE='1'
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_llama_toy_integration.py -v -m integration
```

## Self-Review

Spec 覆盖检查：

- `ModelFamily` 配置识别 -> `Task 1`
- `Qwen-only` 到统一模型接口抽象 -> `Task 3`
- `Llama` 权重加载与 fixture -> `Task 2`
- `Llama` runtime 主链路 -> `Task 4`
- CLI / docs / summary 收口 -> `Task 5`

占位词扫描：

- 本计划不包含 `TODO`、`TBD`、`implement later`、`similar to Task N` 等占位表达。

类型一致性检查：

- `ModelFamily`
- `CausalLMModel`
- `DecoderOnlyWeights`
- `QwenModel`
- `LlamaModel`

以上命名在后续任务中保持一致，没有在后面改名成其他未定义类型。
