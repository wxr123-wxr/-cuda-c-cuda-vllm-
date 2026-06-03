# Qwen2.5-0.5B Phase 1 Baseline Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a correctness-first `Qwen2.5-0.5B` single-request FP16 inference baseline inside `mytrue_vllm/` that supports `prefill + multi-step decode + continuous KV cache` and matches HuggingFace reference `argmax next token` outputs.

**Architecture:** Keep the first phase intentionally narrow: Python handles model download, tokenization, and HuggingFace reference generation; the C++/CUDA runtime handles config parsing, safetensors loading, model execution, continuous KV cache, and greedy decoding. The execution chain is `CLI -> LLMEngine -> ModelRunner -> QwenModel -> DecoderLayer -> CUDA kernels`, with `ContinuousKVCache` as the only cache backend in this phase.

**Tech Stack:** C++17, CUDA C++, CMake, cuBLAS, nlohmann/json, Python 3.12 via `uv`, PyTorch + Transformers + HuggingFace Hub for fixtures/reference, `pytest`, `ctest`

---

## Scope Boundary

This plan covers only the first working baseline under `mytrue_vllm/`. It intentionally excludes:

- `Paged KV-Cache`
- `Paged Attention`
- `Continuous Batching`
- `Chunked Prefill`
- `Scheduler / BatchMetadata / GPUWorker`
- multi-request execution
- quantization
- service layer

Those belong in later plans after this baseline is proven correct.

## File Structure

The implementation stays entirely under `mytrue_vllm/`:

- `mytrue_vllm/CMakeLists.txt`
  - standalone build entry for the baseline runtime and C++ tests
- `mytrue_vllm/README.md`
  - local runbook for model download, build, and verification commands
- `mytrue_vllm/scripts/download_qwen_snapshot.py`
  - download a local HuggingFace snapshot for `Qwen2.5-0.5B`
- `mytrue_vllm/scripts/tokenize_qwen.py`
  - convert text prompts into JSON token-id payloads
- `mytrue_vllm/scripts/hf_reference_generate.py`
  - generate reference `argmax next token` steps from HuggingFace
- `mytrue_vllm/scripts/compare_next_token.py`
  - compare runtime step dumps against reference JSON
- `mytrue_vllm/scripts/create_toy_qwen_fixture.py`
  - generate a tiny deterministic safetensors fixture for unit tests
- `mytrue_vllm/include/common/types.h`
  - shared enums and trivial POD types
- `mytrue_vllm/include/common/cuda_utils.h`
  - CUDA error-check wrappers
- `mytrue_vllm/include/model/model_config.h`
  - parsed Qwen config object
- `mytrue_vllm/include/model/safetensors_reader.h`
  - minimal safetensors metadata reader
- `mytrue_vllm/include/model/weight_loader.h`
  - typed Qwen weight containers and loader API
- `mytrue_vllm/include/runtime/tensor.h`
  - `TensorView` and tensor metadata
- `mytrue_vllm/include/runtime/device_buffer.h`
  - owning GPU memory wrapper
- `mytrue_vllm/include/runtime/workspace_manager.h`
  - shared scratch-space allocator
- `mytrue_vllm/include/runtime/gemm_runner.h`
  - cuBLAS GEMM wrapper
- `mytrue_vllm/include/memory/continuous_kv_cache.h`
  - continuous K/V cache API for single-request decode
- `mytrue_vllm/include/engine/request.h`
  - request state for one generation session
- `mytrue_vllm/include/engine/llm_engine.h`
  - full `prefill -> decode loop` driver
- `mytrue_vllm/include/runtime/model_runner.h`
  - one-step execution orchestrator
- `mytrue_vllm/include/model/decoder_layer.h`
  - one Qwen decoder layer
- `mytrue_vllm/include/model/qwen_model.h`
  - whole-model forward
- `mytrue_vllm/src/...`
  - matching C++/CUDA implementations
- `mytrue_vllm/src/kernels/rmsnorm.cu`
  - RMSNorm kernel + launcher
- `mytrue_vllm/src/kernels/rope.cu`
  - RoPE kernel + launcher
- `mytrue_vllm/src/kernels/sampler.cu`
  - greedy sampler kernel + launcher
- `mytrue_vllm/src/kernels/embedding.cu`
  - embedding gather kernel + launcher
- `mytrue_vllm/src/kernels/dense_attention.cu`
  - correctness-first dense attention path for prefill and decode
- `mytrue_vllm/tests/cpp/*.cpp`
  - C++ unit tests registered with `ctest`
- `mytrue_vllm/tests/python/*.py`
  - integration/reference checks driven by `pytest`
- `mytrue_vllm/tests/fixtures/...`
  - prompt files, toy config, and generated toy safetensors fixture

## Build and Test Conventions

- Python commands use `uv run ...`
- Configure with `cmake -S mytrue_vllm -B mytrue_vllm/build`
- Build with `cmake --build mytrue_vllm/build --config Release`
- C++ tests run via `ctest --test-dir mytrue_vllm/build -V`
- Python tests run via `uv run pytest mytrue_vllm/tests/python -v`
- Integration tests requiring the real model read `MYTRUE_VLLM_MODEL_DIR`
- Integration tests locate the runtime binary from `MYTRUE_VLLM_BIN` or default to `mytrue_vllm/build/qwen_infer.exe`

---

### Task 1: Reference Data and Verification Scripts

**Files:**
- Create: `mytrue_vllm/scripts/download_qwen_snapshot.py`
- Create: `mytrue_vllm/scripts/tokenize_qwen.py`
- Create: `mytrue_vllm/scripts/hf_reference_generate.py`
- Create: `mytrue_vllm/scripts/compare_next_token.py`
- Create: `mytrue_vllm/tests/python/test_reference_pipeline.py`
- Create: `mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt`
- Create: `mytrue_vllm/tests/fixtures/prompts/bilingual.txt`

- [ ] **Step 1: Write the failing Python test for the compare script**

```python
# mytrue_vllm/tests/python/test_reference_pipeline.py
import json
import subprocess
from pathlib import Path


def test_compare_script_reports_first_mismatch(tmp_path: Path) -> None:
    expected = {
        "steps": [
            {"step": 0, "argmax_token_id": 101},
            {"step": 1, "argmax_token_id": 202},
        ]
    }
    actual = {
        "steps": [
            {"step": 0, "argmax_token_id": 101},
            {"step": 1, "argmax_token_id": 999},
        ]
    }

    expected_path = tmp_path / "expected.json"
    actual_path = tmp_path / "actual.json"
    expected_path.write_text(json.dumps(expected), encoding="utf-8")
    actual_path.write_text(json.dumps(actual), encoding="utf-8")

    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "mytrue_vllm/scripts/compare_next_token.py",
            "--expected",
            str(expected_path),
            "--actual",
            str(actual_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "step=1 expected=202 actual=999" in result.stdout
```

- [ ] **Step 2: Run the test and verify it fails because the script does not exist yet**

```powershell
uv run pytest mytrue_vllm/tests/python/test_reference_pipeline.py::test_compare_script_reports_first_mismatch -v
```

Expected: FAIL with `can't open file 'mytrue_vllm/scripts/compare_next_token.py'` or equivalent missing-file error.

- [ ] **Step 3: Write the minimal verification and reference scripts**

```python
# mytrue_vllm/scripts/download_qwen_snapshot.py
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        allow_patterns=[
            "*.json",
            "*.model",
            "*.tiktoken",
            "*.safetensors",
            "*.py",
        ],
    )
    print(output_dir)


if __name__ == "__main__":
    main()
```

```python
# mytrue_vllm/scripts/tokenize_qwen.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    payload = {
        "prompt": prompt,
        "token_ids": token_ids,
        "num_prompt_tokens": len(token_ids),
    }
    Path(args.output_json).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

```python
# mytrue_vllm/scripts/hf_reference_generate.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokens-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--eos-token-id", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.tokens_json).read_text(encoding="utf-8"))
    input_ids = torch.tensor([payload["token_ids"]], dtype=torch.long)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.float16,
        device_map="cuda",
        trust_remote_code=True,
    ).eval()

    steps = []
    generated = input_ids
    eos_token_id = args.eos_token_id
    if eos_token_id is None and model.generation_config.eos_token_id is not None:
        eos_token_id = int(model.generation_config.eos_token_id)

    with torch.inference_mode():
        for step_idx in range(args.max_new_tokens):
            logits = model(generated).logits[:, -1, :]
            next_token = int(torch.argmax(logits, dim=-1).item())
            mode = "prefill" if step_idx == 0 else "decode"
            topk = torch.topk(logits, k=5, dim=-1).indices[0].tolist()
            steps.append(
                {
                    "step": step_idx,
                    "mode": mode,
                    "argmax_token_id": next_token,
                    "topk_token_ids": [int(v) for v in topk],
                }
            )
            generated = torch.cat(
                [generated, torch.tensor([[next_token]], device=generated.device)],
                dim=1,
            )
            if eos_token_id is not None and next_token == eos_token_id:
                break

    output = {
        "prompt": payload["prompt"],
        "input_token_ids": payload["token_ids"],
        "steps": steps,
    }
    Path(args.output_json).write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```

```python
# mytrue_vllm/scripts/compare_next_token.py
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", required=True)
    parser.add_argument("--actual", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    actual = json.loads(Path(args.actual).read_text(encoding="utf-8"))

    for exp_step, act_step in zip(expected["steps"], actual["steps"]):
        if exp_step["argmax_token_id"] != act_step["argmax_token_id"]:
            print(
                f"step={exp_step['step']} "
                f"expected={exp_step['argmax_token_id']} "
                f"actual={act_step['argmax_token_id']}"
            )
            raise SystemExit(1)

    if len(expected["steps"]) != len(actual["steps"]):
        print(
            f"length mismatch expected={len(expected['steps'])} "
            f"actual={len(actual['steps'])}"
        )
        raise SystemExit(1)

    print("all argmax tokens match")


if __name__ == "__main__":
    main()
```

```text
# mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt
你好，请用三句话解释 CUDA kernel 是什么。
```

```text
# mytrue_vllm/tests/fixtures/prompts/bilingual.txt
Please summarize the role of KV cache，并解释为什么 decode 会受益。
```

- [ ] **Step 4: Run the Python test and verify it passes**

```powershell
uv run pytest mytrue_vllm/tests/python/test_reference_pipeline.py::test_compare_script_reports_first_mismatch -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/scripts/download_qwen_snapshot.py mytrue_vllm/scripts/tokenize_qwen.py mytrue_vllm/scripts/hf_reference_generate.py mytrue_vllm/scripts/compare_next_token.py mytrue_vllm/tests/python/test_reference_pipeline.py mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt mytrue_vllm/tests/fixtures/prompts/bilingual.txt
git commit -m "feat: add qwen reference and verification scripts"
```

### Task 2: Scaffold the Standalone Build and C++ Test Harness

**Files:**
- Create: `mytrue_vllm/CMakeLists.txt`
- Create: `mytrue_vllm/include/common/types.h`
- Create: `mytrue_vllm/include/common/cuda_utils.h`
- Create: `mytrue_vllm/src/main.cpp`
- Create: `mytrue_vllm/tests/cpp/test_smoke.cpp`

- [ ] **Step 1: Write the failing C++ smoke test**

```cpp
// mytrue_vllm/tests/cpp/test_smoke.cpp
#include <stdexcept>

#include "common/types.h"

int main() {
  if (static_cast<int>(mytrue_vllm::DType::kFloat16) != 0) {
    throw std::runtime_error("unexpected dtype enum value");
  }
  if (static_cast<int>(mytrue_vllm::DeviceType::kCUDA) != 1) {
    throw std::runtime_error("unexpected device enum value");
  }
  return 0;
}
```

- [ ] **Step 2: Run the build/test command and verify it fails because the scaffold does not exist**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_smoke
ctest --test-dir mytrue_vllm/build -R smoke -V
```

Expected: configure or compile failure because `CMakeLists.txt` and headers are missing.

- [ ] **Step 3: Create the minimal build scaffold and test registration**

```cmake
# mytrue_vllm/CMakeLists.txt
cmake_minimum_required(VERSION 3.24)
project(mytrue_vllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

find_package(CUDAToolkit REQUIRED)

add_library(mytrue_vllm_common INTERFACE)
target_include_directories(mytrue_vllm_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(qwen_infer src/main.cpp)
target_link_libraries(qwen_infer PRIVATE mytrue_vllm_common CUDA::cudart)

add_executable(test_smoke tests/cpp/test_smoke.cpp)
target_link_libraries(test_smoke PRIVATE mytrue_vllm_common)
add_test(NAME smoke COMMAND test_smoke)
```

```cpp
// mytrue_vllm/include/common/types.h
#pragma once

#include <cstdint>

namespace mytrue_vllm {

enum class DType : std::int32_t {
  kFloat16 = 0,
  kFloat32 = 1,
  kInt32 = 2,
};

enum class DeviceType : std::int32_t {
  kCPU = 0,
  kCUDA = 1,
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/common/cuda_utils.h
#pragma once

#include <stdexcept>

#include <cuda_runtime.h>

#define MYTRUE_CUDA_CHECK(expr)                                              \
  do {                                                                       \
    cudaError_t status__ = (expr);                                           \
    if (status__ != cudaSuccess) {                                           \
      throw std::runtime_error(cudaGetErrorString(status__));                \
    }                                                                        \
  } while (0)
```

```cpp
// mytrue_vllm/src/main.cpp
#include <iostream>

int main(int argc, char** argv) {
  std::cout << "qwen_infer scaffold ready argc=" << argc << "\n";
  return 0;
}
```

- [ ] **Step 4: Re-run configure/build/test and verify the smoke test passes**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_smoke
ctest --test-dir mytrue_vllm/build -R smoke -V
```

Expected: configure succeeds, `test_smoke` builds, `smoke` passes.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/CMakeLists.txt mytrue_vllm/include/common/types.h mytrue_vllm/include/common/cuda_utils.h mytrue_vllm/src/main.cpp mytrue_vllm/tests/cpp/test_smoke.cpp
git commit -m "feat: scaffold standalone mytrue_vllm build"
```

### Task 3: Add Config Parsing, Request State, and CLI Contracts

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

- [ ] **Step 1: Write the failing config/request test**

```cpp
// mytrue_vllm/tests/cpp/test_config_request.cpp
#include <stdexcept>
#include <string>

#include "engine/request.h"
#include "model/model_config.h"

int main() {
  auto cfg = mytrue_vllm::LoadModelConfig(
      "mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json");
  if (cfg.hidden_size != 16 || cfg.num_attention_heads != 4 ||
      cfg.num_key_value_heads != 2) {
    throw std::runtime_error("model config parsed incorrectly");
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

- [ ] **Step 2: Run the failing test**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_config_request
ctest --test-dir mytrue_vllm/build -R config_request -V
```

Expected: compile failure because headers and sources do not exist yet.

- [ ] **Step 3: Implement config parsing, request state, and a CLI shell**

```json
// mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json
{
  "architectures": ["Qwen2ForCausalLM"],
  "hidden_size": 16,
  "intermediate_size": 32,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 64,
  "max_position_embeddings": 128,
  "rms_norm_eps": 0.000001,
  "rope_theta": 1000000.0
}
```

```cpp
// mytrue_vllm/include/model/model_config.h
#pragma once

#include <cstdint>
#include <string>

namespace mytrue_vllm {

struct ModelConfig {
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

```cpp
// mytrue_vllm/include/engine/request.h
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

enum class FinishReason : std::int32_t {
  kNone = 0,
  kEos = 1,
  kMaxNewTokens = 2,
};

struct Request {
  std::string request_id;
  std::vector<std::int32_t> prompt_token_ids;
  std::vector<std::int32_t> generated_token_ids;
  std::vector<std::int32_t> all_token_ids;
  std::int32_t num_prompt_tokens = 0;
  std::int32_t num_generated_tokens = 0;
  std::int32_t cur_seq_len = 0;
  std::int32_t max_new_tokens = 0;
  bool finished = false;
  FinishReason finish_reason = FinishReason::kNone;

  void AppendGeneratedToken(std::int32_t token_id);
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/engine/llm_engine.h
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model/model_config.h"

namespace mytrue_vllm {

struct GenerationStep {
  std::int32_t step = 0;
  std::string mode;
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
};

struct GenerationConfig {
  std::int32_t max_new_tokens = 0;
  std::int32_t eos_token_id = -1;
};

struct GenerationResult {
  std::vector<std::int32_t> generated_token_ids;
  std::vector<GenerationStep> steps;
};

class LLMEngine {
 public:
  void LoadModel(const std::string& model_dir);
  GenerationResult Generate(
      const std::vector<std::int32_t>& prompt_token_ids,
      const GenerationConfig& cfg);

 private:
  std::string model_dir_;
  ModelConfig model_config_;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/src/engine/request.cpp
#include "engine/request.h"

namespace mytrue_vllm {

void Request::AppendGeneratedToken(std::int32_t token_id) {
  generated_token_ids.push_back(token_id);
  all_token_ids.push_back(token_id);
  ++num_generated_tokens;
  cur_seq_len = static_cast<std::int32_t>(all_token_ids.size());
}

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/src/main.cpp
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#include "engine/llm_engine.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: qwen_infer --model-dir <dir> --tokens-json <path>\n";
    return 1;
  }
  std::cout << "CLI contract wired\n";
  return 0;
}
```

```cmake
# Append to mytrue_vllm/CMakeLists.txt
find_package(nlohmann_json REQUIRED)

target_link_libraries(qwen_infer PRIVATE nlohmann_json::nlohmann_json)

add_executable(
  test_config_request
  tests/cpp/test_config_request.cpp
  src/model/model_config.cpp
  src/engine/request.cpp)
target_link_libraries(test_config_request PRIVATE mytrue_vllm_common nlohmann_json::nlohmann_json)
add_test(NAME config_request COMMAND test_config_request)
```

- [ ] **Step 4: Re-run the config/request test**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_config_request
ctest --test-dir mytrue_vllm/build -R config_request -V
```

Expected: `config_request` passes.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/model/model_config.h mytrue_vllm/src/model/model_config.cpp mytrue_vllm/include/engine/request.h mytrue_vllm/src/engine/request.cpp mytrue_vllm/include/engine/llm_engine.h mytrue_vllm/src/engine/llm_engine.cpp mytrue_vllm/tests/cpp/test_config_request.cpp mytrue_vllm/tests/fixtures/configs/toy_qwen_config.json mytrue_vllm/CMakeLists.txt mytrue_vllm/src/main.cpp
git commit -m "feat: add config parsing and request contracts"
```

### Task 4: Implement a Minimal Safetensors Reader and Typed Weight Loader

**Files:**
- Create: `mytrue_vllm/scripts/create_toy_qwen_fixture.py`
- Create: `mytrue_vllm/include/model/safetensors_reader.h`
- Create: `mytrue_vllm/src/model/safetensors_reader.cpp`
- Create: `mytrue_vllm/include/model/weight_loader.h`
- Create: `mytrue_vllm/src/model/weight_loader.cpp`
- Create: `mytrue_vllm/tests/cpp/test_weight_loader.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: Write the failing weight-loader test**

```cpp
// mytrue_vllm/tests/cpp/test_weight_loader.cpp
#include <stdexcept>

#include "model/weight_loader.h"

int main() {
  auto weights = mytrue_vllm::LoadQwenWeights("mytrue_vllm/tests/fixtures/toy_qwen");
  if (weights.layers.size() != 2) {
    throw std::runtime_error("unexpected layer count");
  }
  if (weights.embed_tokens.shape.at(0) != 64 ||
      weights.layers[0].q_proj.shape.at(0) != 16) {
    throw std::runtime_error("unexpected tensor shape");
  }
  return 0;
}
```

- [ ] **Step 2: Run the test and verify it fails**

```powershell
uv run python mytrue_vllm/scripts/create_toy_qwen_fixture.py --output-dir mytrue_vllm/tests/fixtures/toy_qwen
cmake --build mytrue_vllm/build --config Release --target test_weight_loader
ctest --test-dir mytrue_vllm/build -R weight_loader -V
```

Expected: missing script, missing loader, or compile failure.

- [ ] **Step 3: Implement the toy fixture generator, safetensors reader, and typed loader**

```python
# mytrue_vllm/scripts/create_toy_qwen_fixture.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tensors = {
        "model.embed_tokens.weight": torch.arange(64 * 16, dtype=torch.float16).reshape(64, 16),
        "model.norm.weight": torch.ones(16, dtype=torch.float16),
        "lm_head.weight": torch.arange(64 * 16, dtype=torch.float16).reshape(64, 16),
    }
    for layer_idx in range(2):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = torch.ones(16, dtype=torch.float16)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.ones((16, 16), dtype=torch.float16)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.ones((8, 16), dtype=torch.float16)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.ones((8, 16), dtype=torch.float16)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.ones((16, 16), dtype=torch.float16)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(16, dtype=torch.float16)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = torch.ones((32, 16), dtype=torch.float16)
        tensors[f"{prefix}.mlp.up_proj.weight"] = torch.ones((32, 16), dtype=torch.float16)
        tensors[f"{prefix}.mlp.down_proj.weight"] = torch.ones((16, 32), dtype=torch.float16)

    save_file(tensors, str(output_dir / "model.safetensors"))


if __name__ == "__main__":
    main()
```

```cpp
// mytrue_vllm/include/model/safetensors_reader.h
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mytrue_vllm {

struct TensorDescriptor {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::int64_t data_begin = 0;
  std::int64_t data_end = 0;
};

class SafeTensorsReader {
 public:
  explicit SafeTensorsReader(const std::string& path);
  const TensorDescriptor& Get(const std::string& name) const;
  const std::uint8_t* DataPtr(const TensorDescriptor& desc) const;

 private:
  std::vector<std::uint8_t> bytes_;
  std::unordered_map<std::string, TensorDescriptor> tensors_;
  std::size_t data_offset_ = 0;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/model/weight_loader.h
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mytrue_vllm {

struct HostTensor {
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

struct QwenLayerWeights {
  HostTensor input_norm;
  HostTensor q_proj;
  HostTensor k_proj;
  HostTensor v_proj;
  HostTensor o_proj;
  HostTensor post_attention_norm;
  HostTensor gate_proj;
  HostTensor up_proj;
  HostTensor down_proj;
};

struct QwenWeights {
  HostTensor embed_tokens;
  std::vector<QwenLayerWeights> layers;
  HostTensor final_norm;
  HostTensor lm_head;
};

QwenWeights LoadQwenWeights(const std::string& model_dir);

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/src/model/weight_loader.cpp
#include "model/weight_loader.h"

#include <filesystem>
#include <string>

#include "model/model_config.h"
#include "model/safetensors_reader.h"

namespace fs = std::filesystem;

namespace mytrue_vllm {

namespace {

HostTensor CopyTensor(const SafeTensorsReader& reader, const TensorDescriptor& desc) {
  HostTensor out;
  out.shape = desc.shape;
  const std::uint8_t* src = reader.DataPtr(desc);
  out.bytes.assign(src, src + (desc.data_end - desc.data_begin));
  return out;
}

}  // namespace

QwenWeights LoadQwenWeights(const std::string& model_dir) {
  const ModelConfig cfg = LoadModelConfig((fs::path(model_dir) / "config.json").string());
  SafeTensorsReader reader((fs::path(model_dir) / "model.safetensors").string());

  QwenWeights out;
  out.embed_tokens = CopyTensor(reader, reader.Get("model.embed_tokens.weight"));
  out.final_norm = CopyTensor(reader, reader.Get("model.norm.weight"));
  out.lm_head = CopyTensor(reader, reader.Get("lm_head.weight"));
  out.layers.resize(cfg.num_hidden_layers);

  for (std::int32_t layer_idx = 0; layer_idx < cfg.num_hidden_layers; ++layer_idx) {
    const std::string prefix = "model.layers." + std::to_string(layer_idx);
    auto& layer = out.layers[layer_idx];
    layer.input_norm = CopyTensor(reader, reader.Get(prefix + ".input_layernorm.weight"));
    layer.q_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.q_proj.weight"));
    layer.k_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.k_proj.weight"));
    layer.v_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.v_proj.weight"));
    layer.o_proj = CopyTensor(reader, reader.Get(prefix + ".self_attn.o_proj.weight"));
    layer.post_attention_norm =
        CopyTensor(reader, reader.Get(prefix + ".post_attention_layernorm.weight"));
    layer.gate_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.gate_proj.weight"));
    layer.up_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.up_proj.weight"));
    layer.down_proj = CopyTensor(reader, reader.Get(prefix + ".mlp.down_proj.weight"));
  }
  return out;
}

}  // namespace mytrue_vllm
```

```cmake
# Append to mytrue_vllm/CMakeLists.txt
add_executable(
  test_weight_loader
  tests/cpp/test_weight_loader.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp)
target_link_libraries(test_weight_loader PRIVATE mytrue_vllm_common nlohmann_json::nlohmann_json)
add_test(NAME weight_loader COMMAND test_weight_loader)
```

- [ ] **Step 4: Re-run fixture generation and the weight-loader test**

```powershell
uv run python mytrue_vllm/scripts/create_toy_qwen_fixture.py --output-dir mytrue_vllm/tests/fixtures/toy_qwen
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_weight_loader
ctest --test-dir mytrue_vllm/build -R weight_loader -V
```

Expected: toy fixture is created and `weight_loader` passes.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/scripts/create_toy_qwen_fixture.py mytrue_vllm/include/model/safetensors_reader.h mytrue_vllm/src/model/safetensors_reader.cpp mytrue_vllm/include/model/weight_loader.h mytrue_vllm/src/model/weight_loader.cpp mytrue_vllm/tests/cpp/test_weight_loader.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add minimal safetensors reader and weight loader"
```

### Task 5: Build the Runtime Substrate (Tensor, DeviceBuffer, Workspace, GEMM)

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

- [ ] **Step 1: Write the failing runtime-base test**

```cpp
// mytrue_vllm/tests/cpp/test_runtime_base.cpp
#include <cmath>
#include <stdexcept>
#include <vector>

#include "runtime/device_buffer.h"
#include "runtime/gemm_runner.h"

int main() {
  mytrue_vllm::DeviceBuffer a;
  mytrue_vllm::DeviceBuffer b;
  mytrue_vllm::DeviceBuffer c;

  a.AllocateBytes(4 * sizeof(float));
  b.AllocateBytes(4 * sizeof(float));
  c.AllocateBytes(4 * sizeof(float));

  std::vector<float> host_a{1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> host_b{5.0f, 6.0f, 7.0f, 8.0f};
  a.CopyFromHost(host_a.data(), a.size_bytes());
  b.CopyFromHost(host_b.data(), b.size_bytes());

  mytrue_vllm::GemmRunner gemm;
  gemm.MatMulFp32(
      static_cast<const float*>(a.data()),
      static_cast<const float*>(b.data()),
      static_cast<float*>(c.data()),
      2, 2, 2);

  std::vector<float> host_c(4, 0.0f);
  c.CopyToHost(host_c.data(), c.size_bytes());

  if (std::fabs(host_c[0] - 19.0f) > 1e-4f || std::fabs(host_c[3] - 50.0f) > 1e-4f) {
    throw std::runtime_error("gemm output mismatch");
  }
  return 0;
}
```

- [ ] **Step 2: Run the failing runtime-base test**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_runtime_base
ctest --test-dir mytrue_vllm/build -R runtime_base -V
```

Expected: compile failure because the runtime substrate does not exist.

- [ ] **Step 3: Implement the runtime substrate**

```cpp
// mytrue_vllm/include/runtime/tensor.h
#pragma once

#include <cstdint>
#include <vector>

#include "common/types.h"

namespace mytrue_vllm {

struct TensorView {
  void* data = nullptr;
  DType dtype = DType::kFloat16;
  DeviceType device = DeviceType::kCUDA;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> stride;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/runtime/device_buffer.h
#pragma once

#include <cstddef>

namespace mytrue_vllm {

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer();

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void AllocateBytes(std::size_t bytes);
  void CopyFromHost(const void* src, std::size_t bytes);
  void CopyToHost(void* dst, std::size_t bytes) const;
  void* data();
  const void* data() const;
  std::size_t size_bytes() const;

 private:
  void* ptr_ = nullptr;
  std::size_t size_bytes_ = 0;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/runtime/workspace_manager.h
#pragma once

#include <cstddef>

#include "runtime/device_buffer.h"

namespace mytrue_vllm {

class WorkspaceManager {
 public:
  void* Request(std::size_t bytes);

 private:
  DeviceBuffer buffer_;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/runtime/gemm_runner.h
#pragma once

#include <cublas_v2.h>

namespace mytrue_vllm {

class GemmRunner {
 public:
  GemmRunner();
  ~GemmRunner();

  void MatMulFp32(const float* a, const float* b, float* c, int m, int n, int k);

 private:
  cublasHandle_t handle_{};
};

}  // namespace mytrue_vllm
```

```cmake
# Append to mytrue_vllm/CMakeLists.txt
add_executable(
  test_runtime_base
  tests/cpp/test_runtime_base.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp)
target_link_libraries(test_runtime_base PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME runtime_base COMMAND test_runtime_base)
```

- [ ] **Step 4: Re-run the runtime-base test**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_runtime_base
ctest --test-dir mytrue_vllm/build -R runtime_base -V
```

Expected: `runtime_base` passes.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/runtime/tensor.h mytrue_vllm/include/runtime/device_buffer.h mytrue_vllm/src/runtime/device_buffer.cpp mytrue_vllm/include/runtime/workspace_manager.h mytrue_vllm/src/runtime/workspace_manager.cpp mytrue_vllm/include/runtime/gemm_runner.h mytrue_vllm/src/runtime/gemm_runner.cpp mytrue_vllm/tests/cpp/test_runtime_base.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add runtime substrate for tensors and gemm"
```

### Task 6: Add Primitive CUDA Kernels (Embedding, RMSNorm, RoPE, Sampler)

**Files:**
- Create: `mytrue_vllm/include/kernels/launchers.h`
- Create: `mytrue_vllm/src/kernels/embedding.cu`
- Create: `mytrue_vllm/src/kernels/rmsnorm.cu`
- Create: `mytrue_vllm/src/kernels/rope.cu`
- Create: `mytrue_vllm/src/kernels/sampler.cu`
- Create: `mytrue_vllm/tests/cpp/test_kernel_primitives.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [ ] **Step 1: Write the failing primitive-kernel test**

```cpp
// mytrue_vllm/tests/cpp/test_kernel_primitives.cpp
#include <stdexcept>
#include <vector>

#include "kernels/launchers.h"
#include "runtime/device_buffer.h"

int main() {
  std::vector<float> logits{1.0f, 4.0f, 2.0f, 3.0f};
  mytrue_vllm::DeviceBuffer d_logits;
  d_logits.AllocateBytes(logits.size() * sizeof(float));
  d_logits.CopyFromHost(logits.data(), logits.size() * sizeof(float));

  int token = mytrue_vllm::LaunchGreedySampleForTest(
      static_cast<const float*>(d_logits.data()), 4);
  if (token != 1) {
    throw std::runtime_error("greedy sampler mismatch");
  }
  return 0;
}
```

- [ ] **Step 2: Run the failing primitive-kernel test**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_kernel_primitives
ctest --test-dir mytrue_vllm/build -R kernel_primitives -V
```

Expected: compile failure because launcher declarations and kernels do not exist.

- [ ] **Step 3: Implement the primitive launchers and kernels**

```cpp
// mytrue_vllm/include/kernels/launchers.h
#pragma once

#include <cstdint>

#include "runtime/tensor.h"

namespace mytrue_vllm {

void LaunchEmbeddingGather(
    const TensorView& embedding_table,
    const std::int32_t* token_ids,
    std::int32_t num_tokens,
    TensorView output);

void LaunchRmsNorm(const TensorView& input, const TensorView& weight, float eps, TensorView output);
void LaunchRoPE(TensorView q, TensorView k, const std::int32_t* positions, float rope_theta);
int LaunchGreedySampleForTest(const float* logits, std::int32_t vocab_size);

}  // namespace mytrue_vllm
```

```cuda
// mytrue_vllm/src/kernels/sampler.cu
#include "kernels/launchers.h"

#include <vector>

#include "common/cuda_utils.h"

namespace mytrue_vllm {

__global__ void GreedyArgmaxKernel(const float* logits, int vocab_size, int* out) {
  int best_idx = 0;
  float best_val = logits[0];
  for (int i = 1; i < vocab_size; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_idx = i;
    }
  }
  out[0] = best_idx;
}

int LaunchGreedySampleForTest(const float* logits, std::int32_t vocab_size) {
  int* d_out = nullptr;
  MYTRUE_CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
  GreedyArgmaxKernel<<<1, 1>>>(logits, vocab_size, d_out);
  MYTRUE_CUDA_CHECK(cudaDeviceSynchronize());
  int out = -1;
  MYTRUE_CUDA_CHECK(cudaMemcpy(&out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
  MYTRUE_CUDA_CHECK(cudaFree(d_out));
  return out;
}

}  // namespace mytrue_vllm
```

```cmake
# Append to mytrue_vllm/CMakeLists.txt
add_executable(
  test_kernel_primitives
  tests/cpp/test_kernel_primitives.cpp
  src/runtime/device_buffer.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/sampler.cu)
target_link_libraries(test_kernel_primitives PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME kernel_primitives COMMAND test_kernel_primitives)
```

- [ ] **Step 4: Re-run the primitive-kernel test**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_kernel_primitives
ctest --test-dir mytrue_vllm/build -R kernel_primitives -V
```

Expected: `kernel_primitives` passes.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/kernels/launchers.h mytrue_vllm/src/kernels/embedding.cu mytrue_vllm/src/kernels/rmsnorm.cu mytrue_vllm/src/kernels/rope.cu mytrue_vllm/src/kernels/sampler.cu mytrue_vllm/tests/cpp/test_kernel_primitives.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add primitive cuda kernels"
```

### Task 7: Implement the Qwen Prefill Path and First-Token Check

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

- [ ] **Step 1: Write the failing first-token integration test**

```python
# mytrue_vllm/tests/python/test_prefill_first_token.py
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_prefill_first_token_matches_reference(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/qwen_infer.exe")
    tokens_json = tmp_path / "tokens.json"
    ref_json = tmp_path / "reference.json"
    actual_json = tmp_path / "actual.json"

    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir", model_dir,
            "--prompt-file", "mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt",
            "--output-json", str(tokens_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/hf_reference_generate.py",
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--output-json", str(ref_json),
            "--max-new-tokens", "1",
        ],
        check=True,
    )
    subprocess.run(
        [
            bin_path,
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--max-new-tokens", "1",
            "--dump-steps-json", str(actual_json),
        ],
        check=True,
    )

    reference = json.loads(ref_json.read_text(encoding="utf-8"))
    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    assert reference["steps"][0]["argmax_token_id"] == actual["steps"][0]["argmax_token_id"]
```

- [ ] **Step 2: Run the integration test and verify it fails**

```powershell
uv run pytest mytrue_vllm/tests/python/test_prefill_first_token.py::test_prefill_first_token_matches_reference -v -m integration
```

Expected: SKIP without `MYTRUE_VLLM_MODEL_DIR`, or FAIL after the env var is set because the runtime does not implement prefill yet.

- [ ] **Step 3: Implement `DecoderLayer`, `QwenModel`, `ModelRunner`, and dense attention for prefill**

```cpp
// mytrue_vllm/include/runtime/model_runner.h
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/request.h"

namespace mytrue_vllm {

enum class StepMode : std::int32_t {
  kPrefill = 0,
  kDecode = 1,
};

struct ModelStepOutput {
  std::int32_t next_token_id = -1;
  std::int32_t processed_tokens = 0;
};

class ModelRunner {
 public:
  void Load(const std::string& model_dir);
  ModelStepOutput RunPrefill(const std::vector<std::int32_t>& prompt_token_ids);
};

}  // namespace mytrue_vllm
```

```cpp
// update mytrue_vllm/include/kernels/launchers.h
void LaunchDenseAttentionPrefill(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView out);
```

```cpp
// mytrue_vllm/include/model/decoder_layer.h
#pragma once

#include "model/weight_loader.h"
#include "runtime/tensor.h"

namespace mytrue_vllm {

class DecoderLayer {
 public:
  explicit DecoderLayer(const QwenLayerWeights* weights) : weights_(weights) {}
  TensorView ForwardPrefill(const TensorView& hidden_states);

 private:
  const QwenLayerWeights* weights_ = nullptr;
};

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/include/model/qwen_model.h
#pragma once

#include <memory>
#include <vector>

#include "model/model_config.h"
#include "model/weight_loader.h"

namespace mytrue_vllm {

class QwenModel {
 public:
  void Load(const ModelConfig& cfg, QwenWeights weights);
  std::int32_t ForwardPrefillArgmax(const std::vector<std::int32_t>& prompt_token_ids);

 private:
  ModelConfig cfg_;
  QwenWeights weights_;
};

}  // namespace mytrue_vllm
```

```cuda
// mytrue_vllm/src/kernels/dense_attention.cu
#include <cuda_fp16.h>
#include <math.h>

#include "kernels/launchers.h"

namespace mytrue_vllm {

__global__ void DenseAttentionPrefillKernel(
    const half* q,
    const half* k,
    const half* v,
    half* out,
    int num_tokens,
    int num_heads,
    int head_dim) {
  const int token_idx = blockIdx.x;
  const int head_idx = threadIdx.x;
  if (token_idx >= num_tokens || head_idx >= num_heads) {
    return;
  }

  for (int dim = 0; dim < head_dim; ++dim) {
    float weighted = 0.0f;
    float denom = 0.0f;
    for (int kv_idx = 0; kv_idx <= token_idx; ++kv_idx) {
      float score = 0.0f;
      for (int inner = 0; inner < head_dim; ++inner) {
        const int q_offset = (token_idx * num_heads + head_idx) * head_dim + inner;
        const int k_offset = (kv_idx * num_heads + head_idx) * head_dim + inner;
        score += __half2float(q[q_offset]) * __half2float(k[k_offset]);
      }
      score /= sqrtf(static_cast<float>(head_dim));
      const float weight = expf(score);
      const int v_offset = (kv_idx * num_heads + head_idx) * head_dim + dim;
      weighted += weight * __half2float(v[v_offset]);
      denom += weight;
    }
    const int out_offset = (token_idx * num_heads + head_idx) * head_dim + dim;
    out[out_offset] = __float2half(weighted / denom);
  }
}

void LaunchDenseAttentionPrefill(
    const TensorView& q,
    const TensorView& k,
    const TensorView& v,
    TensorView out) {
  const int num_tokens = static_cast<int>(q.shape.at(0));
  const int num_heads = static_cast<int>(q.shape.at(1));
  const int head_dim = static_cast<int>(q.shape.at(2));
  DenseAttentionPrefillKernel<<<num_tokens, num_heads>>>(
      static_cast<const half*>(q.data),
      static_cast<const half*>(k.data),
      static_cast<const half*>(v.data),
      static_cast<half*>(out.data),
      num_tokens,
      num_heads,
      head_dim);
}

}  // namespace mytrue_vllm
```

```cpp
// mytrue_vllm/src/main.cpp
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "engine/llm_engine.h"

namespace {

std::unordered_map<std::string, std::string> ParseFlags(int argc, char** argv) {
  std::unordered_map<std::string, std::string> out;
  for (int i = 1; i + 1 < argc; i += 2) {
    out.emplace(argv[i], argv[i + 1]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const auto flags = ParseFlags(argc, argv);
  if (flags.find("--model-dir") == flags.end() ||
      flags.find("--tokens-json") == flags.end() ||
      flags.find("--max-new-tokens") == flags.end() ||
      flags.find("--dump-steps-json") == flags.end()) {
    std::cerr << "usage: qwen_infer --model-dir <dir> --tokens-json <json> "
                 "--max-new-tokens <n> --dump-steps-json <path>\n";
    return 1;
  }

  std::ifstream ifs(flags.at("--tokens-json"));
  const auto payload = nlohmann::json::parse(ifs);
  std::vector<std::int32_t> prompt_token_ids =
      payload.at("token_ids").get<std::vector<std::int32_t>>();

  mytrue_vllm::LLMEngine engine;
  engine.LoadModel(flags.at("--model-dir"));

  mytrue_vllm::GenerationConfig cfg;
  cfg.max_new_tokens = std::stoi(flags.at("--max-new-tokens"));
  const auto result = engine.Generate(prompt_token_ids, cfg);

  nlohmann::json out;
  out["steps"] = nlohmann::json::array();
  for (const auto& step : result.steps) {
    out["steps"].push_back({
        {"step", step.step},
        {"mode", step.mode},
        {"argmax_token_id", step.argmax_token_id},
        {"processed_tokens", step.processed_tokens},
    });
  }

  std::ofstream ofs(flags.at("--dump-steps-json"));
  ofs << out.dump(2);
  return 0;
}
```

- [ ] **Step 4: Run the first-token integration test after setting the model path**

```powershell
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python/test_prefill_first_token.py::test_prefill_first_token_matches_reference -v -m integration
```

Expected: PASS once the real model is downloaded and the prefill path is implemented.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/src/kernels/dense_attention.cu mytrue_vllm/tests/python/test_prefill_first_token.py mytrue_vllm/src/main.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add qwen prefill path and first-token check"
```

### Task 8: Add Continuous KV Cache and One-Step Decode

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

- [ ] **Step 1: Write the failing KV-cache and decode-step tests**

```cpp
// mytrue_vllm/tests/cpp/test_continuous_kv_cache.cpp
#include <stdexcept>

#include "memory/continuous_kv_cache.h"
#include "model/model_config.h"

int main() {
  mytrue_vllm::ModelConfig cfg;
  cfg.num_hidden_layers = 2;
  cfg.num_key_value_heads = 2;
  cfg.hidden_size = 16;
  mytrue_vllm::ContinuousKVCache cache;
  cache.Allocate(cfg, 32);
  if (cache.num_layers() != 2) {
    throw std::runtime_error("kv cache layer allocation failed");
  }
  return 0;
}
```

```python
# mytrue_vllm/tests/python/test_decode_step.py
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.integration
def test_second_token_matches_reference(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/qwen_infer.exe")
    tokens_json = tmp_path / "tokens.json"
    ref_json = tmp_path / "reference.json"
    actual_json = tmp_path / "actual.json"

    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir", model_dir,
            "--prompt-file", "mytrue_vllm/tests/fixtures/prompts/bilingual.txt",
            "--output-json", str(tokens_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/hf_reference_generate.py",
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--output-json", str(ref_json),
            "--max-new-tokens", "2",
        ],
        check=True,
    )
    subprocess.run(
        [
            bin_path,
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--max-new-tokens", "2",
            "--dump-steps-json", str(actual_json),
        ],
        check=True,
    )

    reference = json.loads(ref_json.read_text(encoding="utf-8"))
    actual = json.loads(actual_json.read_text(encoding="utf-8"))
    assert reference["steps"][1]["argmax_token_id"] == actual["steps"][1]["argmax_token_id"]
```

- [ ] **Step 2: Run the failing tests**

```powershell
cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V
uv run pytest mytrue_vllm/tests/python/test_decode_step.py::test_second_token_matches_reference -v -m integration
```

Expected: compile failure for the C++ test or integration mismatch on step 1.

- [ ] **Step 3: Implement `ContinuousKVCache` and split prefill/decode paths**

```cpp
// mytrue_vllm/include/memory/continuous_kv_cache.h
#pragma once

#include <cstdint>
#include <vector>

#include "model/model_config.h"
#include "runtime/device_buffer.h"

namespace mytrue_vllm {

struct LayerKVCache {
  DeviceBuffer key;
  DeviceBuffer value;
};

class ContinuousKVCache {
 public:
  void Allocate(const ModelConfig& cfg, std::int32_t max_seq_len);
  LayerKVCache& Layer(std::int32_t layer_idx);
  std::int32_t num_layers() const;
  void Reset();

 private:
  std::vector<LayerKVCache> layers_;
  std::int32_t max_seq_len_ = 0;
};

}  // namespace mytrue_vllm
```

```cpp
// update mytrue_vllm/include/runtime/model_runner.h
class ModelRunner {
 public:
  void Load(const std::string& model_dir);
  ModelStepOutput RunPrefill(const std::vector<std::int32_t>& prompt_token_ids);
  ModelStepOutput RunDecodeStep(std::int32_t token_id, std::int32_t position);

 private:
  ContinuousKVCache kv_cache_;
};
```

```cpp
// update mytrue_vllm/include/model/decoder_layer.h
TensorView ForwardDecode(
    const TensorView& hidden_states,
    std::int32_t layer_idx,
    ContinuousKVCache& kv_cache,
    std::int32_t position);
```

- [ ] **Step 4: Re-run the KV-cache and second-token tests**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release --target test_continuous_kv_cache
ctest --test-dir mytrue_vllm/build -R continuous_kv_cache -V
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python/test_decode_step.py::test_second_token_matches_reference -v -m integration
```

Expected: both the unit test and the second-token integration test pass.

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/include/memory/continuous_kv_cache.h mytrue_vllm/src/memory/continuous_kv_cache.cpp mytrue_vllm/tests/cpp/test_continuous_kv_cache.cpp mytrue_vllm/tests/python/test_decode_step.py mytrue_vllm/include/runtime/model_runner.h mytrue_vllm/src/runtime/model_runner.cpp mytrue_vllm/include/model/decoder_layer.h mytrue_vllm/src/model/decoder_layer.cpp mytrue_vllm/include/model/qwen_model.h mytrue_vllm/src/model/qwen_model.cpp mytrue_vllm/CMakeLists.txt
git commit -m "feat: add continuous kv cache and decode step"
```

### Task 9: Finish the Multi-Step Generate Loop and End-to-End Verification

**Files:**
- Create: `mytrue_vllm/tests/python/test_qwen_generate_integration.py`
- Create: `mytrue_vllm/tests/fixtures/prompts/math.txt`
- Create: `mytrue_vllm/tests/fixtures/prompts/edge.txt`
- Create: `mytrue_vllm/README.md`
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`

- [ ] **Step 1: Write the failing end-to-end integration test**

```python
# mytrue_vllm/tests/python/test_qwen_generate_integration.py
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


PROMPTS = [
    "mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt",
    "mytrue_vllm/tests/fixtures/prompts/bilingual.txt",
    "mytrue_vllm/tests/fixtures/prompts/math.txt",
]


@pytest.mark.integration
@pytest.mark.parametrize("prompt_file", PROMPTS)
def test_multistep_argmax_matches_reference(tmp_path: Path, prompt_file: str) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/qwen_infer.exe")
    tokens_json = tmp_path / "tokens.json"
    ref_json = tmp_path / "reference.json"
    actual_json = tmp_path / "actual.json"

    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/tokenize_qwen.py",
            "--model-dir", model_dir,
            "--prompt-file", prompt_file,
            "--output-json", str(tokens_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv", "run", "python", "mytrue_vllm/scripts/hf_reference_generate.py",
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--output-json", str(ref_json),
            "--max-new-tokens", "4",
        ],
        check=True,
    )
    subprocess.run(
        [
            bin_path,
            "--model-dir", model_dir,
            "--tokens-json", str(tokens_json),
            "--max-new-tokens", "4",
            "--dump-steps-json", str(actual_json),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "mytrue_vllm/scripts/compare_next_token.py",
            "--expected",
            str(ref_json),
            "--actual",
            str(actual_json),
        ],
        check=True,
    )
```

- [ ] **Step 2: Run the failing end-to-end test**

```powershell
uv run pytest mytrue_vllm/tests/python/test_qwen_generate_integration.py -v -m integration
```

Expected: FAIL because the engine does not yet produce a complete multi-step dump or stop correctly.

- [ ] **Step 3: Implement the final generate loop, step dump, and local runbook**

```cpp
// update mytrue_vllm/include/engine/llm_engine.h
struct GenerationStep {
  std::int32_t step = 0;
  std::string mode;
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
};

struct GenerationResult {
  std::vector<std::int32_t> generated_token_ids;
  std::vector<GenerationStep> steps;
};

class LLMEngine {
 public:
  void LoadModel(const std::string& model_dir);
  GenerationResult Generate(
      const std::vector<std::int32_t>& prompt_token_ids,
      const GenerationConfig& cfg);

 private:
  ModelRunner runner_;
};
```

```cpp
// update mytrue_vllm/src/engine/llm_engine.cpp
#include "engine/llm_engine.h"

namespace mytrue_vllm {

GenerationResult LLMEngine::Generate(
    const std::vector<std::int32_t>& prompt_token_ids,
    const GenerationConfig& cfg) {
  Request req;
  req.request_id = "req-0";
  req.prompt_token_ids = prompt_token_ids;
  req.all_token_ids = prompt_token_ids;
  req.num_prompt_tokens = static_cast<std::int32_t>(prompt_token_ids.size());
  req.cur_seq_len = req.num_prompt_tokens;
  req.max_new_tokens = cfg.max_new_tokens;

  GenerationResult out;

  const ModelStepOutput prefill = runner_.RunPrefill(prompt_token_ids);
  req.AppendGeneratedToken(prefill.next_token_id);
  out.generated_token_ids.push_back(prefill.next_token_id);
  out.steps.push_back({0, "prefill", prefill.next_token_id, prefill.processed_tokens});

  while (!req.finished && req.num_generated_tokens < cfg.max_new_tokens) {
    if (cfg.eos_token_id >= 0 && req.generated_token_ids.back() == cfg.eos_token_id) {
      req.finished = true;
      req.finish_reason = FinishReason::kEos;
      break;
    }

    const ModelStepOutput decode = runner_.RunDecodeStep(
        req.generated_token_ids.back(),
        req.cur_seq_len - 1);
    req.AppendGeneratedToken(decode.next_token_id);
    out.generated_token_ids.push_back(decode.next_token_id);
    out.steps.push_back(
        {static_cast<std::int32_t>(out.steps.size()), "decode", decode.next_token_id, decode.processed_tokens});

    if (cfg.eos_token_id >= 0 && decode.next_token_id == cfg.eos_token_id) {
      req.finished = true;
      req.finish_reason = FinishReason::kEos;
    } else if (req.num_generated_tokens >= cfg.max_new_tokens) {
      req.finished = true;
      req.finish_reason = FinishReason::kMaxNewTokens;
    }
  }

  return out;
}

}  // namespace mytrue_vllm
```

```text
# mytrue_vllm/tests/fixtures/prompts/math.txt
请一步一步解释 12 * 13 等于多少。
```

```text
# mytrue_vllm/tests/fixtures/prompts/edge.txt
Repeat the word cache exactly three times.
```

````markdown
# mytrue_vllm/README.md
# mytrue_vllm

## 1. Download the model

```powershell
uv run python mytrue_vllm/scripts/download_qwen_snapshot.py --output-dir E:\models\Qwen2.5-0.5B-Instruct
```

## 2. Configure and build

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release
```

## 3. Run tokenization and HuggingFace reference

```powershell
uv run python mytrue_vllm/scripts/tokenize_qwen.py --model-dir E:\models\Qwen2.5-0.5B-Instruct --prompt-file mytrue_vllm/tests/fixtures/prompts/hello_cuda.txt --output-json mytrue_vllm/tmp_tokens.json
uv run python mytrue_vllm/scripts/hf_reference_generate.py --model-dir E:\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --output-json mytrue_vllm/tmp_reference.json --max-new-tokens 4
```

## 4. Run the C++/CUDA runtime

```powershell
mytrue_vllm/build/qwen_infer.exe --model-dir E:\models\Qwen2.5-0.5B-Instruct --tokens-json mytrue_vllm/tmp_tokens.json --max-new-tokens 4 --dump-steps-json mytrue_vllm/tmp_actual.json
uv run python mytrue_vllm/scripts/compare_next_token.py --expected mytrue_vllm/tmp_reference.json --actual mytrue_vllm/tmp_actual.json
```
````

- [ ] **Step 4: Run the end-to-end integration test and the full local test suite**

```powershell
cmake -S mytrue_vllm -B mytrue_vllm/build
cmake --build mytrue_vllm/build --config Release
ctest --test-dir mytrue_vllm/build -V
$env:MYTRUE_VLLM_MODEL_DIR="E:\models\Qwen2.5-0.5B-Instruct"
uv run pytest mytrue_vllm/tests/python -v -m "not integration"
uv run pytest mytrue_vllm/tests/python/test_qwen_generate_integration.py -v -m integration
```

Expected:

- all C++ tests pass
- non-integration Python tests pass
- integration prompts all pass `compare_next_token.py`

- [ ] **Step 5: Commit**

```powershell
git add mytrue_vllm/tests/python/test_qwen_generate_integration.py mytrue_vllm/tests/fixtures/prompts/math.txt mytrue_vllm/tests/fixtures/prompts/edge.txt mytrue_vllm/README.md mytrue_vllm/include/engine/llm_engine.h mytrue_vllm/src/engine/llm_engine.cpp mytrue_vllm/src/main.cpp
git commit -m "feat: finish qwen phase1 generate loop"
```

## Self-Review

### Spec Coverage

- Model asset flow: covered by Task 1 and Task 9
- `Qwen2.5-0.5B` config and direct safetensors loading: covered by Task 3 and Task 4
- runtime substrate (`Tensor / DeviceBuffer / Workspace / GEMM`): covered by Task 5
- primitive kernels (`embedding / RMSNorm / RoPE / sampler`): covered by Task 6
- prefill-first baseline: covered by Task 7
- continuous KV cache and single-token decode: covered by Task 8
- full single-request multi-step generation with `argmax next token` verification: covered by Task 9

### Placeholder Scan

- No `TODO`, `TBD`, `implement later`, or `similar to Task N` markers remain.
- Every task lists exact paths, concrete commands, and explicit expected outcomes.

### Type Consistency

- `ModelConfig`, `Request`, `GenerationConfig`, `ModelRunner`, `ContinuousKVCache`, and `ModelStepOutput` names are consistent across tasks.
- `qwen_infer` is the only CLI binary name used throughout the plan.
- `MYTRUE_VLLM_MODEL_DIR` and `MYTRUE_VLLM_BIN` are the only environment variable names used in integration tests.
