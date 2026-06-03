# Phase 4B Predicted Decode Metadata Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现单 token decode 的 host 侧 reservation / prediction，把 `BatchMetadata -> execution` 真正接通，并把 prediction vs actual 的对照信息接入 batch trace / debug 输出。

**Architecture:** 先在 `PagedKVCache` 上增加纯 host 侧的只读预测接口，再引入 `PredictedDecodeBatchMetadata` 承接 iteration 级 decode metadata；随后让 `LLMEngine` 在每轮 iteration 开始时构造 predicted metadata 并传给 `ModelRunner / QwenModel`，执行后回收 actual metadata，最后把 prediction vs actual 写入 trace JSON。

**Tech Stack:** C++17、CUDA C++、CMake、pytest、ctest、Python 3.12（通过 `uv`）

---

## 文件结构

### 新增文件

- `mytrue_vllm/include/runtime/predicted_decode_metadata.h`
  - 定义 `PredictedDecodeEntry`、`PredictedDecodeBatchMetadata` 和相关 helper
- `mytrue_vllm/src/runtime/predicted_decode_metadata.cpp`
  - 实现从 `BatchMetadata + PagedKVCache prediction` 构造 predicted decode metadata 的逻辑
- `mytrue_vllm/tests/cpp/test_predicted_decode_metadata.cpp`
  - 覆盖 host 侧预测、跨 block boundary 预测、prediction flatten/view helper
- `mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py`
  - 只验证 trace/debug 输出里的 prediction vs actual 对照，不依赖 HF reference
- `../summaries/2026-04-24-phase4b-summary.zh-CN.md`
  - 记录本阶段结果与验证证据

### 修改文件

- `mytrue_vllm/include/memory/paged_kv_cache.h`
  - 暴露 `PredictedAppendResult` 和 `PredictAppendTokenSlot(...)`
- `mytrue_vllm/src/memory/paged_kv_cache.cpp`
  - 实现只读预测逻辑，严格复用当前 `AppendTokenSlot(...)` 的 block 增长语义
- `mytrue_vllm/include/runtime/attention_metadata.h`
  - 增加基于 block table 直接构造 `OwnedDecodeAttentionMetadata` 的 helper
- `mytrue_vllm/include/runtime/model_runner.h`
- `mytrue_vllm/src/runtime/model_runner.cpp`
  - 新增接收 predicted `DecodeAttentionMetadata` 的 decode 执行接口
- `mytrue_vllm/include/model/qwen_model.h`
- `mytrue_vllm/src/model/qwen_model.cpp`
  - decode 路径直接消费 predicted metadata，并把 actual metadata 写回 `ModelStepOutput`
- `mytrue_vllm/include/engine/llm_engine.h`
- `mytrue_vllm/src/engine/llm_engine.cpp`
  - 构造 `PredictedDecodeBatchMetadata`，写入 `BatchIterationTrace::decode_metadata_traces`
- `mytrue_vllm/src/main.cpp`
  - 扩展 batch JSON 输出，序列化 prediction vs actual 字段
- `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`
  - 回归 `BatchMetadata` 与 predicted metadata 的衔接
- `mytrue_vllm/tests/python/test_paged_block_boundary_integration.py`
  - 增加对 block boundary trace 的断言
- `mytrue_vllm/tests/python/test_request_block_reuse_integration.py`
  - 增加对 `prediction_matches_actual` 的断言
- `mytrue_vllm/README.md`
  - 更新 trace 输出说明与阶段边界
- `mytrue_vllm/CMakeLists.txt`
  - 注册新的 C++ 测试目标与 runtime 源文件

> 备注：当前工作区不是 git 仓库，因此本计划不包含 commit 步骤。

## Task 1：先把 `PagedKVCache` 的只读预测能力锁成单测

**Files:**
- Modify: `mytrue_vllm/include/memory/paged_kv_cache.h`
- Modify: `mytrue_vllm/src/memory/paged_kv_cache.cpp`
- Create: `mytrue_vllm/tests/cpp/test_predicted_decode_metadata.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [x] **Step 1: 先写 host 侧 prediction 的失败单测**

```cpp
#include <stdexcept>
#include <vector>

#include "memory/paged_kv_cache.h"
#include "model/model_config.h"

namespace {

mytrue_vllm::ModelConfig MakeTestConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.hidden_size = 16;
  return cfg;
}

}  // namespace

int main() {
  {
    mytrue_vllm::PagedKVCache cache;
    cache.Allocate(MakeTestConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 3; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    const auto prediction = cache.PredictAppendTokenSlot(sequence_id);
    if (prediction.query_position != 3 || prediction.kv_seq_len != 4) {
      throw std::runtime_error("prediction should advance query position and kv seq len by one");
    }
    if (prediction.reservation_added_block) {
      throw std::runtime_error("prediction should not grow block table before block boundary");
    }
    if (prediction.current_block_table != prediction.predicted_block_table) {
      throw std::runtime_error("non-boundary prediction should preserve block table");
    }
    if (cache.SequenceSeqLen(sequence_id) != 3 || cache.free_block_count() != 3) {
      throw std::runtime_error("prediction must be read-only");
    }
  }

  {
    mytrue_vllm::PagedKVCache cache;
    cache.Allocate(MakeTestConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 4; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    const auto prediction = cache.PredictAppendTokenSlot(sequence_id);
    if (!prediction.reservation_added_block) {
      throw std::runtime_error("prediction should reserve a new block on boundary");
    }
    if (prediction.query_position != 4 || prediction.kv_seq_len != 5) {
      throw std::runtime_error("boundary prediction should describe the next decode token");
    }
    if (prediction.predicted_block_table.size() != prediction.current_block_table.size() + 1) {
      throw std::runtime_error("boundary prediction should append one physical block");
    }
    const auto actual_slot = cache.AppendTokenSlot(sequence_id);
    if (actual_slot.physical_block_idx != prediction.predicted_block_table.back()) {
      throw std::runtime_error("prediction should match the next allocated physical block");
    }
  }

  return 0;
}
```

- [x] **Step 2: 注册测试并确认当前为红灯**

```cmake
add_executable(
  test_predicted_decode_metadata
  tests/cpp/test_predicted_decode_metadata.cpp
  src/memory/paged_kv_cache.cpp)
target_link_libraries(test_predicted_decode_metadata PRIVATE mytrue_vllm_common)
add_test(NAME predicted_decode_metadata COMMAND test_predicted_decode_metadata)
set_tests_properties(predicted_decode_metadata PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
```

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_predicted_decode_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R predicted_decode_metadata -V -C Release
```

Expected:

- build 失败，提示 `PagedKVCache` 还没有 `PredictAppendTokenSlot(...)`
- 或测试编译失败，提示 `PredictedAppendResult` 未定义

- [x] **Step 3: 实现 `PredictedAppendResult` 与只读预测接口**

```cpp
struct PredictedAppendResult {
  std::vector<std::int32_t> current_block_table;
  std::vector<std::int32_t> predicted_block_table;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  bool reservation_added_block = false;
};

class PagedKVCache : public KVCacheBackend {
 public:
  PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id) const;
  PredictedAppendResult PredictAppendTokenSlot() const;
  // ...
};
```

```cpp
mytrue_vllm::PredictedAppendResult PagedKVCache::PredictAppendTokenSlot(
    std::int32_t sequence_id) const {
  const auto& state = GetSequenceState(sequence_id);
  if (state.seq_len < 0 || state.seq_len >= max_seq_len_) {
    throw std::runtime_error("paged kv cache sequence length out of range");
  }

  PredictedAppendResult out;
  out.current_block_table = state.logical_to_physical_block;
  out.predicted_block_table = out.current_block_table;
  out.query_position = state.seq_len;
  out.kv_seq_len = state.seq_len + 1;

  const std::int32_t next_logical_block_idx = state.seq_len / block_tokens_;
  if (next_logical_block_idx ==
      static_cast<std::int32_t>(out.predicted_block_table.size())) {
    if (free_physical_blocks_.empty()) {
      throw std::runtime_error("paged kv cache ran out of physical blocks");
    }
    out.predicted_block_table.push_back(free_physical_blocks_.back());
    out.reservation_added_block = true;
  }

  return out;
}

mytrue_vllm::PredictedAppendResult PagedKVCache::PredictAppendTokenSlot() const {
  return PredictAppendTokenSlot(default_sequence_id_);
}
```

- [x] **Step 4: 跑 prediction 单测并连带 block boundary 回归**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_predicted_decode_metadata test_block_table_boundary
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R "predicted_decode_metadata|block_table_boundary" -V -C Release
```

Expected:

- `predicted_decode_metadata` 通过
- `block_table_boundary` 继续通过

## Task 2：把 predicted metadata 做成独立 runtime 模块，并接到 decode 执行接口

**Files:**
- Create: `mytrue_vllm/include/runtime/predicted_decode_metadata.h`
- Create: `mytrue_vllm/src/runtime/predicted_decode_metadata.cpp`
- Modify: `mytrue_vllm/include/runtime/attention_metadata.h`
- Modify: `mytrue_vllm/include/runtime/model_runner.h`
- Modify: `mytrue_vllm/src/runtime/model_runner.cpp`
- Modify: `mytrue_vllm/include/model/qwen_model.h`
- Modify: `mytrue_vllm/src/model/qwen_model.cpp`
- Modify: `mytrue_vllm/tests/cpp/test_batch_metadata.cpp`
- Modify: `mytrue_vllm/CMakeLists.txt`

- [x] **Step 1: 先写 predicted metadata flatten / view 的失败单测**

```cpp
{
  PagedKVCache cache;
  cache.Allocate(MakeModelConfig(), 16, 4);
  const std::int32_t sequence_id = cache.CreateSequence();
  for (std::int32_t idx = 0; idx < 4; ++idx) {
    cache.AppendTokenSlot(sequence_id);
  }

  RequestState decode_state =
      MakeRequestState("decode-boundary", 3, 2, 0, 0, sequence_id);
  decode_state.scheduler_state = SchedulerState::kReadyDecode;
  decode_state.request.generated_token_ids.push_back(42);
  decode_state.request.cur_seq_len = 4;

  IterationPlan plan;
  plan.decode_request_ids = {"decode-boundary"};
  plan.total_token_count = 1;

  BatchMetadata batch_metadata;
  batch_metadata.Build(plan, {&decode_state}, BuildBlockTables(cache, {sequence_id}));

  mytrue_vllm::PredictedDecodeBatchMetadata predicted_metadata;
  predicted_metadata.Build(
      batch_metadata,
      {{sequence_id, cache.PredictAppendTokenSlot(sequence_id)}});

  const auto attention_view =
      mytrue_vllm::MakePredictedDecodeAttentionMetadata(predicted_metadata, 0);
  if (attention_view.query_position != 4 || attention_view.kv_seq_len != 5) {
    throw std::runtime_error("predicted decode attention view should reflect the next token");
  }
  if (attention_view.num_blocks != 2) {
    throw std::runtime_error("boundary prediction should expose the grown block table");
  }
  if (!predicted_metadata.decode_entries()[0].reservation_added_block) {
    throw std::runtime_error("predicted decode entry should mark boundary reservation");
  }
}
```

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_metadata
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R batch_metadata -V -C Release
```

Expected:

- 编译或测试失败，提示 `PredictedDecodeBatchMetadata` / `MakePredictedDecodeAttentionMetadata` 尚未实现

- [x] **Step 2: 实现 predicted metadata 结构与 helper**

```cpp
struct PredictedDecodeEntry {
  std::string request_id;
  std::int32_t sequence_id = -1;
  std::int32_t query_position = -1;
  std::int32_t kv_seq_len = 0;
  std::int32_t block_table_begin = 0;
  std::int32_t block_table_end = 0;
  bool reservation_added_block = false;
};

class PredictedDecodeBatchMetadata {
 public:
  void Build(
      const BatchMetadata& batch_metadata,
      const std::unordered_map<std::int32_t, PredictedAppendResult>& predictions);
  void Reset();

  const std::vector<PredictedDecodeEntry>& decode_entries() const;
  const std::vector<std::int32_t>& block_tables() const;

 private:
  std::vector<PredictedDecodeEntry> decode_entries_;
  std::vector<std::int32_t> block_tables_;
};

DecodeAttentionMetadata MakePredictedDecodeAttentionMetadata(
    const PredictedDecodeBatchMetadata& metadata,
    std::size_t decode_entry_idx);
```

```cpp
void PredictedDecodeBatchMetadata::Build(
    const BatchMetadata& batch_metadata,
    const std::unordered_map<std::int32_t, PredictedAppendResult>& predictions) {
  Reset();
  for (const auto& entry : batch_metadata.decode_entries()) {
    const auto prediction_it = predictions.find(entry.sequence_id);
    if (prediction_it == predictions.end()) {
      throw std::runtime_error("missing decode prediction for sequence");
    }

    const auto& prediction = prediction_it->second;
    PredictedDecodeEntry out_entry;
    out_entry.request_id = entry.request_id;
    out_entry.sequence_id = entry.sequence_id;
    out_entry.query_position = prediction.query_position;
    out_entry.kv_seq_len = prediction.kv_seq_len;
    out_entry.block_table_begin = static_cast<std::int32_t>(block_tables_.size());
    block_tables_.insert(
        block_tables_.end(),
        prediction.predicted_block_table.begin(),
        prediction.predicted_block_table.end());
    out_entry.block_table_end = static_cast<std::int32_t>(block_tables_.size());
    out_entry.reservation_added_block = prediction.reservation_added_block;
    decode_entries_.push_back(std::move(out_entry));
  }
}
```

```cmake
add_executable(
  test_batch_metadata
  tests/cpp/test_batch_metadata.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp)

target_sources(
  qwen_infer
  PRIVATE
    src/runtime/predicted_decode_metadata.cpp)
```

- [x] **Step 3: 让 decode 执行接口直接消费 predicted `DecodeAttentionMetadata`**

```cpp
struct ModelStepOutput {
  std::int32_t argmax_token_id = -1;
  std::int32_t processed_tokens = 0;
  std::int32_t kv_cache_seq_len = 0;
  std::int32_t kv_cache_logical_block_count = 0;
  std::string attention_backend;
  std::vector<std::int32_t> actual_decode_block_table;
  std::int32_t actual_decode_query_position = -1;
  std::int32_t actual_decode_kv_seq_len = 0;
  bool has_actual_decode_metadata = false;
};
```

```cpp
PredictedAppendResult PredictAppendTokenSlot(std::int32_t sequence_id) const;

ModelStepOutput RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    std::int32_t sequence_id = -1);
```

```cpp
inline OwnedDecodeAttentionMetadata BuildOwnedDecodeAttentionMetadataFromBlockTable(
    const std::vector<std::int32_t>& block_table,
    std::int32_t query_position,
    std::int32_t kv_seq_len) {
  OwnedDecodeAttentionMetadata metadata;
  metadata.block_table_storage = block_table;
  metadata.query_position = query_position;
  metadata.kv_seq_len = kv_seq_len;
  return metadata;
}
```

```cpp
ModelStepOutput QwenModel::ForwardDecodeArgmax(
    std::int32_t token_id,
    std::int32_t position,
    const DecodeAttentionMetadata& attention_metadata,
    KVCacheBackend& kv_cache,
    std::int32_t sequence_id) {
  // ...
  const TokenBlockLocation token_location =
      sequence_id < 0 ? paged_cache->AppendTokenSlot()
                      : paged_cache->AppendTokenSlot(sequence_id);
  for (std::size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    const auto& layer = layers_[layer_idx];
    layer.ForwardDecodePaged(
        hidden_state,
        position,
        token_location,
        attention_metadata,
        *paged_cache,
        static_cast<std::int32_t>(layer_idx),
        gemm_,
        input_workspace_,
        output_workspace_);
  }

  const auto actual_metadata =
      BuildOwnedDecodeAttentionMetadata(*paged_cache, sequence_id, position, position + 1);
  output.actual_decode_block_table = actual_metadata.block_table_storage;
  output.actual_decode_query_position = actual_metadata.query_position;
  output.actual_decode_kv_seq_len = actual_metadata.kv_seq_len;
  output.has_actual_decode_metadata = true;
  // ...
}
```

```cpp
ModelStepOutput ModelRunner::RunDecodeStep(
    std::int32_t token_id,
    std::int32_t position,
    std::int32_t sequence_id) {
  if (auto* paged_cache = dynamic_cast<PagedKVCache*>(&GetKVCacheBackend())) {
    const auto prediction = paged_cache->PredictAppendTokenSlot(sequence_id);
    const auto owned_metadata = BuildOwnedDecodeAttentionMetadataFromBlockTable(
        prediction.predicted_block_table,
        prediction.query_position,
        prediction.kv_seq_len);
    return model_.ForwardDecodeArgmax(
        token_id,
        position,
        owned_metadata.view(),
        GetKVCacheBackend(),
        sequence_id);
  }
  return model_.ForwardDecodeArgmax(token_id, position, GetKVCacheBackend(), sequence_id);
}
```

- [x] **Step 4: 回归 C++ predicted metadata 测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release --target test_batch_metadata test_predicted_decode_metadata qwen_infer
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -R "batch_metadata|predicted_decode_metadata" -V -C Release
```

Expected:

- `batch_metadata` 通过
- `predicted_decode_metadata` 继续通过

## Task 3：把 prediction vs actual 接入 `LLMEngine` trace 与 Python 集成回归

**Files:**
- Modify: `mytrue_vllm/include/engine/llm_engine.h`
- Modify: `mytrue_vllm/src/engine/llm_engine.cpp`
- Modify: `mytrue_vllm/src/main.cpp`
- Create: `mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py`
- Modify: `mytrue_vllm/tests/python/test_paged_block_boundary_integration.py`
- Modify: `mytrue_vllm/tests/python/test_request_block_reuse_integration.py`

- [x] **Step 1: 先写 trace/debug 的失败集成测试**

```python
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


DEFAULT_MODEL_DIR = Path("mytrue_vllm/models/Qwen2.5-0.5B-Instruct").resolve()


@pytest.mark.integration
def test_predicted_decode_trace_matches_actual(tmp_path: Path) -> None:
    model_dir = os.environ.get("MYTRUE_VLLM_MODEL_DIR")
    if not model_dir and DEFAULT_MODEL_DIR.exists():
        model_dir = str(DEFAULT_MODEL_DIR)
    if not model_dir:
        pytest.skip("MYTRUE_VLLM_MODEL_DIR not set")

    requests_json = tmp_path / "requests.json"
    actual_json = tmp_path / "actual.json"
    requests_json.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "request_id": "boundary",
                        "token_ids": [1] * 16,
                        "max_new_tokens": 2,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    bin_path = os.environ.get("MYTRUE_VLLM_BIN", "mytrue_vllm/build/Release/qwen_infer.exe")
    subprocess.run(
        [
            bin_path,
            "--model-dir",
            model_dir,
            "--requests-json",
            str(requests_json),
            "--kv-cache-backend",
            "paged",
            "--max-running-requests",
            "1",
            "--max-batch-tokens",
            "16",
            "--prefill-chunk-tokens",
            "16",
            "--dump-steps-json",
            str(actual_json),
        ],
        check=True,
    )

    payload = json.loads(actual_json.read_text(encoding="utf-8"))
    decode_traces = [
        item
        for iteration in payload["iterations"]
        for item in iteration.get("decode_metadata_traces", [])
    ]
    assert decode_traces
    assert all(item["prediction_matches_actual"] for item in decode_traces)
    assert any(item["reservation_added_block"] for item in decode_traces)
```

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
```

Expected:

- 测试失败，提示 batch JSON 里还没有 `decode_metadata_traces`

- [x] **Step 2: 扩展 `BatchIterationTrace`、构造 predicted metadata、校验 actual metadata**

```cpp
struct BatchIterationTrace {
  struct DecodeMetadataTrace {
    std::string request_id;
    std::int32_t predicted_query_position = -1;
    std::int32_t predicted_kv_seq_len = 0;
    std::vector<std::int32_t> predicted_block_table;
    std::int32_t actual_query_position = -1;
    std::int32_t actual_kv_seq_len = 0;
    std::vector<std::int32_t> actual_block_table;
    bool reservation_added_block = false;
    bool prediction_matches_actual = false;
  };

  std::int32_t iteration = 0;
  std::string batch_kind;
  std::vector<std::string> decode_request_ids;
  std::vector<DecodeMetadataTrace> decode_metadata_traces;
  std::vector<PrefillChunkTrace> prefill_chunks;
  std::vector<ReleasedBlocksTrace> released_blocks;
  std::int32_t total_token_count = 0;
};
```

```cpp
std::unordered_map<std::int32_t, PredictedAppendResult> decode_predictions;
for (const auto& entry : batch_metadata.decode_entries()) {
  decode_predictions.emplace(
      entry.sequence_id,
      model_runner_->PredictAppendTokenSlot(entry.sequence_id));
}

PredictedDecodeBatchMetadata predicted_metadata;
predicted_metadata.Build(batch_metadata, decode_predictions);
```

```cpp
const auto attention_view =
    MakePredictedDecodeAttentionMetadata(predicted_metadata, decode_idx);
const ModelStepOutput decode_output = model_runner_->RunDecodeStep(
    request_state->request.generated_token_ids.back(),
    request_state->request.cur_seq_len - 1,
    attention_view,
    request_state->sequence_id);

BatchIterationTrace::DecodeMetadataTrace trace;
trace.request_id = request_id;
trace.predicted_query_position = attention_view.query_position;
trace.predicted_kv_seq_len = attention_view.kv_seq_len;
trace.predicted_block_table.assign(
    attention_view.block_table,
    attention_view.block_table + attention_view.num_blocks);
trace.actual_query_position = decode_output.actual_decode_query_position;
trace.actual_kv_seq_len = decode_output.actual_decode_kv_seq_len;
trace.actual_block_table = decode_output.actual_decode_block_table;
trace.reservation_added_block =
    predicted_metadata.decode_entries()[decode_idx].reservation_added_block;
trace.prediction_matches_actual =
    trace.predicted_query_position == trace.actual_query_position &&
    trace.predicted_kv_seq_len == trace.actual_kv_seq_len &&
    trace.predicted_block_table == trace.actual_block_table;
if (!trace.prediction_matches_actual) {
  throw std::runtime_error("predicted decode metadata does not match actual execution");
}
batch_result.iterations.back().decode_metadata_traces.push_back(std::move(trace));
```

- [x] **Step 3: 更新 batch JSON 输出并补齐 Python 回归断言**

```cpp
ofs << "      \"decode_metadata_traces\": [\n";
for (std::size_t trace_idx = 0; trace_idx < iteration.decode_metadata_traces.size(); ++trace_idx) {
  const auto& trace = iteration.decode_metadata_traces[trace_idx];
  ofs << "        {\n";
  ofs << "          \"request_id\": \"" << trace.request_id << "\",\n";
  ofs << "          \"predicted_query_position\": " << trace.predicted_query_position << ",\n";
  ofs << "          \"predicted_kv_seq_len\": " << trace.predicted_kv_seq_len << ",\n";
  ofs << "          \"predicted_block_table\": [";
  for (std::size_t block_idx = 0; block_idx < trace.predicted_block_table.size(); ++block_idx) {
    ofs << trace.predicted_block_table[block_idx];
    if (block_idx + 1 != trace.predicted_block_table.size()) {
      ofs << ", ";
    }
  }
  ofs << "],\n";
  ofs << "          \"actual_query_position\": " << trace.actual_query_position << ",\n";
  ofs << "          \"actual_kv_seq_len\": " << trace.actual_kv_seq_len << ",\n";
  ofs << "          \"actual_block_table\": [";
  for (std::size_t block_idx = 0; block_idx < trace.actual_block_table.size(); ++block_idx) {
    ofs << trace.actual_block_table[block_idx];
    if (block_idx + 1 != trace.actual_block_table.size()) {
      ofs << ", ";
    }
  }
  ofs << "],\n";
  ofs << "          \"reservation_added_block\": "
      << (trace.reservation_added_block ? "true" : "false") << ",\n";
  ofs << "          \"prediction_matches_actual\": "
      << (trace.prediction_matches_actual ? "true" : "false") << "\n";
  ofs << "        }";
  if (trace_idx + 1 != iteration.decode_metadata_traces.size()) {
    ofs << ",";
  }
  ofs << "\n";
}
ofs << "      ],\n";
```

```python
assert all(
    trace["prediction_matches_actual"]
    for iteration in actual["iterations"]
    for trace in iteration.get("decode_metadata_traces", [])
)
```

- [x] **Step 4: 串行跑重点 Python 集成测试**

Run:

```powershell
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_predicted_decode_trace_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_paged_block_boundary_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_request_block_reuse_integration.py -v -m integration
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python/test_continuous_batching_mixed_requests.py -v -m integration
```

Expected:

- 4 个集成测试全部通过
- `decode_metadata_traces` 中的 `prediction_matches_actual` 全部为 `true`

## Task 4：更新文档并完成 Phase 4B 全量验收

**Files:**
- Modify: `mytrue_vllm/README.md`
- Create: `../summaries/2026-04-24-phase4b-summary.zh-CN.md`

- [x] **Step 1: 更新 README 的 trace/debug 字段说明**

```md
Batch output now includes:

- iteration-level `batch_kind`
- iteration-level `decode_request_ids`
- iteration-level `decode_metadata_traces`
- per-trace `predicted_block_table`
- per-trace `actual_block_table`
- per-trace `reservation_added_block`
- per-trace `prediction_matches_actual`
- iteration-level `released_blocks`
```

- [x] **Step 2: 写阶段成果文档**

```md
# Qwen2.5-0.5B 第四阶段 B 成果记录

## 已完成能力

- `PagedKVCache` 已支持只读单 token reservation / prediction
- batch decode 已消费 iteration 开始时构造的 predicted metadata
- `LLMEngine` iteration trace 已暴露 prediction vs actual 对照

## 验证命令

- `uv tool run --from cmake cmake --build mytrue_vllm/build --config Release`
- `uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release`
- `uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v`
```

- [x] **Step 3: 跑全量构建与测试**

Run:

```powershell
uv tool run --from cmake cmake --build mytrue_vllm/build --config Release
uv tool run --from cmake ctest --test-dir mytrue_vllm/build -V -C Release
uv run --python 3.12 --no-project --with pytest pytest mytrue_vllm/tests/python -v
```

Expected:

- `qwen_infer` 构建成功
- 全部 C++ 测试通过
- 全部 Python 测试通过

- [x] **Step 4: 回填 Phase 4B 成果文档中的真实验证结果**

```md
## 关键验证结果

- 构建：成功
- C++ 测试：把 `ctest` 末行的通过统计原样记录到这里
- Python 测试：把 `pytest` 末行的通过统计原样记录到这里
```

## 自检清单

### Spec coverage

- `PagedKVCache` host 侧只读 prediction：Task 1
- `PredictedDecodeBatchMetadata`：Task 2
- decode 直接消费 predicted metadata：Task 2
- prediction vs actual trace/debug 输出：Task 3
- 阶段总结与全量验收：Task 4

### Placeholder scan

- 本计划没有 `TODO`、`TBD`、`implement later` 之类占位项
- 每个实现步骤都包含了具体结构、函数签名、测试断言或命令

### Type consistency

- `PredictedAppendResult` 只出现在 `PagedKVCache` prediction 接口和 predicted metadata 构建逻辑中
- `PredictedDecodeBatchMetadata` 负责 iteration 级 flatten 存储
- 执行层继续消费 `DecodeAttentionMetadata`
- `BatchIterationTrace::DecodeMetadataTrace` 只负责 trace/debug 输出
