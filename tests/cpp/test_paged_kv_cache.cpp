#include <cstddef>
#include <exception>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/tensor.h"

namespace {

mytrue_vllm::ModelConfig MakeTestConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.hidden_size = 16;
  return cfg;
}

std::size_t PoolElements(const mytrue_vllm::PagedKVCache& cache) {
  return static_cast<std::size_t>(cache.total_block_count()) *
         static_cast<std::size_t>(cache.num_key_value_heads()) *
         static_cast<std::size_t>(cache.block_tokens()) *
         static_cast<std::size_t>(cache.head_dim());
}

std::size_t PoolOffset(
    const mytrue_vllm::PagedKVCache& cache,
    std::int32_t physical_block_idx,
    std::int32_t kv_head_idx,
    std::int32_t block_offset,
    std::int32_t dim_idx) {
  return (((static_cast<std::size_t>(physical_block_idx) *
            static_cast<std::size_t>(cache.num_key_value_heads())) +
           static_cast<std::size_t>(kv_head_idx)) *
              static_cast<std::size_t>(cache.block_tokens()) +
          static_cast<std::size_t>(block_offset)) *
             static_cast<std::size_t>(cache.head_dim()) +
         static_cast<std::size_t>(dim_idx);
}

std::vector<float> CopyDeviceTensorToHost(
    mytrue_vllm::PagedKVCache& cache,
    std::int32_t layer_idx,
    bool key_tensor) {
  std::vector<float> host(PoolElements(cache), 0.0f);
  const mytrue_vllm::TensorView tensor = key_tensor
      ? cache.LayerKeyDeviceTensor(layer_idx)
      : cache.LayerValueDeviceTensor(layer_idx);
  MYTRUE_CUDA_CHECK(cudaMemcpy(
      host.data(),
      tensor.data,
      host.size() * sizeof(float),
      cudaMemcpyDeviceToHost));
  return host;
}

std::vector<float> ReadHostLayerToken(
    const mytrue_vllm::PagedLayerKVCache& layer,
    const mytrue_vllm::PagedKVCache& cache,
    const mytrue_vllm::TokenBlockLocation& location,
    bool key_tensor) {
  std::vector<float> token(static_cast<std::size_t>(cache.kv_hidden_size()), 0.0f);
  const std::vector<float>& pool = key_tensor ? layer.key_pool : layer.value_pool;
  for (std::int32_t kv_head_idx = 0; kv_head_idx < cache.num_key_value_heads(); ++kv_head_idx) {
    const std::size_t token_offset =
        static_cast<std::size_t>(kv_head_idx) * static_cast<std::size_t>(cache.head_dim());
    const std::size_t pool_offset = PoolOffset(
        cache,
        location.physical_block_idx,
        kv_head_idx,
        location.block_offset,
        0);
    std::copy_n(
        pool.data() + pool_offset,
        cache.head_dim(),
        token.begin() + static_cast<std::ptrdiff_t>(token_offset));
  }
  return token;
}

bool CanRunDeviceMirrorTests() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess) {
    std::cerr << "Skipping device mirror checks: "
              << cudaGetErrorString(status) << '\n';
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (device_count <= 0) {
    std::cerr << "Skipping device mirror checks: no CUDA device available\n";
    return false;
  }
  return true;
}

template <typename Fn>
void ExpectRuntimeErrorContains(
    const std::string& context,
    const std::string& expected_substring,
    Fn&& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    if (std::string(ex.what()).find(expected_substring) == std::string::npos) {
      throw std::runtime_error(
          context + " threw unexpected message: " + ex.what());
    }
    return;
  }
  throw std::runtime_error(context + " should have thrown");
}

void ExpectVectorEquals(
    const std::string& context,
    const std::vector<float>& actual,
    const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(
        context + " size mismatch: actual=" + std::to_string(actual.size()) +
        " expected=" + std::to_string(expected.size()));
  }
  for (std::size_t idx = 0; idx < actual.size(); ++idx) {
    if (actual[idx] != expected[idx]) {
      throw std::runtime_error(
          context + " mismatch at index " + std::to_string(idx) +
          ": actual=" + std::to_string(actual[idx]) +
          " expected=" + std::to_string(expected[idx]));
    }
  }
}

}  // namespace

int main() {
  try {
  mytrue_vllm::PagedKVCache cache;
  cache.Allocate(MakeTestConfig(), 10, 4);

  if (cache.num_layers() != 2) {
    throw std::runtime_error("paged kv cache layer count mismatch");
  }
  if (cache.max_seq_len() != 10) {
    throw std::runtime_error("paged kv cache max seq len mismatch");
  }
  if (cache.block_tokens() != 4) {
    throw std::runtime_error("paged kv cache block size mismatch");
  }
  if (cache.total_block_count() != 3 || cache.free_block_count() != 3) {
    throw std::runtime_error("paged kv cache freelist was not initialized correctly");
  }
  {
    const mytrue_vllm::PagedKVRuntimeStats stats = cache.RuntimeStats();
    if (stats.block_tokens != 4 || stats.total_block_count != 3) {
      throw std::runtime_error("fresh runtime stats should expose cache geometry");
    }
    if (stats.active_physical_block_count != 0 || stats.live_token_count != 0 ||
        stats.slack_token_count != 0 || stats.runtime_block_allocation_count != 0) {
      throw std::runtime_error("fresh runtime stats should start with zero active usage");
    }
  }
  mytrue_vllm::PagedKVCache default_sequence_stats_cache;
  default_sequence_stats_cache.Allocate(MakeTestConfig(), 10, 4);
  static_cast<void>(default_sequence_stats_cache.AppendTokenSlot());
  {
    const mytrue_vllm::PagedKVRuntimeStats stats =
        default_sequence_stats_cache.RuntimeStats();
    if (stats.active_physical_block_count != 0 || stats.live_token_count != 0 ||
        stats.slack_token_count != 0) {
      throw std::runtime_error(
          "default-sequence append should not contribute to runtime active usage stats");
    }
    if (stats.runtime_block_allocation_count != 1) {
      throw std::runtime_error(
          "default-sequence append should still count physical block allocations");
    }
  }

  mytrue_vllm::PagedKVCache runtime_stats_cache;
  runtime_stats_cache.Allocate(MakeTestConfig(), 10, 4);
  const std::int32_t runtime_stats_sequence_id = runtime_stats_cache.CreateSequence();
  for (int idx = 0; idx < 5; ++idx) {
    static_cast<void>(runtime_stats_cache.AppendTokenSlot(runtime_stats_sequence_id));
  }
  {
    const mytrue_vllm::PagedKVRuntimeStats stats = runtime_stats_cache.RuntimeStats();
    if (stats.active_physical_block_count != 2 ||
        stats.active_block_capacity_tokens != 8 ||
        stats.live_token_count != 5 ||
        stats.slack_token_count != 3 ||
        stats.runtime_block_allocation_count != 2) {
      throw std::runtime_error("runtime stats should track active blocks, tokens, and slack");
    }
  }
  runtime_stats_cache.ReleaseSequence(runtime_stats_sequence_id);
  {
    const mytrue_vllm::PagedKVRuntimeStats stats = runtime_stats_cache.RuntimeStats();
    if (stats.active_physical_block_count != 0 || stats.live_token_count != 0 ||
        stats.slack_token_count != 0) {
      throw std::runtime_error("runtime stats should clear active usage after release");
    }
  }

  const auto first = cache.AppendTokenSlot();
  if (first.logical_block_idx != 0 || first.block_offset != 0) {
    throw std::runtime_error("first token should land at logical block 0 offset 0");
  }
  if (cache.logical_block_count() != 1 || cache.free_block_count() != 2) {
    throw std::runtime_error("first token should allocate exactly one block");
  }

  for (int idx = 0; idx < 3; ++idx) {
    cache.AppendTokenSlot();
  }

  const auto boundary = cache.AppendTokenSlot();
  if (boundary.logical_block_idx != 1 || boundary.block_offset != 0) {
    throw std::runtime_error("fifth token should advance to a new logical block");
  }
  if (boundary.physical_block_idx == first.physical_block_idx) {
    throw std::runtime_error("new logical block should map to a different physical block");
  }
  if (cache.logical_block_count() != 2 || cache.free_block_count() != 1) {
    throw std::runtime_error("crossing a block boundary should consume one more physical block");
  }

  mytrue_vllm::PagedKVCache restore_cache;
  restore_cache.Allocate(MakeTestConfig(), 10, 4);
  const std::int32_t restore_sequence_id = restore_cache.CreateSequence();
  for (int idx = 0; idx < 4; ++idx) {
    static_cast<void>(restore_cache.AppendTokenSlot(restore_sequence_id));
  }
  const mytrue_vllm::PredictedAppendResult restore_snapshot =
      restore_cache.PredictAppendTokenSlot(restore_sequence_id);
  const std::int32_t free_blocks_before_growth = restore_cache.free_block_count();
  const auto restored_boundary = restore_cache.AppendTokenSlot(restore_sequence_id);
  if (restored_boundary.logical_block_idx != 1 || restored_boundary.block_offset != 0) {
    throw std::runtime_error(
        "restore cache growth should allocate the second logical block");
  }
  static_cast<void>(restore_cache.AppendTokenSlot(restore_sequence_id));
  restore_cache.RestoreSequenceState(
      restore_sequence_id,
      restore_snapshot.query_position,
      restore_snapshot.current_block_table);
  if (restore_cache.SequenceSeqLen(restore_sequence_id) != restore_snapshot.query_position) {
    throw std::runtime_error("restore sequence state should rewind sequence length");
  }
  if (restore_cache.LogicalBlockCount(restore_sequence_id) !=
      static_cast<std::int32_t>(restore_snapshot.current_block_table.size())) {
    throw std::runtime_error("restore sequence state should rewind logical block count");
  }
  if (restore_cache.SequencePhysicalBlocks(restore_sequence_id) !=
      restore_snapshot.current_block_table) {
    throw std::runtime_error("restore sequence state should restore the original block table");
  }
  if (restore_cache.free_block_count() != free_blocks_before_growth) {
    throw std::runtime_error("restore sequence state should recycle newly allocated blocks");
  }

  cache.Reset();
  if (cache.seq_len() != 0 || cache.logical_block_count() != 0) {
    throw std::runtime_error("reset should clear sequence state");
  }
  if (cache.free_block_count() != 3) {
    throw std::runtime_error("reset should recycle all physical blocks");
  }
  {
    const mytrue_vllm::PagedKVRuntimeStats stats = cache.RuntimeStats();
    if (stats.runtime_block_allocation_count != 0) {
      throw std::runtime_error(
          "reset should clear runtime block allocation count");
    }
    if (stats.active_physical_block_count != 0 || stats.live_token_count != 0 ||
        stats.slack_token_count != 0) {
      throw std::runtime_error(
          "reset should keep runtime active usage stats at zero");
    }
  }

  mytrue_vllm::PagedKVCache mirror_disabled_cache;
  mirror_disabled_cache.Allocate(MakeTestConfig(), 8, 4);
  const auto mirror_disabled_slot = mirror_disabled_cache.AppendTokenSlot();
  ExpectRuntimeErrorContains(
      "LayerKeyDeviceTensor without device mirror",
      "device mirror is not enabled",
      [&]() { static_cast<void>(mirror_disabled_cache.LayerKeyDeviceTensor(0)); });
  ExpectRuntimeErrorContains(
      "LayerValueDeviceTensor without device mirror",
      "device mirror is not enabled",
      [&]() { static_cast<void>(mirror_disabled_cache.LayerValueDeviceTensor(0)); });
  ExpectRuntimeErrorContains(
      "WriteTokenDevice without device mirror",
      "device mirror is not enabled",
      [&]() {
        mirror_disabled_cache.WriteTokenDevice(
            0,
            mirror_disabled_slot,
            reinterpret_cast<const float*>(static_cast<std::uintptr_t>(1)),
            reinterpret_cast<const float*>(static_cast<std::uintptr_t>(1)),
            nullptr);
      });

  if (CanRunDeviceMirrorTests()) {
    mytrue_vllm::PagedKVCache mirrored_cache;
    mirrored_cache.Allocate(MakeTestConfig(), 8, 4);
    mirrored_cache.EnableDeviceMirror();
    if (!mirrored_cache.device_mirror_enabled()) {
      throw std::runtime_error("device mirror should be enabled after request");
    }

    const auto slot = mirrored_cache.AppendTokenSlot();
    std::vector<float> key_token(mirrored_cache.kv_hidden_size(), 0.0f);
    std::vector<float> value_token(mirrored_cache.kv_hidden_size(), 0.0f);
    for (std::int32_t idx = 0; idx < mirrored_cache.kv_hidden_size(); ++idx) {
      key_token[static_cast<std::size_t>(idx)] = 100.0f + static_cast<float>(idx);
      value_token[static_cast<std::size_t>(idx)] = 200.0f + static_cast<float>(idx);
    }

    mirrored_cache.WriteToken(0, slot, key_token, value_token);

    const std::vector<float> device_key_pool =
        CopyDeviceTensorToHost(mirrored_cache, 0, true);
    const std::vector<float> device_value_pool =
        CopyDeviceTensorToHost(mirrored_cache, 0, false);
    for (std::int32_t kv_head_idx = 0; kv_head_idx < mirrored_cache.num_key_value_heads();
         ++kv_head_idx) {
      for (std::int32_t dim_idx = 0; dim_idx < mirrored_cache.head_dim(); ++dim_idx) {
        const std::size_t token_idx =
            static_cast<std::size_t>(kv_head_idx) *
                static_cast<std::size_t>(mirrored_cache.head_dim()) +
            static_cast<std::size_t>(dim_idx);
        const std::size_t pool_idx = PoolOffset(
            mirrored_cache,
            slot.physical_block_idx,
            kv_head_idx,
            slot.block_offset,
            dim_idx);
        if (device_key_pool[pool_idx] != key_token[token_idx]) {
          throw std::runtime_error("host write should synchronize mirrored device key pool");
        }
        if (device_value_pool[pool_idx] != value_token[token_idx]) {
          throw std::runtime_error("host write should synchronize mirrored device value pool");
        }
      }
    }

    mytrue_vllm::PagedKVCache device_written_cache;
    device_written_cache.Allocate(MakeTestConfig(), 8, 4);
    device_written_cache.EnableDeviceMirror();

    const auto device_slot = device_written_cache.AppendTokenSlot();
    std::vector<float> device_key_token(device_written_cache.kv_hidden_size(), 0.0f);
    std::vector<float> device_value_token(device_written_cache.kv_hidden_size(), 0.0f);
    for (std::int32_t idx = 0; idx < device_written_cache.kv_hidden_size(); ++idx) {
      device_key_token[static_cast<std::size_t>(idx)] = 300.0f + static_cast<float>(idx);
      device_value_token[static_cast<std::size_t>(idx)] = 400.0f + static_cast<float>(idx);
    }

    float* key_token_device = nullptr;
    float* value_token_device = nullptr;
    MYTRUE_CUDA_CHECK(
        cudaMalloc(&key_token_device, device_key_token.size() * sizeof(float)));
    MYTRUE_CUDA_CHECK(
        cudaMalloc(&value_token_device, device_value_token.size() * sizeof(float)));
    try {
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          key_token_device,
          device_key_token.data(),
          device_key_token.size() * sizeof(float),
          cudaMemcpyHostToDevice));
      MYTRUE_CUDA_CHECK(cudaMemcpy(
          value_token_device,
          device_value_token.data(),
          device_value_token.size() * sizeof(float),
          cudaMemcpyHostToDevice));

      device_written_cache.WriteTokenDevice(
          0,
          device_slot,
          key_token_device,
          value_token_device,
          nullptr);

      const mytrue_vllm::PagedKVCache& const_device_written_cache = device_written_cache;
      const auto& synchronized_const_layer = const_device_written_cache.Layer(0);
      ExpectVectorEquals(
          "const Layer() host view should observe device-authored keys",
          ReadHostLayerToken(
              synchronized_const_layer,
              const_device_written_cache,
              device_slot,
              true),
          device_key_token);
      ExpectVectorEquals(
          "const Layer() host view should observe device-authored values",
          ReadHostLayerToken(
              synchronized_const_layer,
              const_device_written_cache,
              device_slot,
              false),
          device_value_token);

      std::vector<float> dense_key;
      std::vector<float> dense_value;
      device_written_cache.MaterializeLayerDense(0, dense_key, dense_value);
      if (dense_key.size() != device_key_token.size() ||
          dense_value.size() != device_value_token.size()) {
        throw std::runtime_error("device write should materialize one dense token");
      }
      ExpectVectorEquals(
          "host materialization should observe device-authored keys",
          dense_key,
          device_key_token);
      ExpectVectorEquals(
          "host materialization should observe device-authored values",
          dense_value,
          device_value_token);
    } catch (...) {
      cudaFree(key_token_device);
      cudaFree(value_token_device);
      throw;
    }
    MYTRUE_CUDA_CHECK(cudaFree(key_token_device));
    MYTRUE_CUDA_CHECK(cudaFree(value_token_device));

    mytrue_vllm::PagedKVCache direct_device_view_cache;
    direct_device_view_cache.Allocate(MakeTestConfig(), 8, 4);
    direct_device_view_cache.EnableDeviceMirror();

    const auto direct_view_slot = direct_device_view_cache.AppendTokenSlot();
    std::vector<float> expected_direct_key(
        direct_device_view_cache.kv_hidden_size(),
        0.0f);
    std::vector<float> expected_direct_value(
        direct_device_view_cache.kv_hidden_size(),
        0.0f);
    std::vector<float> direct_key_pool(PoolElements(direct_device_view_cache), 0.0f);
    std::vector<float> direct_value_pool(PoolElements(direct_device_view_cache), 0.0f);
    for (std::int32_t kv_head_idx = 0;
         kv_head_idx < direct_device_view_cache.num_key_value_heads();
         ++kv_head_idx) {
      for (std::int32_t dim_idx = 0; dim_idx < direct_device_view_cache.head_dim();
           ++dim_idx) {
        const std::size_t token_idx =
            static_cast<std::size_t>(kv_head_idx) *
                static_cast<std::size_t>(direct_device_view_cache.head_dim()) +
            static_cast<std::size_t>(dim_idx);
        expected_direct_key[token_idx] = 500.0f + static_cast<float>(token_idx);
        expected_direct_value[token_idx] = 600.0f + static_cast<float>(token_idx);
        const std::size_t pool_idx = PoolOffset(
            direct_device_view_cache,
            direct_view_slot.physical_block_idx,
            kv_head_idx,
            direct_view_slot.block_offset,
            dim_idx);
        direct_key_pool[pool_idx] = expected_direct_key[token_idx];
        direct_value_pool[pool_idx] = expected_direct_value[token_idx];
      }
    }

    const mytrue_vllm::TensorView direct_key_tensor =
        direct_device_view_cache.LayerKeyDeviceTensor(0);
    const mytrue_vllm::TensorView direct_value_tensor =
        direct_device_view_cache.LayerValueDeviceTensor(0);
    MYTRUE_CUDA_CHECK(cudaMemcpy(
        direct_key_tensor.data,
        direct_key_pool.data(),
        direct_key_pool.size() * sizeof(float),
        cudaMemcpyHostToDevice));
    cudaStream_t direct_value_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&direct_value_stream));
    try {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          direct_value_tensor.data,
          direct_value_pool.data(),
          direct_value_pool.size() * sizeof(float),
          cudaMemcpyHostToDevice,
          direct_value_stream));
      MYTRUE_CUDA_CHECK(cudaStreamSynchronize(direct_value_stream));
    } catch (...) {
      cudaStreamDestroy(direct_value_stream);
      throw;
    }
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(direct_value_stream));

    auto& synchronized_layer = direct_device_view_cache.Layer(0);
    ExpectVectorEquals(
        "Layer() host view should observe direct device key tensor writes",
        ReadHostLayerToken(
            synchronized_layer,
            direct_device_view_cache,
            direct_view_slot,
            true),
        expected_direct_key);
    ExpectVectorEquals(
        "Layer() host view should observe direct device value tensor writes",
        ReadHostLayerToken(
            synchronized_layer,
            direct_device_view_cache,
            direct_view_slot,
            false),
        expected_direct_value);

    std::vector<float> dense_direct_key;
    std::vector<float> dense_direct_value;
    direct_device_view_cache.MaterializeLayerDense(
        0,
        dense_direct_key,
        dense_direct_value);
    ExpectVectorEquals(
        "host materialization should observe direct device key tensor writes",
        dense_direct_key,
        expected_direct_key);
    ExpectVectorEquals(
        "host materialization should observe direct device value tensor writes",
        dense_direct_value,
        expected_direct_value);

    mytrue_vllm::PagedKVCache streamed_device_write_cache;
    streamed_device_write_cache.Allocate(MakeTestConfig(), 8, 4);
    streamed_device_write_cache.EnableDeviceMirror();

    const auto streamed_slot = streamed_device_write_cache.AppendTokenSlot();
    std::vector<float> streamed_key_token(
        streamed_device_write_cache.kv_hidden_size(),
        0.0f);
    std::vector<float> streamed_value_token(
        streamed_device_write_cache.kv_hidden_size(),
        0.0f);
    for (std::int32_t idx = 0; idx < streamed_device_write_cache.kv_hidden_size(); ++idx) {
      streamed_key_token[static_cast<std::size_t>(idx)] = 700.0f + static_cast<float>(idx);
      streamed_value_token[static_cast<std::size_t>(idx)] = 800.0f + static_cast<float>(idx);
    }

    float* streamed_key_device = nullptr;
    float* streamed_value_device = nullptr;
    cudaStream_t write_stream = nullptr;
    MYTRUE_CUDA_CHECK(cudaMalloc(&streamed_key_device, streamed_key_token.size() * sizeof(float)));
    MYTRUE_CUDA_CHECK(
        cudaMalloc(&streamed_value_device, streamed_value_token.size() * sizeof(float)));
    MYTRUE_CUDA_CHECK(cudaStreamCreate(&write_stream));
    try {
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          streamed_key_device,
          streamed_key_token.data(),
          streamed_key_token.size() * sizeof(float),
          cudaMemcpyHostToDevice,
          write_stream));
      MYTRUE_CUDA_CHECK(cudaMemcpyAsync(
          streamed_value_device,
          streamed_value_token.data(),
          streamed_value_token.size() * sizeof(float),
          cudaMemcpyHostToDevice,
          write_stream));

      streamed_device_write_cache.WriteTokenDevice(
          0,
          streamed_slot,
          streamed_key_device,
          streamed_value_device,
          write_stream);

      std::vector<float> dense_streamed_key;
      std::vector<float> dense_streamed_value;
      streamed_device_write_cache.MaterializeLayerDense(
          0,
          dense_streamed_key,
          dense_streamed_value);
      ExpectVectorEquals(
          "non-null stream device writes should be visible to host materialization "
          "when WriteTokenDevice returns",
          dense_streamed_key,
          streamed_key_token);
      ExpectVectorEquals(
          "non-null stream device writes should synchronize value payloads before return",
          dense_streamed_value,
          streamed_value_token);
      const cudaError_t stream_status = cudaStreamQuery(write_stream);
      if (stream_status != cudaSuccess) {
        throw std::runtime_error(
            "WriteTokenDevice should not return before the provided stream completes");
      }
    } catch (...) {
      if (write_stream != nullptr) {
        cudaStreamDestroy(write_stream);
      }
      cudaFree(streamed_key_device);
      cudaFree(streamed_value_device);
      throw;
    }
    MYTRUE_CUDA_CHECK(cudaStreamDestroy(write_stream));
    MYTRUE_CUDA_CHECK(cudaFree(streamed_key_device));
    MYTRUE_CUDA_CHECK(cudaFree(streamed_value_device));
  }

  return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
