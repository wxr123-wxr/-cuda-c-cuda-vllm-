#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/staged_decode_metadata.h"

namespace mytrue_vllm {

enum class DecodeCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

inline const char* DecodeCudaGraphModeName(DecodeCudaGraphMode mode) {
  switch (mode) {
    case DecodeCudaGraphMode::kOff:
      return "off";
    case DecodeCudaGraphMode::kAuto:
      return "auto";
    case DecodeCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

struct DecodeCudaGraphTelemetry {
  DecodeCudaGraphMode mode = DecodeCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct DecodeGraphKey {
  std::int32_t decode_batch_size = 0;
  std::vector<std::int32_t> block_table_indptr;
  std::size_t block_table_value_count = 0;

  bool operator==(const DecodeGraphKey& other) const {
    return decode_batch_size == other.decode_batch_size &&
           block_table_value_count == other.block_table_value_count &&
           block_table_indptr == other.block_table_indptr;
  }
};

struct DecodeGraphPlanDecision {
  bool eligible = false;
  bool cache_hit = false;
  bool should_capture = false;
  bool should_replay = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct DecodeGraphCacheEntry {
  bool captured = false;
  bool warmup_seen = false;
};

struct DecodeGraphKeyHasher {
  std::size_t operator()(const DecodeGraphKey& key) const noexcept;
};

struct DecodeGraphPlannedRun {
  DecodeGraphKey key;
  DecodeGraphPlanDecision decision;
};

class DecodeGraphPlanner {
 public:
  explicit DecodeGraphPlanner(std::size_t max_graph_entries);

  DecodeGraphPlanDecision ObserveKey(
      const DecodeGraphKey& key,
      DecodeCudaGraphMode mode);
  void MarkCaptured(const DecodeGraphKey& key);
  void Invalidate(const DecodeGraphKey& key);

 private:
  void TouchKey(const DecodeGraphKey& key);
  void RememberWarmup(const DecodeGraphKey& key);
  void EvictIfNeeded();
  void RemoveKey(const DecodeGraphKey& key);

  std::size_t max_graph_entries_ = 0;
  std::unordered_map<DecodeGraphKey, DecodeGraphCacheEntry, DecodeGraphKeyHasher> entries_;
  std::list<DecodeGraphKey> lru_keys_;
};

class CudaGraphRunner {
 public:
  explicit CudaGraphRunner(std::size_t max_graph_entries = 16);

  DecodeGraphPlannedRun Plan(
      const StagedDecodeExecutionMetadataBatch& staged_decode_batch,
      DecodeCudaGraphMode mode);
  void MarkCaptured(const DecodeGraphKey& key);
  void Invalidate(const DecodeGraphKey& key);

 private:
  DecodeGraphKey BuildKey(
      const StagedDecodeExecutionMetadataBatch& staged_decode_batch) const;

  DecodeGraphPlanner planner_;
};

}  // namespace mytrue_vllm
