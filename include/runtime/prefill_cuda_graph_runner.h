#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace mytrue_vllm {

enum class PrefillCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

enum class PackedPrefillCudaGraphMode : std::int32_t {
  kOff = 0,
  kAuto = 1,
  kForce = 2,
};

inline const char* PrefillCudaGraphModeName(PrefillCudaGraphMode mode) {
  switch (mode) {
    case PrefillCudaGraphMode::kOff:
      return "off";
    case PrefillCudaGraphMode::kAuto:
      return "auto";
    case PrefillCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

inline const char* PackedPrefillCudaGraphModeName(
    PackedPrefillCudaGraphMode mode) {
  switch (mode) {
    case PackedPrefillCudaGraphMode::kOff:
      return "off";
    case PackedPrefillCudaGraphMode::kAuto:
      return "auto";
    case PackedPrefillCudaGraphMode::kForce:
      return "force";
  }
  return "unknown";
}

struct PrefillCudaGraphTelemetry {
  PrefillCudaGraphMode mode = PrefillCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct PackedPrefillCudaGraphTelemetry {
  PackedPrefillCudaGraphMode mode = PackedPrefillCudaGraphMode::kAuto;
  bool used = false;
  bool cache_hit = false;
  bool captured = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct PrefillGraphShapeInput {
  std::int32_t prefill_batch_size = 0;
  std::vector<std::int32_t> entry_indptr;
  std::vector<std::int32_t> block_table_indptr;
};

struct PackedPrefillGraphShapeInput {
  std::int32_t packed_group_count = 0;
  std::vector<std::int32_t> group_indptr;
  std::vector<std::int32_t> packed_token_indptr;
  std::vector<std::int32_t> segment_block_table_indptr;
};

struct PrefillGraphKey {
  std::int32_t prefill_batch_size = 0;
  std::vector<std::int32_t> entry_indptr;
  std::vector<std::int32_t> block_table_indptr;
  std::int32_t total_token_count = 0;

  bool operator==(const PrefillGraphKey& other) const {
    return prefill_batch_size == other.prefill_batch_size &&
           total_token_count == other.total_token_count &&
           entry_indptr == other.entry_indptr &&
           block_table_indptr == other.block_table_indptr;
  }
};

struct PackedPrefillGraphKey {
  std::int32_t packed_group_count = 0;
  std::vector<std::int32_t> group_indptr;
  std::vector<std::int32_t> packed_token_indptr;
  std::vector<std::int32_t> segment_block_table_indptr;
  std::int32_t packed_token_count = 0;
  std::int32_t packed_segment_count = 0;

  bool operator==(const PackedPrefillGraphKey& other) const {
    return packed_group_count == other.packed_group_count &&
           packed_token_count == other.packed_token_count &&
           packed_segment_count == other.packed_segment_count &&
           group_indptr == other.group_indptr &&
           packed_token_indptr == other.packed_token_indptr &&
           segment_block_table_indptr == other.segment_block_table_indptr;
  }
};

struct PrefillGraphPlanDecision {
  bool eligible = false;
  bool cache_hit = false;
  bool should_capture = false;
  bool should_replay = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct PackedPrefillGraphPlanDecision {
  bool eligible = false;
  bool cache_hit = false;
  bool should_capture = false;
  bool should_replay = false;
  std::string fallback_reason;
  std::string key_repr;
};

struct PrefillGraphCacheEntry {
  bool captured = false;
};

struct PackedPrefillGraphCacheEntry {
  bool captured = false;
};

struct PrefillGraphKeyHasher {
  std::size_t operator()(const PrefillGraphKey& key) const noexcept;
};

struct PackedPrefillGraphKeyHasher {
  std::size_t operator()(const PackedPrefillGraphKey& key) const noexcept;
};

struct PrefillGraphPlannedRun {
  PrefillGraphKey key;
  PrefillGraphPlanDecision decision;
};

struct PackedPrefillGraphPlannedRun {
  PackedPrefillGraphKey key;
  PackedPrefillGraphPlanDecision decision;
};

class PrefillGraphPlanner {
 public:
  explicit PrefillGraphPlanner(std::size_t max_graph_entries);

  PrefillGraphPlanDecision ObserveKey(
      const PrefillGraphKey& key,
      PrefillCudaGraphMode mode);
  // Align with the decode graph family: marking an unseen key as captured
  // inserts it directly into replayable state.
  void MarkCaptured(const PrefillGraphKey& key);
  void Invalidate(const PrefillGraphKey& key);

 private:
  void TouchKey(const PrefillGraphKey& key);
  void RememberWarmup(const PrefillGraphKey& key);
  void EvictIfNeeded();
  void RemoveKey(const PrefillGraphKey& key);

  std::size_t max_graph_entries_ = 0;
  std::unordered_map<PrefillGraphKey, PrefillGraphCacheEntry, PrefillGraphKeyHasher>
      entries_;
  std::list<PrefillGraphKey> lru_keys_;
};

class PackedPrefillGraphPlanner {
 public:
  explicit PackedPrefillGraphPlanner(std::size_t max_graph_entries);

  PackedPrefillGraphPlanDecision ObserveKey(
      const PackedPrefillGraphKey& key,
      PackedPrefillCudaGraphMode mode);
  // Align with the decode graph family: marking an unseen key as captured
  // inserts it directly into replayable state.
  void MarkCaptured(const PackedPrefillGraphKey& key);
  void Invalidate(const PackedPrefillGraphKey& key);

 private:
  void TouchKey(const PackedPrefillGraphKey& key);
  void RememberWarmup(const PackedPrefillGraphKey& key);
  void EvictIfNeeded();
  void RemoveKey(const PackedPrefillGraphKey& key);

  std::size_t max_graph_entries_ = 0;
  std::unordered_map<
      PackedPrefillGraphKey,
      PackedPrefillGraphCacheEntry,
      PackedPrefillGraphKeyHasher>
      entries_;
  std::list<PackedPrefillGraphKey> lru_keys_;
};

class PrefillCudaGraphRunner {
 public:
  explicit PrefillCudaGraphRunner(std::size_t max_graph_entries = 16);

  PrefillGraphKey BuildKey(const PrefillGraphShapeInput& shape_input) const;
  PrefillGraphPlannedRun Plan(
      const PrefillGraphShapeInput& shape_input,
      PrefillCudaGraphMode mode);
  PrefillGraphPlannedRun Plan(
      const PrefillGraphKey& key,
      PrefillCudaGraphMode mode);
  void MarkCaptured(const PrefillGraphKey& key);
  void Invalidate(const PrefillGraphKey& key);

 private:
  PrefillGraphPlanner planner_;
};

class PackedPrefillCudaGraphRunner {
 public:
  explicit PackedPrefillCudaGraphRunner(std::size_t max_graph_entries = 16);

  PackedPrefillGraphKey BuildKey(
      const PackedPrefillGraphShapeInput& shape_input) const;
  PackedPrefillGraphPlannedRun Plan(
      const PackedPrefillGraphShapeInput& shape_input,
      PackedPrefillCudaGraphMode mode);
  PackedPrefillGraphPlannedRun Plan(
      const PackedPrefillGraphKey& key,
      PackedPrefillCudaGraphMode mode);
  void MarkCaptured(const PackedPrefillGraphKey& key);
  void Invalidate(const PackedPrefillGraphKey& key);

 private:
  PackedPrefillGraphPlanner planner_;
};

}  // namespace mytrue_vllm
