#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"
#include "memory/paged_kv_cache.h"
#include "model/model_config.h"
#include "runtime/attention_metadata.h"
#include "runtime/batch_metadata.h"
#include "runtime/predicted_decode_metadata.h"

namespace {

mytrue_vllm::ModelConfig MakeModelConfig() {
  mytrue_vllm::ModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.intermediate_size = 16;
  cfg.num_hidden_layers = 1;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 2;
  return cfg;
}

mytrue_vllm::RequestState MakeRequestState(
    const std::string& request_id,
    std::int32_t num_prompt_tokens,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t arrival_iteration,
    std::int32_t sequence_id) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids.assign(static_cast<std::size_t>(num_prompt_tokens), 1);
  request.all_token_ids = request.prompt_token_ids;
  request.num_prompt_tokens = num_prompt_tokens;
  request.cur_seq_len = num_prompt_tokens;
  request.max_new_tokens = max_new_tokens;
  return mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      arrival_iteration,
      sequence_id);
}

std::unordered_map<std::int32_t, std::vector<std::int32_t>> BuildBlockTables(
    const mytrue_vllm::PagedKVCache& cache,
    const std::vector<std::int32_t>& sequence_ids) {
  std::unordered_map<std::int32_t, std::vector<std::int32_t>> out;
  for (const std::int32_t sequence_id : sequence_ids) {
    out.emplace(sequence_id, cache.SequencePhysicalBlocks(sequence_id));
  }
  return out;
}

}  // namespace

int main() {
  using mytrue_vllm::BatchKind;
  using mytrue_vllm::BatchMetadata;
  using mytrue_vllm::IterationPlan;
  using mytrue_vllm::PagedKVCache;
  using mytrue_vllm::PackedPrefillGroup;
  using mytrue_vllm::PackedPrefillSegment;
  using mytrue_vllm::PrefillChunk;
  using mytrue_vllm::RequestState;
  using mytrue_vllm::SchedulerState;

  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 5; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    RequestState decode_state =
        MakeRequestState("decode", 3, 2, 0, 0, sequence_id);
    decode_state.scheduler_state = SchedulerState::kReadyDecode;
    decode_state.request.generated_token_ids.push_back(99);
    decode_state.request.cur_seq_len = 5;

    IterationPlan plan;
    plan.decode_request_ids = {"decode"};
    plan.total_token_count = 1;

    BatchMetadata metadata;
    metadata.Build(plan, {&decode_state}, BuildBlockTables(cache, {sequence_id}));

    if (metadata.batch_kind() != BatchKind::kDecodeOnly) {
      throw std::runtime_error("decode-only plan should produce decode-only batch kind");
    }
    if (metadata.decode_entries().size() != 1 || !metadata.prefill_entries().empty()) {
      throw std::runtime_error("decode-only plan should only populate decode entries");
    }
    if (metadata.query_positions() != std::vector<std::int32_t>{4}) {
      throw std::runtime_error("decode query position should match current sequence tail");
    }
    if (metadata.kv_seq_lens() != std::vector<std::int32_t>{5}) {
      throw std::runtime_error("decode kv seq len should match current request length");
    }
    if (metadata.block_table_indptr().size() != 2 ||
        metadata.block_table_indptr()[0] != 0 ||
        metadata.block_table_indptr()[1] !=
            static_cast<std::int32_t>(cache.SequencePhysicalBlocks(sequence_id).size())) {
      throw std::runtime_error("decode-only batch should expose one block-table span");
    }

    const auto attention_metadata =
        mytrue_vllm::MakeDecodeAttentionMetadata(metadata, 0);
    if (attention_metadata.num_blocks !=
            static_cast<std::int32_t>(cache.SequencePhysicalBlocks(sequence_id).size()) ||
        attention_metadata.query_position != 4 ||
        attention_metadata.kv_seq_len != 5) {
      throw std::runtime_error("decode attention metadata view is inconsistent");
    }

    const auto owned_attention_metadata =
        mytrue_vllm::BuildOwnedDecodeAttentionMetadata(cache, sequence_id, 4, 5);
    const auto owned_attention_view = owned_attention_metadata.view();
    if (owned_attention_view.num_blocks != attention_metadata.num_blocks ||
        owned_attention_view.query_position != attention_metadata.query_position ||
        owned_attention_view.kv_seq_len != attention_metadata.kv_seq_len) {
      throw std::runtime_error("owned decode attention metadata should preserve the same view");
    }
  }

  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 2; ++idx) {
      cache.AppendTokenSlot(sequence_id);
    }

    RequestState prefill_state =
        MakeRequestState("prefill", 6, 1, 0, 0, sequence_id);
    prefill_state.num_prompt_tokens_consumed = 2;
    prefill_state.request.cur_seq_len = 2;
    prefill_state.scheduler_state = SchedulerState::kRunningPrefill;

    IterationPlan plan;
    PrefillChunk chunk;
    chunk.request_id = "prefill";
    chunk.sequence_id = sequence_id;
    chunk.chunk_start = 2;
    chunk.chunk_end = 5;
    plan.prefill_chunks.push_back(chunk);
    plan.total_token_count = 3;

    BatchMetadata metadata;
    metadata.Build(plan, {&prefill_state}, BuildBlockTables(cache, {sequence_id}));

    if (metadata.batch_kind() != BatchKind::kPrefillOnly) {
      throw std::runtime_error("prefill-only plan should produce prefill-only batch kind");
    }
    if (!metadata.decode_entries().empty() || metadata.prefill_entries().size() != 1) {
      throw std::runtime_error("prefill-only plan should only populate prefill entries");
    }
    if (metadata.prefill_token_counts() != std::vector<std::int32_t>{3}) {
      throw std::runtime_error("prefill token counts should match the scheduled chunk size");
    }
    if (metadata.prefill_entries()[0].kv_seq_len_before_chunk != 2) {
      throw std::runtime_error("prefill metadata should preserve the consumed prompt prefix");
    }
  }

  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t first_sequence_id = cache.CreateSequence();
    const std::int32_t second_sequence_id = cache.CreateSequence();

    RequestState first_prefill =
        MakeRequestState("pack-a", 2, 1, 0, 0, first_sequence_id);
    RequestState second_prefill =
        MakeRequestState("pack-b", 3, 1, 1, 0, second_sequence_id);

    IterationPlan plan;
    PrefillChunk first_chunk;
    first_chunk.request_id = "pack-a";
    first_chunk.sequence_id = first_sequence_id;
    first_chunk.chunk_start = 0;
    first_chunk.chunk_end = 2;
    plan.prefill_chunks.push_back(first_chunk);

    PrefillChunk second_chunk;
    second_chunk.request_id = "pack-b";
    second_chunk.sequence_id = second_sequence_id;
    second_chunk.chunk_start = 0;
    second_chunk.chunk_end = 3;
    plan.prefill_chunks.push_back(second_chunk);

    PackedPrefillGroup packed_group;
    PackedPrefillSegment first_segment;
    first_segment.request_id = "pack-a";
    first_segment.packed_token_begin = 0;
    first_segment.packed_token_end = 2;
    packed_group.segments.push_back(first_segment);

    PackedPrefillSegment second_segment;
    second_segment.request_id = "pack-b";
    second_segment.packed_token_begin = 2;
    second_segment.packed_token_end = 5;
    packed_group.segments.push_back(second_segment);
    packed_group.packed_token_count = 5;
    plan.packed_prefill_groups.push_back(packed_group);
    plan.total_token_count = 5;

    BatchMetadata metadata;
    metadata.Build(
        plan,
        {&first_prefill, &second_prefill},
        BuildBlockTables(cache, {first_sequence_id, second_sequence_id}));

    if (metadata.prefill_group_indptr() != std::vector<std::int32_t>({0, 2})) {
      throw std::runtime_error("packed prefill group entry boundaries are incorrect");
    }
    if (metadata.prefill_packed_token_indptr() !=
        std::vector<std::int32_t>({0, 5})) {
      throw std::runtime_error("packed prefill token boundaries are incorrect");
    }
  }

  {
    PagedKVCache cache;
    cache.Allocate(MakeModelConfig(), 16, 4);
    const std::int32_t decode_sequence_id = cache.CreateSequence();
    const std::int32_t prefill_sequence_id = cache.CreateSequence();
    for (std::int32_t idx = 0; idx < 5; ++idx) {
      cache.AppendTokenSlot(decode_sequence_id);
    }
    for (std::int32_t idx = 0; idx < 1; ++idx) {
      cache.AppendTokenSlot(prefill_sequence_id);
    }

    RequestState decode_state =
        MakeRequestState("decode-mixed", 3, 2, 0, 0, decode_sequence_id);
    decode_state.scheduler_state = SchedulerState::kReadyDecode;
    decode_state.request.generated_token_ids.push_back(77);
    decode_state.request.cur_seq_len = 5;

    RequestState prefill_state =
        MakeRequestState("prefill-mixed", 4, 1, 1, 0, prefill_sequence_id);
    prefill_state.num_prompt_tokens_consumed = 1;
    prefill_state.request.cur_seq_len = 1;
    prefill_state.scheduler_state = SchedulerState::kRunningPrefill;

    IterationPlan plan;
    plan.decode_request_ids = {"decode-mixed"};
    PrefillChunk chunk;
    chunk.request_id = "prefill-mixed";
    chunk.sequence_id = prefill_sequence_id;
    chunk.chunk_start = 1;
    chunk.chunk_end = 3;
    plan.prefill_chunks.push_back(chunk);
    plan.total_token_count = 3;

    BatchMetadata metadata;
    metadata.Build(
        plan,
        {&decode_state, &prefill_state},
        BuildBlockTables(cache, {decode_sequence_id, prefill_sequence_id}));

    if (metadata.batch_kind() != BatchKind::kMixed) {
      throw std::runtime_error("mixed plan should produce mixed batch kind");
    }
    if (metadata.decode_entries().size() != 1 || metadata.prefill_entries().size() != 1) {
      throw std::runtime_error("mixed plan should preserve both decode and prefill entries");
    }
  }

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

  return 0;
}
