#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/request.h"
#include "engine/request_state.h"
#include "engine/scheduler.h"

namespace {

mytrue_vllm::RequestState MakeRequestState(
    const std::string& request_id,
    const std::vector<std::int32_t>& prompt_token_ids,
    std::int32_t max_new_tokens,
    std::int32_t arrival_order,
    std::int32_t arrival_iteration,
    std::int32_t sequence_id) {
  mytrue_vllm::Request request;
  request.request_id = request_id;
  request.prompt_token_ids = prompt_token_ids;
  request.all_token_ids = prompt_token_ids;
  request.num_prompt_tokens = static_cast<std::int32_t>(prompt_token_ids.size());
  request.cur_seq_len = request.num_prompt_tokens;
  request.max_new_tokens = max_new_tokens;
  return mytrue_vllm::RequestState::FromRequest(
      std::move(request),
      arrival_order,
      arrival_iteration,
      sequence_id);
}

}  // namespace

int main() {
  using mytrue_vllm::IterationPlan;
  using mytrue_vllm::RequestState;
  using mytrue_vllm::Scheduler;
  using mytrue_vllm::SchedulerConfig;
  using mytrue_vllm::SchedulerState;

  {
    RequestState state = MakeRequestState("arrival-split", {1, 2}, 1, 7, 3, 90);
    if (state.arrival_order != 7) {
      throw std::runtime_error("request state must preserve submission order separately");
    }
    if (state.arrival_iteration != 3) {
      throw std::runtime_error("request state must preserve arrival iteration separately");
    }
  }

  {
    RequestState decode_request =
        MakeRequestState("decode", {11, 12, 13}, 4, 0, 0, 100);
    decode_request.num_prompt_tokens_consumed = decode_request.request.num_prompt_tokens;
    decode_request.scheduler_state = SchedulerState::kReadyDecode;

    RequestState long_prefill =
        MakeRequestState("prefill-long", {21, 22, 23, 24, 25, 26}, 2, 1, 0, 101);

    SchedulerConfig cfg;
    cfg.max_running_requests = 2;
    cfg.max_batch_tokens = 4;
    cfg.prefill_chunk_tokens = 4;
    Scheduler scheduler(cfg);

    std::vector<RequestState*> requests{&long_prefill, &decode_request};
    const IterationPlan plan = scheduler.BuildIterationPlan(requests);

    if (plan.decode_request_ids.size() != 1 || plan.decode_request_ids[0] != "decode") {
      throw std::runtime_error("decode-ready requests must be scheduled before prefill");
    }
    if (plan.prefill_chunks.size() != 1) {
      throw std::runtime_error("expected one prefill chunk alongside the decode request");
    }
    if (plan.prefill_chunks[0].request_id != "prefill-long" ||
        plan.prefill_chunks[0].sequence_id != 101 ||
        plan.prefill_chunks[0].chunk_start != 0 ||
        plan.prefill_chunks[0].chunk_end != 3) {
      throw std::runtime_error("scheduler did not trim prefill chunk to remaining token budget");
    }
    if (plan.total_token_count != 4) {
      throw std::runtime_error("scheduler exceeded or underused the iteration token budget");
    }
  }

  {
    RequestState chunked_prefill =
        MakeRequestState("chunked", {31, 32, 33, 34, 35, 36, 37}, 1, 0, 0, 200);
    SchedulerConfig cfg;
    cfg.max_running_requests = 1;
    cfg.max_batch_tokens = 3;
    cfg.prefill_chunk_tokens = 3;
    Scheduler scheduler(cfg);

    std::vector<RequestState*> requests{&chunked_prefill};
    const IterationPlan first_plan = scheduler.BuildIterationPlan(requests);
    if (first_plan.prefill_chunks.size() != 1 ||
        first_plan.prefill_chunks[0].chunk_start != 0 ||
        first_plan.prefill_chunks[0].chunk_end != 3) {
      throw std::runtime_error("long prompt should be split into the first prefill chunk");
    }

    chunked_prefill.num_prompt_tokens_consumed = 3;
    chunked_prefill.scheduler_state = SchedulerState::kRunningPrefill;

    const IterationPlan second_plan = scheduler.BuildIterationPlan(requests);
    if (second_plan.prefill_chunks.size() != 1 ||
        second_plan.prefill_chunks[0].chunk_start != 3 ||
        second_plan.prefill_chunks[0].chunk_end != 6) {
      throw std::runtime_error("running prefill request should continue from the next chunk");
    }
  }

  {
    RequestState decode_request =
        MakeRequestState("decode-live", {41, 42}, 3, 0, 0, 300);
    decode_request.num_prompt_tokens_consumed = decode_request.request.num_prompt_tokens;
    decode_request.scheduler_state = SchedulerState::kReadyDecode;

    SchedulerConfig cfg;
    cfg.max_running_requests = 2;
    cfg.max_batch_tokens = 4;
    cfg.prefill_chunk_tokens = 2;
    Scheduler scheduler(cfg);

    std::vector<RequestState*> active_requests{&decode_request};
    const IterationPlan before_arrival = scheduler.BuildIterationPlan(active_requests);
    if (before_arrival.decode_request_ids.size() != 1 ||
        !before_arrival.prefill_chunks.empty()) {
      throw std::runtime_error("single decode request should occupy the iteration alone");
    }

    RequestState new_request =
        MakeRequestState("new-prefill", {51, 52, 53}, 2, 1, 1, 301);
    active_requests.push_back(&new_request);

    const IterationPlan after_arrival = scheduler.BuildIterationPlan(active_requests);
    if (after_arrival.decode_request_ids.size() != 1 ||
        after_arrival.decode_request_ids[0] != "decode-live") {
      throw std::runtime_error("decode request should stay scheduled after new request arrival");
    }
    if (after_arrival.prefill_chunks.size() != 1 ||
        after_arrival.prefill_chunks[0].request_id != "new-prefill" ||
        after_arrival.prefill_chunks[0].chunk_start != 0 ||
        after_arrival.prefill_chunks[0].chunk_end != 2) {
      throw std::runtime_error("newly arrived request should be admitted in the next iteration");
    }
    if (after_arrival.total_token_count > scheduler.config().max_batch_tokens) {
      throw std::runtime_error("iteration plan exceeded configured token budget");
    }
  }

  {
    RequestState short_prefill =
        MakeRequestState("prefill-short", {61, 62}, 1, 0, 0, 400);
    RequestState long_prefill =
        MakeRequestState("prefill-long", {71, 72, 73}, 1, 1, 0, 401);

    SchedulerConfig cfg;
    cfg.max_running_requests = 2;
    cfg.max_batch_tokens = 5;
    cfg.prefill_chunk_tokens = 5;
    Scheduler scheduler(cfg);

    std::vector<RequestState*> requests{&short_prefill, &long_prefill};
    const IterationPlan plan = scheduler.BuildIterationPlan(requests);

    if (plan.prefill_chunks.size() != 2) {
      throw std::runtime_error("packed prefill regression should keep both chunks visible");
    }
    if (plan.packed_prefill_groups.size() != 1) {
      throw std::runtime_error("packed prefill regression should expose one group");
    }

    const auto& group = plan.packed_prefill_groups[0];
    if (group.packed_token_count != 5) {
      throw std::runtime_error("packed prefill group should span the combined token count");
    }
    if (group.segments.size() != 2) {
      throw std::runtime_error("packed prefill group should contain both request segments");
    }
    if (group.segments[0].request_id != "prefill-short" ||
        group.segments[0].packed_token_begin != 0 ||
        group.segments[0].packed_token_end != 2) {
      throw std::runtime_error("first packed prefill segment boundaries are incorrect");
    }
    if (group.segments[1].request_id != "prefill-long" ||
        group.segments[1].packed_token_begin != 2 ||
        group.segments[1].packed_token_end != 5) {
      throw std::runtime_error("second packed prefill segment boundaries are incorrect");
    }
  }

  return 0;
}
