#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define private public
#include "engine/llm_engine.h"
#undef private

int main() {
  try {
    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput future_request;
      future_request.request_id = "future-only";
      future_request.prompt_token_ids = {1, 2, 3, 4};
      future_request.max_new_tokens = 1;
      future_request.arrival_iteration = 2;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;

      const mytrue_vllm::BatchGenerationResult future_result = engine.GenerateBatch(
          {future_request},
          cfg,
          1,
          8);

      if (future_result.requests.size() != 1) {
        throw std::runtime_error("future-only batch should preserve one request result");
      }
      if (future_result.requests[0].request_id != "future-only") {
        throw std::runtime_error("future-only batch should preserve request identity");
      }
      if (future_result.requests[0].generated_token_ids.size() != 1) {
        throw std::runtime_error("future-only batch should still generate one token");
      }
      if (future_result.iterations.empty()) {
        throw std::runtime_error("future-only batch should eventually execute iterations");
      }
      if (future_result.iterations[0].iteration != 2) {
        throw std::runtime_error(
            "future-only batch should wait until the request arrival_iteration before scheduling");
      }
    }

    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput early_request;
      early_request.request_id = "early";
      early_request.prompt_token_ids = {1, 2, 3, 4};
      early_request.max_new_tokens = 1;
      early_request.arrival_iteration = 0;

      mytrue_vllm::BatchRequestInput late_request;
      late_request.request_id = "late";
      late_request.prompt_token_ids = {1, 1, 1, 1, 1, 1};
      late_request.max_new_tokens = 1;
      late_request.arrival_iteration = 3;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;

      const mytrue_vllm::BatchGenerationResult gap_result = engine.GenerateBatch(
          {early_request, late_request},
          cfg,
          2,
          16);

      if (gap_result.requests.size() != 2) {
        throw std::runtime_error("arrival-gap batch should preserve both request results");
      }
      if (gap_result.iterations.size() < 2) {
        throw std::runtime_error("arrival-gap batch should execute both requests");
      }
      if (gap_result.iterations[0].iteration != 0) {
        throw std::runtime_error("arrival-gap batch should schedule the early request immediately");
      }
      bool saw_late_arrival_iteration = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : gap_result.iterations) {
        if (iteration.iteration == 3) {
          saw_late_arrival_iteration = true;
          if (iteration.prefill_chunks.empty() ||
              iteration.prefill_chunks[0].request_id != "late") {
            throw std::runtime_error(
                "arrival-gap batch should resume with the late request once it arrives");
          }
        }
      }
      if (!saw_late_arrival_iteration) {
        throw std::runtime_error(
            "arrival-gap batch should preserve the late request arrival_iteration in the trace");
      }
    }

    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput zero_token_request;
      zero_token_request.request_id = "zero-token";
      zero_token_request.prompt_token_ids = {1, 2, 3, 4};
      zero_token_request.max_new_tokens = 0;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;

      const mytrue_vllm::BatchGenerationResult result = engine.GenerateBatch(
          {zero_token_request},
          cfg,
          1,
          8);

      if (result.requests.size() != 1) {
        throw std::runtime_error("zero-token batch should preserve one request result");
      }
      if (!result.requests[0].generated_token_ids.empty()) {
        throw std::runtime_error("zero-token batch request should not generate any tokens");
      }
      if (!result.requests[0].steps.empty()) {
        throw std::runtime_error("zero-token batch request should not execute any steps");
      }
      if (!result.iterations.empty()) {
        throw std::runtime_error("zero-token batch should not schedule any iterations");
      }

      if (engine.gpu_worker_ == nullptr) {
        throw std::runtime_error("batch path should keep GPUWorker resident");
      }

      bool leaked_sequence_visible = false;
      try {
        static_cast<void>(engine.gpu_worker_->SequencePhysicalBlocks(1));
        leaked_sequence_visible = true;
      } catch (const std::runtime_error& ex) {
        const std::string message = ex.what();
        if (message.find("out of range") == std::string::npos) {
          throw;
        }
      }

      if (leaked_sequence_visible) {
        throw std::runtime_error(
            "zero-token batch request should not leave a live paged sequence behind");
      }
    }

    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput short_request;
      short_request.request_id = "short";
      short_request.prompt_token_ids = {1, 2, 3, 4};
      short_request.max_new_tokens = 2;

      mytrue_vllm::BatchRequestInput long_request;
      long_request.request_id = "long";
      long_request.prompt_token_ids = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      long_request.max_new_tokens = 2;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;
      cfg.prefill_cuda_graph_mode = mytrue_vllm::PrefillCudaGraphMode::kOff;
      cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kOff;

      const mytrue_vllm::BatchGenerationResult result = engine.GenerateBatch(
          {short_request, long_request},
          cfg,
          2,
          16);

      if (result.iterations.size() < 3) {
        throw std::runtime_error("mixed short/long batch should produce three iterations");
      }

      const mytrue_vllm::BatchIterationTrace& first_iteration = result.iterations[0];
      if (first_iteration.packed_prefill_group_count != 1 ||
          first_iteration.packed_prefill_segment_count != 2) {
        throw std::runtime_error("first iteration should expose one packed prefill group");
      }
      if (!first_iteration.packed_prefill_execution_used) {
        throw std::runtime_error("first iteration should report packed prefill execution");
      }
      if (first_iteration.packed_prefill_group_execution_count != 1) {
        throw std::runtime_error(
            "first iteration should report one packed prefill group execution");
      }
      if (first_iteration.packed_prefill_token_count != 12) {
        throw std::runtime_error("first iteration should report packed prefill token count");
      }
      if (first_iteration.packed_prefill_execution_backend != "group_prefill_math") {
        throw std::runtime_error(
            "first iteration should expose the default group packed prefill backend");
      }
      if (first_iteration.packed_prefill_cuda_kernel_variant != "not_applicable") {
        throw std::runtime_error(
            "non-cuda packed prefill iteration should mark the cuda kernel variant as not_applicable");
      }
      if (!first_iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
        throw std::runtime_error(
            "non-cuda packed prefill iteration should not report a cuda kernel fallback reason");
      }
      if (first_iteration.packed_prefill_device_path_enabled ||
          first_iteration.kv_cache_device_mirror_used ||
          first_iteration.device_bytes_h2d != 0 ||
          first_iteration.device_bytes_d2h != 0 ||
          first_iteration.device_transfer_bytes_are_lower_bounds) {
        throw std::runtime_error(
            "default group packed prefill iteration should expose zeroed device-path fields");
      }

      bool saw_iteration_without_packed_groups = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : result.iterations) {
        if (iteration.prefill_cuda_graph_mode != "off" ||
            iteration.prefill_cuda_graph_used ||
            iteration.prefill_cuda_graph_cache_hit ||
            iteration.prefill_cuda_graph_captured ||
            !iteration.prefill_cuda_graph_fallback_reason.empty() ||
            !iteration.prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "prefill cuda graph off should expose eager prefill telemetry");
        }
        if (iteration.packed_prefill_cuda_graph_mode != "off" ||
            iteration.packed_prefill_cuda_graph_used ||
            iteration.packed_prefill_cuda_graph_cache_hit ||
            iteration.packed_prefill_cuda_graph_captured ||
            !iteration.packed_prefill_cuda_graph_fallback_reason.empty() ||
            !iteration.packed_prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "packed prefill cuda graph off should expose eager telemetry");
        }
        if (iteration.packed_prefill_execution_backend != "group_prefill_math") {
          throw std::runtime_error(
              "default batch generation should expose the group packed prefill backend on every iteration");
        }
        if (iteration.packed_prefill_cuda_kernel_variant != "not_applicable") {
          throw std::runtime_error(
              "default batch generation should expose not_applicable cuda kernel telemetry");
        }
        if (!iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
          throw std::runtime_error(
              "default batch generation should keep the cuda kernel fallback reason empty");
        }
        if (iteration.packed_prefill_device_path_enabled ||
            iteration.kv_cache_device_mirror_used ||
            iteration.device_bytes_h2d != 0 ||
            iteration.device_bytes_d2h != 0 ||
            iteration.device_transfer_bytes_are_lower_bounds) {
          throw std::runtime_error(
              "default batch generation should keep device-path trace fields zeroed");
        }
        if (iteration.packed_prefill_group_count == 0) {
          saw_iteration_without_packed_groups = true;
          if (iteration.packed_prefill_execution_used ||
              iteration.packed_prefill_group_execution_count != 0 ||
              iteration.packed_prefill_token_count != 0) {
            throw std::runtime_error(
                "iterations without packed groups should expose zeroed packed execution fields");
          }
        }
      }
      if (!saw_iteration_without_packed_groups) {
        throw std::runtime_error("expected at least one iteration without packed prefill groups");
      }
      if (result.validation_summary.batch_duration_us <= 0) {
        throw std::runtime_error("mixed batch should report a positive batch duration");
      }
      if (result.validation_summary.peak_active_physical_block_count <= 0) {
        throw std::runtime_error(
            "mixed batch should report a positive peak active physical block count");
      }
      if (result.validation_summary.peak_live_token_count <= 0) {
        throw std::runtime_error("mixed batch should report a positive peak live token count");
      }
      for (const mytrue_vllm::RequestGenerationResult& request_result : result.requests) {
        if (!request_result.validation.admitted) {
          throw std::runtime_error("mixed batch should mark every request as admitted");
        }
        if (request_result.validation.generated_token_count !=
            static_cast<std::int32_t>(request_result.generated_token_ids.size())) {
          throw std::runtime_error(
              "mixed batch should report generated_token_count equal to generated_token_ids size");
        }
      }
      for (const mytrue_vllm::BatchIterationTrace& iteration : result.iterations) {
        if (iteration.iteration_execute_duration_us <= 0) {
          throw std::runtime_error(
              "mixed batch iteration should report a positive execute duration");
        }
        if (iteration.paged_kv_active_block_capacity_tokens <
            iteration.paged_kv_live_token_count) {
          throw std::runtime_error(
              "mixed batch iteration should not report paged kv capacity below live tokens");
        }
      }

      mytrue_vllm::LLMEngine serial_engine;
      serial_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::GenerationConfig serial_cfg = cfg;
      serial_cfg.packed_prefill_execution_mode =
          mytrue_vllm::PackedPrefillExecutionMode::kSerialChunkReuse;

      const mytrue_vllm::BatchGenerationResult serial_result = serial_engine.GenerateBatch(
          {short_request, long_request},
          serial_cfg,
          2,
          16);

      if (serial_result.requests.size() != result.requests.size()) {
        throw std::runtime_error(
            "serial batch generation should preserve the same request count");
      }
      for (std::size_t request_idx = 0; request_idx < result.requests.size(); ++request_idx) {
        if (serial_result.requests[request_idx].request_id != result.requests[request_idx].request_id) {
          throw std::runtime_error(
              "serial batch generation should preserve request ordering");
        }
        if (serial_result.requests[request_idx].generated_token_ids !=
            result.requests[request_idx].generated_token_ids) {
          throw std::runtime_error(
              "serial and group packed prefill execution should generate the same tokens");
        }
      }
      if (serial_result.iterations.empty()) {
        throw std::runtime_error("serial batch generation should still execute iterations");
      }
      if (serial_result.iterations[0].packed_prefill_execution_backend !=
          "serial_chunk_reuse") {
        throw std::runtime_error(
            "serial batch generation should expose the serial packed prefill backend");
      }
      for (const mytrue_vllm::BatchIterationTrace& iteration : serial_result.iterations) {
        if (iteration.packed_prefill_cuda_kernel_variant != "not_applicable") {
          throw std::runtime_error(
              "serial batch generation should expose not_applicable cuda kernel telemetry");
        }
        if (!iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
          throw std::runtime_error(
              "serial batch generation should keep the cuda kernel fallback reason empty");
        }
        if (iteration.packed_prefill_device_path_enabled ||
            iteration.kv_cache_device_mirror_used ||
            iteration.device_bytes_h2d != 0 ||
            iteration.device_bytes_d2h != 0 ||
            iteration.device_transfer_bytes_are_lower_bounds) {
          throw std::runtime_error(
              "serial batch generation should keep device-path trace fields zeroed");
        }
      }

      mytrue_vllm::LLMEngine cuda_engine;
      cuda_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::GenerationConfig cuda_cfg = cfg;
      cuda_cfg.packed_prefill_execution_mode =
          mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline;

      const mytrue_vllm::BatchGenerationResult cuda_result = cuda_engine.GenerateBatch(
          {short_request, long_request},
          cuda_cfg,
          2,
          16);

      if (cuda_result.requests.size() != result.requests.size()) {
        throw std::runtime_error(
            "cuda batch generation should preserve the same request count");
      }
      for (std::size_t request_idx = 0; request_idx < result.requests.size(); ++request_idx) {
        if (cuda_result.requests[request_idx].request_id != result.requests[request_idx].request_id) {
          throw std::runtime_error(
              "cuda batch generation should preserve request ordering");
        }
        if (cuda_result.requests[request_idx].generated_token_ids !=
            result.requests[request_idx].generated_token_ids) {
          throw std::runtime_error(
              "cuda and group packed prefill execution should generate the same tokens");
        }
        if (cuda_result.requests[request_idx].generated_token_ids !=
            serial_result.requests[request_idx].generated_token_ids) {
          throw std::runtime_error(
              "cuda and serial packed prefill execution should generate the same tokens");
        }
      }
      if (cuda_result.iterations.empty()) {
        throw std::runtime_error("cuda batch generation should still execute iterations");
      }
      if (cuda_result.iterations[0].packed_prefill_execution_backend !=
          "group_cuda_baseline") {
        throw std::runtime_error(
            "cuda batch generation should expose the cuda packed prefill backend");
      }
      if (cuda_result.iterations[0].packed_prefill_cuda_kernel_variant != "baseline") {
        throw std::runtime_error(
            "cuda baseline batch generation should expose the baseline cuda kernel variant");
      }
      if (!cuda_result.iterations[0].packed_prefill_cuda_kernel_fallback_reason.empty()) {
        throw std::runtime_error(
            "cuda baseline batch generation should not report a fallback reason");
      }
      if (!cuda_result.iterations[0].packed_prefill_device_path_enabled) {
        throw std::runtime_error(
            "cuda batch generation should mark the device-backed packed prefill path");
      }
      if (!cuda_result.iterations[0].kv_cache_device_mirror_used) {
        throw std::runtime_error(
            "cuda batch generation should report paged kv device-mirror usage");
      }
      if (cuda_result.iterations[0].device_bytes_h2d == 0 ||
          cuda_result.iterations[0].device_bytes_d2h == 0) {
        throw std::runtime_error(
            "cuda batch generation should report positive device transfer bytes");
      }
      if (!cuda_result.iterations[0].device_transfer_bytes_are_lower_bounds) {
        throw std::runtime_error(
            "cuda batch generation should mark device transfer bytes as lower-bound estimates");
      }

      bool saw_cuda_iteration_without_packed_groups = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : cuda_result.iterations) {
        if (iteration.packed_prefill_execution_backend != "group_cuda_baseline") {
          throw std::runtime_error(
              "cuda batch generation should expose the cuda packed prefill backend on every iteration");
        }
        if (iteration.packed_prefill_group_count == 0) {
          saw_cuda_iteration_without_packed_groups = true;
          if (iteration.packed_prefill_execution_used ||
              iteration.packed_prefill_group_execution_count != 0 ||
              iteration.packed_prefill_token_count != 0 ||
              iteration.packed_prefill_cuda_kernel_variant != "not_applicable" ||
              !iteration.packed_prefill_cuda_kernel_fallback_reason.empty() ||
              iteration.packed_prefill_device_path_enabled ||
              iteration.kv_cache_device_mirror_used ||
              iteration.device_bytes_h2d != 0 ||
              iteration.device_bytes_d2h != 0 ||
              iteration.device_transfer_bytes_are_lower_bounds) {
            throw std::runtime_error(
                "cuda iterations without packed groups should expose zeroed execution and device-path fields");
          }
          continue;
        }
        if (!iteration.packed_prefill_execution_used ||
            iteration.packed_prefill_group_execution_count <= 0 ||
            iteration.packed_prefill_token_count <= 0 ||
            iteration.packed_prefill_cuda_kernel_variant != "baseline" ||
            !iteration.packed_prefill_cuda_kernel_fallback_reason.empty() ||
            !iteration.packed_prefill_device_path_enabled ||
            !iteration.kv_cache_device_mirror_used ||
            iteration.device_bytes_h2d == 0 ||
            iteration.device_bytes_d2h == 0 ||
            !iteration.device_transfer_bytes_are_lower_bounds) {
          throw std::runtime_error(
              "cuda iterations with packed groups should expose active device-path trace fields");
        }
      }
      if (!saw_cuda_iteration_without_packed_groups) {
        throw std::runtime_error(
            "expected at least one cuda iteration without packed prefill groups");
      }

      mytrue_vllm::LLMEngine cuda_auto_engine;
      cuda_auto_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::GenerationConfig cuda_auto_cfg = cuda_cfg;
      cuda_auto_cfg.packed_prefill_cuda_kernel_mode =
          mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;

      const mytrue_vllm::BatchGenerationResult cuda_auto_result =
          cuda_auto_engine.GenerateBatch(
              {short_request, long_request},
              cuda_auto_cfg,
              2,
              16);

      if (cuda_auto_result.iterations.empty()) {
        throw std::runtime_error("cuda auto batch generation should still execute iterations");
      }
      if (cuda_auto_result.iterations[0].packed_prefill_execution_backend !=
          "group_cuda_baseline") {
        throw std::runtime_error(
            "cuda auto batch generation should keep the cuda packed prefill backend");
      }

      bool saw_cuda_auto_iteration_without_packed_groups = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : cuda_auto_result.iterations) {
        if (iteration.packed_prefill_group_count == 0) {
          saw_cuda_auto_iteration_without_packed_groups = true;
          if (iteration.packed_prefill_cuda_kernel_variant != "not_applicable" ||
              !iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
            throw std::runtime_error(
                "cuda auto iterations without packed groups should keep cuda kernel telemetry empty");
          }
          continue;
        }
        if (iteration.packed_prefill_cuda_kernel_variant != "specialized") {
          throw std::runtime_error(
              "cuda auto iterations with packed groups should expose the specialized cuda kernel variant");
        }
        if (!iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
          throw std::runtime_error(
              "cuda auto iterations with supported packed groups should not report a fallback reason");
        }
      }
      if (!saw_cuda_auto_iteration_without_packed_groups) {
        throw std::runtime_error(
            "expected at least one cuda auto iteration without packed prefill groups");
      }

      mytrue_vllm::LLMEngine cuda_specialized_engine;
      cuda_specialized_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::GenerationConfig cuda_specialized_cfg = cuda_cfg;
      cuda_specialized_cfg.packed_prefill_cuda_kernel_mode =
          mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;

      const mytrue_vllm::BatchGenerationResult cuda_specialized_result =
          cuda_specialized_engine.GenerateBatch(
              {short_request, long_request},
              cuda_specialized_cfg,
              2,
              16);

      if (cuda_specialized_result.requests.size() != result.requests.size()) {
        throw std::runtime_error(
            "cuda specialized batch generation should preserve the same request count");
      }
      for (std::size_t request_idx = 0; request_idx < result.requests.size(); ++request_idx) {
        if (cuda_specialized_result.requests[request_idx].generated_token_ids !=
            result.requests[request_idx].generated_token_ids) {
          throw std::runtime_error(
              "cuda specialized packed prefill execution should generate the same tokens as the default batch path");
        }
      }

      bool saw_cuda_specialized_iteration_without_packed_groups = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration :
           cuda_specialized_result.iterations) {
        if (iteration.packed_prefill_execution_backend != "group_cuda_baseline") {
          throw std::runtime_error(
              "cuda specialized batch generation should keep the cuda packed prefill backend");
        }
        if (iteration.packed_prefill_group_count == 0) {
          saw_cuda_specialized_iteration_without_packed_groups = true;
          if (iteration.packed_prefill_cuda_kernel_variant != "not_applicable" ||
              !iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
            throw std::runtime_error(
                "cuda specialized iterations without packed groups should keep cuda kernel telemetry empty");
          }
          continue;
        }
        if (iteration.packed_prefill_cuda_kernel_variant != "specialized") {
          throw std::runtime_error(
              "cuda specialized iterations with packed groups should expose the specialized cuda kernel variant");
        }
        if (!iteration.packed_prefill_cuda_kernel_fallback_reason.empty()) {
          throw std::runtime_error(
              "cuda specialized iterations with supported packed groups should not report a fallback reason");
        }
      }
      if (!saw_cuda_specialized_iteration_without_packed_groups) {
        throw std::runtime_error(
            "expected at least one cuda specialized iteration without packed prefill groups");
      }
    }

    {
      mytrue_vllm::BatchRequestInput decode_request;
      decode_request.request_id = "decode-trace";
      decode_request.prompt_token_ids = {1, 2, 3, 4};
      decode_request.max_new_tokens = 4;

      mytrue_vllm::GenerationConfig default_cfg;
      default_cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      default_cfg.prefill_chunk_tokens = 8;

      mytrue_vllm::LLMEngine default_engine;
      default_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
      const mytrue_vllm::BatchGenerationResult default_result =
          default_engine.GenerateBatch({decode_request}, default_cfg, 1, 8);

      mytrue_vllm::GenerationConfig off_cfg = default_cfg;
      off_cfg.decode_cuda_graph_mode = mytrue_vllm::DecodeCudaGraphMode::kOff;

      mytrue_vllm::LLMEngine off_engine;
      off_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
      const mytrue_vllm::BatchGenerationResult off_result =
          off_engine.GenerateBatch({decode_request}, off_cfg, 1, 8);

      if (default_engine.gpu_worker_ == nullptr || off_engine.gpu_worker_ == nullptr) {
        throw std::runtime_error("decode trace regression should keep GPUWorker resident");
      }
      if (default_engine.gpu_worker_->decode_cuda_graph_mode() !=
          mytrue_vllm::DecodeCudaGraphMode::kAuto) {
        throw std::runtime_error(
            "default batch generation should preserve the auto decode cuda graph mode");
      }
      if (off_engine.gpu_worker_->decode_cuda_graph_mode() !=
          mytrue_vllm::DecodeCudaGraphMode::kOff) {
        throw std::runtime_error(
            "off batch generation should propagate the decode cuda graph mode");
      }
      if (default_result.requests.size() != 1 || off_result.requests.size() != 1) {
        throw std::runtime_error(
            "decode trace regression should preserve the single request result");
      }
      if (default_result.requests[0].generated_token_ids !=
          off_result.requests[0].generated_token_ids) {
        throw std::runtime_error(
            "decode cuda graph off should preserve eager default token generation");
      }

      bool saw_default_decode_only = false;
      bool saw_default_graph_warmup = false;
      bool saw_default_graph_capture = false;
      bool saw_default_graph_cache_hit = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : default_result.iterations) {
        if (iteration.batch_kind != "decode-only") {
          continue;
        }
        saw_default_decode_only = true;
        if (iteration.decode_cuda_graph_mode != "auto" ||
            iteration.decode_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "default decode-only iterations should expose auto decode graph mode and a graph key");
        }
        if (!iteration.decode_cuda_graph_used &&
            !iteration.decode_cuda_graph_cache_hit &&
            !iteration.decode_cuda_graph_captured &&
            iteration.decode_cuda_graph_fallback_reason == "warmup") {
          saw_default_graph_warmup = true;
          continue;
        }
        if (iteration.decode_cuda_graph_used &&
            !iteration.decode_cuda_graph_cache_hit &&
            iteration.decode_cuda_graph_captured &&
            iteration.decode_cuda_graph_fallback_reason.empty()) {
          saw_default_graph_capture = true;
          continue;
        }
        if (iteration.decode_cuda_graph_used &&
            iteration.decode_cuda_graph_cache_hit &&
            !iteration.decode_cuda_graph_captured &&
            iteration.decode_cuda_graph_fallback_reason.empty()) {
          saw_default_graph_cache_hit = true;
          continue;
        }
        throw std::runtime_error(
            "default decode-only iterations should expose warmup, capture, or cache-hit graph telemetry");
      }
      if (!saw_default_decode_only) {
        throw std::runtime_error(
            "default batch generation should include at least one decode-only iteration");
      }
      if (!saw_default_graph_warmup || !saw_default_graph_capture || !saw_default_graph_cache_hit) {
        throw std::runtime_error(
            "default auto mode should expose warmup, capture, and cache-hit decode graph telemetry");
      }

      bool saw_off_decode_only = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : off_result.iterations) {
        if (iteration.batch_kind != "decode-only") {
          continue;
        }
        saw_off_decode_only = true;
        if (iteration.decode_cuda_graph_mode != "off" ||
            iteration.decode_cuda_graph_used ||
            iteration.decode_cuda_graph_cache_hit ||
            iteration.decode_cuda_graph_captured ||
            !iteration.decode_cuda_graph_fallback_reason.empty() ||
            !iteration.decode_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "off decode-only iterations should expose eager decode cuda graph telemetry");
        }
      }
      if (!saw_off_decode_only) {
        throw std::runtime_error(
            "decode cuda graph off should include at least one decode-only iteration");
      }
    }

    {
      mytrue_vllm::BatchRequestInput default_mode_request;
      default_mode_request.request_id = "default-prefill-graph-mode";
      default_mode_request.prompt_token_ids = {
          1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      default_mode_request.max_new_tokens = 1;

      mytrue_vllm::GenerationConfig default_cfg;
      default_cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      default_cfg.prefill_chunk_tokens = 4;
      default_cfg.prefill_cuda_graph_mode = mytrue_vllm::PrefillCudaGraphMode::kAuto;
      default_cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kOff;

      mytrue_vllm::LLMEngine default_engine;
      default_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
      const mytrue_vllm::BatchGenerationResult default_result =
          default_engine.GenerateBatch({default_mode_request}, default_cfg, 1, 4);

      if (default_result.iterations.empty()) {
        throw std::runtime_error(
            "default batch generation should produce iteration telemetry");
      }
      bool saw_prefill_graph_warmup = false;
      bool saw_prefill_graph_capture = false;
      bool saw_prefill_graph_replay = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : default_result.iterations) {
        if (iteration.prefill_cuda_graph_mode != "auto") {
          throw std::runtime_error(
              "default batch generation should keep prefill cuda graph mode in auto");
        }
        if (iteration.packed_prefill_cuda_graph_mode != "off") {
          throw std::runtime_error(
              "default batch generation should preserve the configured packed prefill graph mode");
        }
        if (iteration.batch_kind != "prefill-only") {
          continue;
        }
        if (iteration.packed_prefill_group_count != 0) {
          throw std::runtime_error(
              "ordinary prefill graph integration should clear packed groups for prefill-only iterations");
        }
        if (iteration.prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "graphable prefill-only iterations should expose a graph key");
        }
        if (!iteration.prefill_cuda_graph_used &&
            !iteration.prefill_cuda_graph_cache_hit &&
            !iteration.prefill_cuda_graph_captured &&
            iteration.prefill_cuda_graph_fallback_reason == "warmup") {
          saw_prefill_graph_warmup = true;
        }
        if (iteration.prefill_cuda_graph_used &&
            !iteration.prefill_cuda_graph_cache_hit &&
            iteration.prefill_cuda_graph_captured &&
            iteration.prefill_cuda_graph_fallback_reason.empty()) {
          saw_prefill_graph_capture = true;
        }
        if (iteration.prefill_cuda_graph_used &&
            iteration.prefill_cuda_graph_cache_hit &&
            !iteration.prefill_cuda_graph_captured &&
            iteration.prefill_cuda_graph_fallback_reason.empty()) {
          saw_prefill_graph_replay = true;
        }
        if (iteration.packed_prefill_cuda_graph_used ||
            iteration.packed_prefill_cuda_graph_cache_hit ||
            iteration.packed_prefill_cuda_graph_captured ||
            !iteration.packed_prefill_cuda_graph_fallback_reason.empty() ||
            !iteration.packed_prefill_cuda_graph_key_repr.empty()) {
            throw std::runtime_error(
                "ordinary prefill graph integration should keep packed prefill graph telemetry eager and empty");
        }
      }
      if (!saw_prefill_graph_warmup ||
          !saw_prefill_graph_capture ||
          !saw_prefill_graph_replay) {
        throw std::runtime_error(
            "default batch generation should expose warmup, capture, and replay ordinary prefill graph iterations");
      }
    }

    {
      mytrue_vllm::BatchRequestInput left_request;
      left_request.request_id = "packed-prefill-graph-left";
      left_request.prompt_token_ids = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      left_request.max_new_tokens = 1;

      mytrue_vllm::BatchRequestInput right_request;
      right_request.request_id = "packed-prefill-graph-right";
      right_request.prompt_token_ids = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
      right_request.max_new_tokens = 1;

      mytrue_vllm::GenerationConfig packed_graph_cfg;
      packed_graph_cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      packed_graph_cfg.prefill_chunk_tokens = 4;
      packed_graph_cfg.max_new_tokens = 1;
      packed_graph_cfg.prefill_cuda_graph_mode = mytrue_vllm::PrefillCudaGraphMode::kOff;
      packed_graph_cfg.packed_prefill_execution_mode =
          mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline;
      packed_graph_cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kAuto;

      mytrue_vllm::LLMEngine packed_graph_engine;
      packed_graph_engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");
      const mytrue_vllm::BatchGenerationResult packed_graph_result =
          packed_graph_engine.GenerateBatch(
              {left_request, right_request},
              packed_graph_cfg,
              2,
              8);

      if (packed_graph_result.iterations.empty()) {
        throw std::runtime_error(
            "packed prefill graph batch generation should produce iteration telemetry");
      }
      bool saw_packed_prefill_graph_warmup = false;
      bool saw_packed_prefill_graph_capture = false;
      bool saw_packed_prefill_graph_replay = false;
      for (const mytrue_vllm::BatchIterationTrace& iteration : packed_graph_result.iterations) {
        if (iteration.batch_kind != "prefill-only" ||
            iteration.packed_prefill_group_count == 0) {
          continue;
        }
        if (iteration.packed_prefill_execution_backend != "group_cuda_baseline") {
          throw std::runtime_error(
              "packed prefill graph integration should stay on the cuda baseline backend");
        }
        if (iteration.prefill_cuda_graph_mode != "off") {
          throw std::runtime_error(
              "packed prefill graph integration should preserve ordinary prefill graph mode off");
        }
        if (iteration.packed_prefill_cuda_graph_mode != "auto" ||
            iteration.packed_prefill_cuda_graph_key_repr.empty()) {
          throw std::runtime_error(
              "graphable packed-prefill iterations should expose auto mode and a graph key");
        }
        if (!iteration.packed_prefill_execution_used ||
            !iteration.packed_prefill_device_path_enabled) {
          throw std::runtime_error(
              "graphable packed-prefill iterations should keep using the cuda device path");
        }
        if (!iteration.packed_prefill_cuda_graph_used &&
            !iteration.packed_prefill_cuda_graph_cache_hit &&
            !iteration.packed_prefill_cuda_graph_captured &&
            iteration.packed_prefill_cuda_graph_fallback_reason == "warmup") {
          saw_packed_prefill_graph_warmup = true;
        }
        if (iteration.packed_prefill_cuda_graph_used &&
            !iteration.packed_prefill_cuda_graph_cache_hit &&
            iteration.packed_prefill_cuda_graph_captured &&
            iteration.packed_prefill_cuda_graph_fallback_reason.empty()) {
          saw_packed_prefill_graph_capture = true;
        }
        if (iteration.packed_prefill_cuda_graph_used &&
            iteration.packed_prefill_cuda_graph_cache_hit &&
            !iteration.packed_prefill_cuda_graph_captured &&
            iteration.packed_prefill_cuda_graph_fallback_reason.empty()) {
          saw_packed_prefill_graph_replay = true;
        }
      }
      if (!saw_packed_prefill_graph_warmup ||
          !saw_packed_prefill_graph_capture ||
          !saw_packed_prefill_graph_replay) {
        throw std::runtime_error(
            "packed prefill graph batch generation should expose warmup, capture, and replay packed-prefill iterations");
      }
    }

    {
      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::GenerationConfig prefill_off_cfg;
      prefill_off_cfg.max_new_tokens = 1;
      prefill_off_cfg.prefill_cuda_graph_mode = mytrue_vllm::PrefillCudaGraphMode::kOff;

      bool saw_prefill_mode_error = false;
      try {
        static_cast<void>(engine.Generate({1, 2, 3, 4}, prefill_off_cfg));
      } catch (const std::runtime_error& ex) {
        const std::string message = ex.what();
        if (message.find("GenerateBatch") != std::string::npos &&
            message.find("prefill_cuda_graph_mode") != std::string::npos) {
          saw_prefill_mode_error = true;
        } else {
          throw;
        }
      }
      if (!saw_prefill_mode_error) {
        throw std::runtime_error(
            "Generate should reject prefill cuda graph mode outside the batch path");
      }

      mytrue_vllm::GenerationConfig packed_prefill_off_cfg;
      packed_prefill_off_cfg.max_new_tokens = 1;
      packed_prefill_off_cfg.packed_prefill_cuda_graph_mode =
          mytrue_vllm::PackedPrefillCudaGraphMode::kOff;

      bool saw_packed_prefill_mode_error = false;
      try {
        static_cast<void>(engine.Generate({1, 2, 3, 4}, packed_prefill_off_cfg));
      } catch (const std::runtime_error& ex) {
        const std::string message = ex.what();
        if (message.find("GenerateBatch") != std::string::npos &&
            message.find("packed_prefill_cuda_graph_mode") != std::string::npos) {
          saw_packed_prefill_mode_error = true;
        } else {
          throw;
        }
      }
      if (!saw_packed_prefill_mode_error) {
        throw std::runtime_error(
            "Generate should reject packed prefill cuda graph mode outside the batch path");
      }
    }

    {
      class RecordingObserver final : public mytrue_vllm::BatchGenerationObserver {
       public:
        void OnRequestEvent(const mytrue_vllm::BatchRequestEvent& event) override {
          events.push_back(event);
        }

        std::vector<mytrue_vllm::BatchRequestEvent> events;
      };

      mytrue_vllm::LLMEngine engine;
      engine.LoadModel("mytrue_vllm/tests/fixtures/toy_qwen");

      mytrue_vllm::BatchRequestInput request;
      request.request_id = "eventful";
      request.prompt_token_ids = {1, 2, 3, 4};
      request.max_new_tokens = 2;
      request.arrival_iteration = 0;

      mytrue_vllm::GenerationConfig cfg;
      cfg.kv_cache_backend_type = mytrue_vllm::KVCacheBackendType::kPaged;
      cfg.prefill_chunk_tokens = 8;

      RecordingObserver observer;
      const mytrue_vllm::BatchGenerationResult result = engine.GenerateBatch(
          {request},
          cfg,
          1,
          8,
          &observer);

      if (result.requests.size() != 1 || result.requests[0].generated_token_ids.size() != 2) {
        throw std::runtime_error("observer batch should still produce ordinary request results");
      }
      if (observer.events.size() < 3) {
        throw std::runtime_error("observer should receive admitted, token, and finished events");
      }
      if (observer.events.front().request_id != "eventful" ||
          observer.events.front().phase != "admitted") {
        throw std::runtime_error("observer should receive an admitted event first");
      }
      if (observer.events.back().phase != "finished") {
        throw std::runtime_error("observer should receive a finished event last");
      }

      bool saw_prefill_event = false;
      bool saw_decode_event = false;
      for (const mytrue_vllm::BatchRequestEvent& event : observer.events) {
        if (event.phase == "prefill") {
          saw_prefill_event = true;
          if (event.emitted_token_id < 0) {
            throw std::runtime_error("prefill token event should include an emitted token id");
          }
        }
        if (event.phase == "decode") {
          saw_decode_event = true;
          if (event.generated_token_count <= 0) {
            throw std::runtime_error("decode token event should include generated token count");
          }
        }
      }
      if (!saw_prefill_event || !saw_decode_event) {
        throw std::runtime_error(
            "observer should receive both prefill and decode token events for a mixed request");
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "test_llm_engine_batch failed: " << ex.what() << '\n';
    return 1;
  }

  return 0;
}
