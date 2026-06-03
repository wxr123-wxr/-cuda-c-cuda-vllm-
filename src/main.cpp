#include <cstdint>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>

#include "engine/llm_engine.h"

namespace {

mytrue_vllm::KVCacheBackendType ParseKVCacheBackendType(const std::string& value) {
  if (value == "continuous") {
    return mytrue_vllm::KVCacheBackendType::kContinuous;
  }
  if (value == "paged") {
    return mytrue_vllm::KVCacheBackendType::kPaged;
  }
  throw std::runtime_error("unsupported kv cache backend: " + value);
}

mytrue_vllm::PackedPrefillExecutionMode ParsePackedPrefillExecutionMode(
    const std::string& value) {
  if (value == "serial") {
    return mytrue_vllm::PackedPrefillExecutionMode::kSerialChunkReuse;
  }
  if (value == "group") {
    return mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath;
  }
  if (value == "cuda") {
    return mytrue_vllm::PackedPrefillExecutionMode::kGroupCudaBaseline;
  }
  throw std::runtime_error("unsupported packed prefill execution mode: " + value);
}

mytrue_vllm::PackedPrefillCudaKernelMode ParsePackedPrefillCudaKernelMode(
    const std::string& value) {
  if (value == "baseline") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
  }
  if (value == "auto") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kAuto;
  }
  if (value == "specialized") {
    return mytrue_vllm::PackedPrefillCudaKernelMode::kSpecialized;
  }
  throw std::runtime_error("unsupported packed prefill cuda kernel mode: " + value);
}

mytrue_vllm::DecodeCudaGraphMode ParseDecodeCudaGraphMode(
    const std::string& value) {
  if (value == "off") {
    return mytrue_vllm::DecodeCudaGraphMode::kOff;
  }
  if (value == "auto") {
    return mytrue_vllm::DecodeCudaGraphMode::kAuto;
  }
  if (value == "force") {
    return mytrue_vllm::DecodeCudaGraphMode::kForce;
  }
  throw std::runtime_error("unsupported decode cuda graph mode: " + value);
}

mytrue_vllm::PrefillCudaGraphMode ParsePrefillCudaGraphMode(
    const std::string& value) {
  if (value == "off") {
    return mytrue_vllm::PrefillCudaGraphMode::kOff;
  }
  if (value == "auto") {
    return mytrue_vllm::PrefillCudaGraphMode::kAuto;
  }
  if (value == "force") {
    return mytrue_vllm::PrefillCudaGraphMode::kForce;
  }
  throw std::runtime_error("unsupported prefill cuda graph mode: " + value);
}

mytrue_vllm::PackedPrefillCudaGraphMode ParsePackedPrefillCudaGraphMode(
    const std::string& value) {
  if (value == "off") {
    return mytrue_vllm::PackedPrefillCudaGraphMode::kOff;
  }
  if (value == "auto") {
    return mytrue_vllm::PackedPrefillCudaGraphMode::kAuto;
  }
  if (value == "force") {
    return mytrue_vllm::PackedPrefillCudaGraphMode::kForce;
  }
  throw std::runtime_error(
      "unsupported packed prefill cuda graph mode: " + value);
}

enum class CudaProfilerRangeMode {
  kOff,
  kGeneration,
};

CudaProfilerRangeMode ParseCudaProfilerRangeMode(const std::string& value) {
  if (value == "off") {
    return CudaProfilerRangeMode::kOff;
  }
  if (value == "generation") {
    return CudaProfilerRangeMode::kGeneration;
  }
  throw std::runtime_error("unsupported cuda profiler range mode: " + value);
}

class ScopedCudaProfilerRange {
 public:
  explicit ScopedCudaProfilerRange(CudaProfilerRangeMode mode) {
    if (mode != CudaProfilerRangeMode::kGeneration) {
      return;
    }
    const cudaError_t status = cudaProfilerStart();
    if (status != cudaSuccess) {
      throw std::runtime_error(
          std::string("cudaProfilerStart failed: ") + cudaGetErrorString(status));
    }
    enabled_ = true;
  }

  ~ScopedCudaProfilerRange() {
    if (!enabled_) {
      return;
    }
    cudaProfilerStop();
  }

 private:
  bool enabled_ = false;
};

std::string ReadAllText(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("failed to open file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

std::vector<std::int32_t> ParseTokenIds(const std::string& path) {
  const std::string text = ReadAllText(path);
  const std::regex token_pattern("\"token_ids\"\\s*:\\s*\\[([^\\]]*)\\]");
  std::smatch match;
  if (!std::regex_search(text, match, token_pattern)) {
    throw std::runtime_error("failed to parse token_ids from: " + path);
  }

  std::vector<std::int32_t> token_ids;
  std::stringstream ss(match[1].str());
  std::string item;
  while (std::getline(ss, item, ',')) {
    std::stringstream item_stream(item);
    std::int32_t token_id = 0;
    if (item_stream >> token_id) {
      token_ids.push_back(token_id);
    }
  }
  return token_ids;
}

std::vector<std::int32_t> ParseInt32List(const std::string& text) {
  std::vector<std::int32_t> values;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    std::stringstream item_stream(item);
    std::int32_t value = 0;
    if (item_stream >> value) {
      values.push_back(value);
    }
  }
  return values;
}

std::vector<mytrue_vllm::BatchRequestInput> ParseBatchRequestsText(
    const std::string& text) {
  const std::regex request_pattern(
      "\\{[^\\{\\}]*\"request_id\"\\s*:\\s*\"([^\"]+)\"[^\\{\\}]*"
      "\"token_ids\"\\s*:\\s*\\[([^\\]]*)\\][^\\{\\}]*"
      "\"max_new_tokens\"\\s*:\\s*(-?\\d+)"
      "(?:[^\\{\\}]*\"arrival_iteration\"\\s*:\\s*(\\d+))?[^\\{\\}]*\\}");

  std::vector<mytrue_vllm::BatchRequestInput> requests;
  for (std::sregex_iterator it(text.begin(), text.end(), request_pattern), end; it != end; ++it) {
    mytrue_vllm::BatchRequestInput request;
    request.request_id = (*it)[1].str();
    request.prompt_token_ids = ParseInt32List((*it)[2].str());
    request.max_new_tokens = std::stoi((*it)[3].str());
    if ((*it)[4].matched) {
      request.arrival_iteration = std::stoi((*it)[4].str());
    }
    requests.push_back(std::move(request));
  }

  if (requests.empty()) {
    throw std::runtime_error("failed to parse requests from batch command");
  }
  return requests;
}

std::vector<mytrue_vllm::BatchRequestInput> ParseBatchRequests(
    const std::string& path) {
  return ParseBatchRequestsText(ReadAllText(path));
}

std::string ParseQuotedStringField(
    const std::string& text,
    const std::string& field_name) {
  const std::regex pattern(
      "\"" + field_name + "\"\\s*:\\s*\"([^\"]+)\"");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    throw std::runtime_error("failed to parse string field: " + field_name);
  }
  return match[1].str();
}

std::int32_t ParseIntField(
    const std::string& text,
    const std::string& field_name) {
  const std::regex pattern(
      "\"" + field_name + "\"\\s*:\\s*(-?\\d+)");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    throw std::runtime_error("failed to parse int field: " + field_name);
  }
  return std::stoi(match[1].str());
}

bool ContainsJsonType(const std::string& text, const std::string& type_name) {
  const std::regex pattern(
      "\"type\"\\s*:\\s*\"" + type_name + "\"");
  return std::regex_search(text, pattern);
}

std::string EscapeJsonString(const std::string& value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (const char ch : value) {
    switch (ch) {
      case '\\':
        escaped += "\\\\";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        escaped += ch;
        break;
    }
  }
  return escaped;
}

class JsonlBatchObserver final : public mytrue_vllm::BatchGenerationObserver {
 public:
  explicit JsonlBatchObserver(std::ostream& os) : os_(os) {}

  void OnRequestEvent(const mytrue_vllm::BatchRequestEvent& event) override {
    os_ << "{"
        << "\"request_id\":\"" << EscapeJsonString(event.request_id) << "\","
        << "\"phase\":\"" << EscapeJsonString(event.phase) << "\","
        << "\"iteration\":" << event.iteration << ","
        << "\"emitted_token_id\":" << event.emitted_token_id << ","
        << "\"generated_token_count\":" << event.generated_token_count << ","
        << "\"kv_cache_seq_len\":" << event.kv_cache_seq_len << ","
        << "\"event_time_us\":" << event.event_time_us
        << "}\n";
    os_.flush();
  }

 private:
  std::ostream& os_;
};

struct ResidentSubmitBatchCommand {
  std::string batch_id;
  std::int32_t max_running_requests = 1;
  std::int32_t max_batch_tokens = 0;
  std::int32_t prefill_chunk_tokens = 0;
  mytrue_vllm::KVCacheBackendType kv_cache_backend_type =
      mytrue_vllm::KVCacheBackendType::kPaged;
  std::vector<mytrue_vllm::BatchRequestInput> requests;
};

ResidentSubmitBatchCommand ParseResidentSubmitBatchCommand(
    const std::string& line) {
  if (!ContainsJsonType(line, "submit_batch")) {
    throw std::runtime_error("resident worker only accepts submit_batch commands");
  }

  ResidentSubmitBatchCommand command;
  command.batch_id = ParseQuotedStringField(line, "batch_id");
  command.max_running_requests = ParseIntField(line, "max_running_requests");
  command.max_batch_tokens = ParseIntField(line, "max_batch_tokens");
  command.prefill_chunk_tokens = ParseIntField(line, "prefill_chunk_tokens");
  command.kv_cache_backend_type = ParseKVCacheBackendType(
      ParseQuotedStringField(line, "kv_cache_backend"));
  command.requests = ParseBatchRequestsText(line);
  return command;
}

class ResidentJsonlBatchObserver final : public mytrue_vllm::BatchGenerationObserver {
 public:
  ResidentJsonlBatchObserver(std::ostream& os, std::string batch_id)
      : os_(os), batch_id_(std::move(batch_id)) {}

  void OnRequestEvent(const mytrue_vllm::BatchRequestEvent& event) override {
    os_ << "{"
        << "\"type\":\"request_event\","
        << "\"batch_id\":\"" << EscapeJsonString(batch_id_) << "\","
        << "\"request_id\":\"" << EscapeJsonString(event.request_id) << "\","
        << "\"phase\":\"" << EscapeJsonString(event.phase) << "\","
        << "\"iteration\":" << event.iteration << ","
        << "\"emitted_token_id\":" << event.emitted_token_id << ","
        << "\"generated_token_count\":" << event.generated_token_count << ","
        << "\"kv_cache_seq_len\":" << event.kv_cache_seq_len << ","
        << "\"event_time_us\":" << event.event_time_us
        << "}\n";
    os_.flush();
  }

 private:
  std::ostream& os_;
  std::string batch_id_;
};

void WriteWorkerReadyMessage(std::ostream& os) {
  os << "{\"type\":\"worker_ready\",\"worker_pid\":0}\n";
  os.flush();
}

void WriteBatchStartedMessage(std::ostream& os, const std::string& batch_id) {
  os << "{\"type\":\"batch_started\",\"batch_id\":\""
     << EscapeJsonString(batch_id) << "\"}\n";
  os.flush();
}

void WriteBatchFailedMessage(
    std::ostream& os,
    const std::string& batch_id,
    const std::string& error) {
  os << "{\"type\":\"batch_failed\",\"batch_id\":\""
     << EscapeJsonString(batch_id)
     << "\",\"error\":\"" << EscapeJsonString(error) << "\"}\n";
  os.flush();
}

void WriteWorkerFatalMessage(std::ostream& os, const std::string& error) {
  os << "{\"type\":\"worker_fatal\",\"error\":\""
     << EscapeJsonString(error) << "\"}\n";
  os.flush();
}

void WriteResidentBatchFinishedMessage(
    std::ostream& os,
    const std::string& batch_id,
    const mytrue_vllm::BatchGenerationResult& result) {
  os << "{\"type\":\"batch_finished\",\"batch_id\":\""
     << EscapeJsonString(batch_id)
     << "\",\"result\":{\"requests\":[";
  for (std::size_t request_idx = 0; request_idx < result.requests.size(); ++request_idx) {
    const auto& request = result.requests[request_idx];
    os << "{"
       << "\"request_id\":\"" << EscapeJsonString(request.request_id) << "\","
       << "\"generated_token_ids\":[";
    for (std::size_t token_idx = 0; token_idx < request.generated_token_ids.size();
         ++token_idx) {
      os << request.generated_token_ids[token_idx];
      if (token_idx + 1 != request.generated_token_ids.size()) {
        os << ",";
      }
    }
    os << "],\"validation\":{"
       << "\"admitted\":" << (request.validation.admitted ? "true" : "false") << ","
       << "\"admission_time_us\":" << request.validation.admission_time_us << ","
       << "\"first_token_time_us\":" << request.validation.first_token_time_us << ","
       << "\"finish_time_us\":" << request.validation.finish_time_us << ","
       << "\"ttft_us\":" << request.validation.ttft_us << ","
       << "\"tpot_us\":" << request.validation.tpot_us << ","
       << "\"generated_token_count\":" << request.validation.generated_token_count
       << "}}";
    if (request_idx + 1 != result.requests.size()) {
      os << ",";
    }
  }
  os << "]}}\n";
  os.flush();
}

int RunResidentWorker(
    mytrue_vllm::LLMEngine& engine,
    const mytrue_vllm::GenerationConfig& base_cfg) {
  WriteWorkerReadyMessage(std::cout);
  for (std::string line; std::getline(std::cin, line);) {
    if (line.empty()) {
      continue;
    }
    if (ContainsJsonType(line, "shutdown")) {
      return 0;
    }

    std::string batch_id = "unknown";
    try {
      const ResidentSubmitBatchCommand command =
          ParseResidentSubmitBatchCommand(line);
      batch_id = command.batch_id;
      WriteBatchStartedMessage(std::cout, batch_id);

      mytrue_vllm::GenerationConfig cfg = base_cfg;
      cfg.prefill_chunk_tokens = command.prefill_chunk_tokens;
      cfg.kv_cache_backend_type = command.kv_cache_backend_type;

      ResidentJsonlBatchObserver observer(std::cout, batch_id);
      const mytrue_vllm::BatchGenerationResult result = engine.GenerateBatch(
          command.requests,
          cfg,
          command.max_running_requests,
          command.max_batch_tokens,
          &observer);
      WriteResidentBatchFinishedMessage(std::cout, batch_id, result);
    } catch (const std::exception& ex) {
      try {
        batch_id = ParseQuotedStringField(line, "batch_id");
      } catch (const std::exception&) {
      }
      WriteBatchFailedMessage(std::cout, batch_id, ex.what());
    }
  }
  return 0;
}

void WriteStepsJson(
    const std::string& path,
    const mytrue_vllm::GenerationResult& result) {
  std::ofstream ofs(path);
  if (!ofs) {
    throw std::runtime_error("failed to open output json: " + path);
  }

  ofs << "{\n  \"generated_token_ids\": [";
  for (std::size_t idx = 0; idx < result.generated_token_ids.size(); ++idx) {
    ofs << result.generated_token_ids[idx];
    if (idx + 1 != result.generated_token_ids.size()) {
      ofs << ", ";
    }
  }
  ofs << "],\n";
  ofs << "  \"steps\": [\n";
  for (std::size_t idx = 0; idx < result.steps.size(); ++idx) {
    const auto& step = result.steps[idx];
    ofs << "    {\n";
    ofs << "      \"step\": " << step.step << ",\n";
    ofs << "      \"mode\": \"" << step.mode << "\",\n";
    ofs << "      \"argmax_token_id\": " << step.argmax_token_id << ",\n";
    ofs << "      \"processed_tokens\": " << step.processed_tokens << ",\n";
    ofs << "      \"kv_cache_seq_len\": " << step.kv_cache_seq_len << ",\n";
    ofs << "      \"kv_cache_logical_block_count\": " << step.kv_cache_logical_block_count
        << ",\n";
    ofs << "      \"attention_backend\": \"" << step.attention_backend << "\"\n";
    ofs << "    }";
    if (idx + 1 != result.steps.size()) {
      ofs << ",";
    }
    ofs << "\n";
  }
  ofs << "  ]\n}\n";
}

void WriteBatchStepsJson(
    const std::string& path,
    const mytrue_vllm::BatchGenerationResult& result) {
  std::ofstream ofs(path);
  if (!ofs) {
    throw std::runtime_error("failed to open output json: " + path);
  }

  auto write_int_list = [&](const std::vector<std::int32_t>& values) {
    for (std::size_t idx = 0; idx < values.size(); ++idx) {
      ofs << values[idx];
      if (idx + 1 != values.size()) {
        ofs << ", ";
      }
    }
  };

  ofs << "{\n  \"requests\": [\n";
  for (std::size_t request_idx = 0; request_idx < result.requests.size(); ++request_idx) {
    const auto& request = result.requests[request_idx];
    ofs << "    {\n";
    ofs << "      \"request_id\": \"" << request.request_id << "\",\n";
    ofs << "      \"generated_token_ids\": [";
    for (std::size_t token_idx = 0; token_idx < request.generated_token_ids.size(); ++token_idx) {
      ofs << request.generated_token_ids[token_idx];
      if (token_idx + 1 != request.generated_token_ids.size()) {
        ofs << ", ";
      }
    }
    ofs << "],\n";
    ofs << "      \"steps\": [\n";
    for (std::size_t step_idx = 0; step_idx < request.steps.size(); ++step_idx) {
      const auto& step = request.steps[step_idx];
      ofs << "        {\n";
      ofs << "          \"step\": " << step.step << ",\n";
      ofs << "          \"mode\": \"" << step.mode << "\",\n";
      ofs << "          \"argmax_token_id\": " << step.argmax_token_id << ",\n";
      ofs << "          \"processed_tokens\": " << step.processed_tokens << ",\n";
      ofs << "          \"kv_cache_seq_len\": " << step.kv_cache_seq_len << ",\n";
      ofs << "          \"kv_cache_logical_block_count\": "
          << step.kv_cache_logical_block_count << ",\n";
      ofs << "          \"attention_backend\": \"" << step.attention_backend << "\"\n";
      ofs << "        }";
      if (step_idx + 1 != request.steps.size()) {
        ofs << ",";
      }
      ofs << "\n";
    }
    ofs << "      ],\n";
    ofs << "      \"validation\": {\n";
    ofs << "        \"admitted\": "
        << (request.validation.admitted ? "true" : "false") << ",\n";
    ofs << "        \"admission_time_us\": " << request.validation.admission_time_us << ",\n";
    ofs << "        \"first_token_time_us\": " << request.validation.first_token_time_us
        << ",\n";
    ofs << "        \"finish_time_us\": " << request.validation.finish_time_us << ",\n";
    ofs << "        \"ttft_us\": " << request.validation.ttft_us << ",\n";
    ofs << "        \"tpot_us\": " << request.validation.tpot_us << ",\n";
    ofs << "        \"generated_token_count\": "
        << request.validation.generated_token_count << "\n";
    ofs << "      }\n";
    ofs << "    }";
    if (request_idx + 1 != result.requests.size()) {
      ofs << ",";
    }
    ofs << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"iterations\": [\n";
  for (std::size_t iteration_idx = 0; iteration_idx < result.iterations.size(); ++iteration_idx) {
    const auto& iteration = result.iterations[iteration_idx];
    ofs << "    {\n";
    ofs << "      \"iteration\": " << iteration.iteration << ",\n";
    ofs << "      \"batch_kind\": \"" << iteration.batch_kind << "\",\n";
    ofs << "      \"decode_request_ids\": [";
    for (std::size_t decode_idx = 0; decode_idx < iteration.decode_request_ids.size();
         ++decode_idx) {
      ofs << "\"" << iteration.decode_request_ids[decode_idx] << "\"";
      if (decode_idx + 1 != iteration.decode_request_ids.size()) {
        ofs << ", ";
      }
    }
    ofs << "],\n";
    ofs << "      \"decode_metadata_traces\": [\n";
    for (std::size_t trace_idx = 0; trace_idx < iteration.decode_metadata_traces.size();
         ++trace_idx) {
      const auto& trace = iteration.decode_metadata_traces[trace_idx];
      ofs << "        {\n";
      ofs << "          \"request_id\": \"" << trace.request_id << "\",\n";
      ofs << "          \"predicted_query_position\": " << trace.predicted_query_position
          << ",\n";
      ofs << "          \"predicted_kv_seq_len\": " << trace.predicted_kv_seq_len << ",\n";
      ofs << "          \"predicted_block_table\": [";
      write_int_list(trace.predicted_block_table);
      ofs << "],\n";
      ofs << "          \"actual_query_position\": " << trace.actual_query_position << ",\n";
      ofs << "          \"actual_kv_seq_len\": " << trace.actual_kv_seq_len << ",\n";
      ofs << "          \"actual_block_table\": [";
      write_int_list(trace.actual_block_table);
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
    ofs << "      \"prefill_chunks\": [\n";
    for (std::size_t chunk_idx = 0; chunk_idx < iteration.prefill_chunks.size(); ++chunk_idx) {
      const auto& chunk = iteration.prefill_chunks[chunk_idx];
      ofs << "        {\n";
      ofs << "          \"request_id\": \"" << chunk.request_id << "\",\n";
      ofs << "          \"chunk_start\": " << chunk.chunk_start << ",\n";
      ofs << "          \"chunk_end\": " << chunk.chunk_end << ",\n";
      ofs << "          \"prefill_mode\": \"" << chunk.prefill_mode << "\",\n";
      ofs << "          \"physical_blocks\": [";
      write_int_list(chunk.physical_blocks);
      ofs << "]\n";
      ofs << "        }";
      if (chunk_idx + 1 != iteration.prefill_chunks.size()) {
        ofs << ",";
      }
      ofs << "\n";
    }
    ofs << "      ],\n";
    ofs << "      \"released_blocks\": [\n";
    for (std::size_t release_idx = 0; release_idx < iteration.released_blocks.size();
         ++release_idx) {
      const auto& release = iteration.released_blocks[release_idx];
      ofs << "        {\n";
      ofs << "          \"request_id\": \"" << release.request_id << "\",\n";
      ofs << "          \"physical_blocks\": [";
      write_int_list(release.physical_blocks);
      ofs << "]\n";
      ofs << "        }";
      if (release_idx + 1 != iteration.released_blocks.size()) {
        ofs << ",";
      }
      ofs << "\n";
    }
    ofs << "      ],\n";
    ofs << "      \"iteration_execute_start_us\": "
        << iteration.iteration_execute_start_us << ",\n";
    ofs << "      \"iteration_execute_end_us\": "
        << iteration.iteration_execute_end_us << ",\n";
    ofs << "      \"iteration_execute_duration_us\": "
        << iteration.iteration_execute_duration_us << ",\n";
    ofs << "      \"paged_kv_active_physical_block_count\": "
        << iteration.paged_kv_active_physical_block_count << ",\n";
    ofs << "      \"paged_kv_active_block_capacity_tokens\": "
        << iteration.paged_kv_active_block_capacity_tokens << ",\n";
    ofs << "      \"paged_kv_live_token_count\": "
        << iteration.paged_kv_live_token_count << ",\n";
    ofs << "      \"paged_kv_slack_token_count\": "
        << iteration.paged_kv_slack_token_count << ",\n";
    ofs << "      \"metadata_bytes\": " << iteration.metadata_bytes << ",\n";
    ofs << "      \"metadata_copy_count\": " << iteration.metadata_copy_count << ",\n";
    ofs << "      \"device_buffer_resized\": "
        << (iteration.device_buffer_resized ? "true" : "false") << ",\n";
    ofs << "      \"decode_request_count\": " << iteration.decode_request_count << ",\n";
    ofs << "      \"prefill_chunk_count\": " << iteration.prefill_chunk_count << ",\n";
    ofs << "      \"full_prefill_count\": " << iteration.full_prefill_count << ",\n";
    ofs << "      \"chunked_prefill_count\": " << iteration.chunked_prefill_count << ",\n";
    ofs << "      \"packed_prefill_execution_used\": "
        << (iteration.packed_prefill_execution_used ? "true" : "false") << ",\n";
    ofs << "      \"packed_prefill_group_execution_count\": "
        << iteration.packed_prefill_group_execution_count << ",\n";
    ofs << "      \"packed_prefill_execution_backend\": \""
        << iteration.packed_prefill_execution_backend << "\",\n";
    ofs << "      \"packed_prefill_cuda_kernel_variant\": \""
        << iteration.packed_prefill_cuda_kernel_variant << "\",\n";
    ofs << "      \"packed_prefill_cuda_kernel_fallback_reason\": \""
        << iteration.packed_prefill_cuda_kernel_fallback_reason << "\",\n";
    ofs << "      \"packed_prefill_device_path_enabled\": "
        << (iteration.packed_prefill_device_path_enabled ? "true" : "false") << ",\n";
    ofs << "      \"kv_cache_device_mirror_used\": "
        << (iteration.kv_cache_device_mirror_used ? "true" : "false") << ",\n";
    ofs << "      \"device_bytes_h2d\": " << iteration.device_bytes_h2d << ",\n";
    ofs << "      \"device_bytes_d2h\": " << iteration.device_bytes_d2h << ",\n";
    ofs << "      \"device_transfer_bytes_are_lower_bounds\": "
        << (iteration.device_transfer_bytes_are_lower_bounds ? "true" : "false") << ",\n";
    ofs << "      \"packed_prefill_token_count\": "
        << iteration.packed_prefill_token_count << ",\n";
    ofs << "      \"packed_prefill_group_count\": "
        << iteration.packed_prefill_group_count << ",\n";
    ofs << "      \"packed_prefill_segment_count\": "
        << iteration.packed_prefill_segment_count << ",\n";
    ofs << "      \"decode_cuda_graph_mode\": \""
        << iteration.decode_cuda_graph_mode << "\",\n";
    ofs << "      \"decode_cuda_graph_used\": "
        << (iteration.decode_cuda_graph_used ? "true" : "false") << ",\n";
    ofs << "      \"decode_cuda_graph_cache_hit\": "
        << (iteration.decode_cuda_graph_cache_hit ? "true" : "false") << ",\n";
    ofs << "      \"decode_cuda_graph_captured\": "
        << (iteration.decode_cuda_graph_captured ? "true" : "false") << ",\n";
    ofs << "      \"decode_cuda_graph_fallback_reason\": \""
        << iteration.decode_cuda_graph_fallback_reason << "\",\n";
    ofs << "      \"decode_cuda_graph_key_repr\": \""
        << iteration.decode_cuda_graph_key_repr << "\",\n";
    ofs << "      \"prefill_cuda_graph_mode\": \""
        << iteration.prefill_cuda_graph_mode << "\",\n";
    ofs << "      \"prefill_cuda_graph_used\": "
        << (iteration.prefill_cuda_graph_used ? "true" : "false") << ",\n";
    ofs << "      \"prefill_cuda_graph_cache_hit\": "
        << (iteration.prefill_cuda_graph_cache_hit ? "true" : "false")
        << ",\n";
    ofs << "      \"prefill_cuda_graph_captured\": "
        << (iteration.prefill_cuda_graph_captured ? "true" : "false")
        << ",\n";
    ofs << "      \"prefill_cuda_graph_fallback_reason\": \""
        << iteration.prefill_cuda_graph_fallback_reason << "\",\n";
    ofs << "      \"prefill_cuda_graph_key_repr\": \""
        << iteration.prefill_cuda_graph_key_repr << "\",\n";
    ofs << "      \"packed_prefill_cuda_graph_mode\": \""
        << iteration.packed_prefill_cuda_graph_mode << "\",\n";
    ofs << "      \"packed_prefill_cuda_graph_used\": "
        << (iteration.packed_prefill_cuda_graph_used ? "true" : "false")
        << ",\n";
    ofs << "      \"packed_prefill_cuda_graph_cache_hit\": "
        << (iteration.packed_prefill_cuda_graph_cache_hit ? "true" : "false")
        << ",\n";
    ofs << "      \"packed_prefill_cuda_graph_captured\": "
        << (iteration.packed_prefill_cuda_graph_captured ? "true" : "false")
        << ",\n";
    ofs << "      \"packed_prefill_cuda_graph_fallback_reason\": \""
        << iteration.packed_prefill_cuda_graph_fallback_reason << "\",\n";
    ofs << "      \"packed_prefill_cuda_graph_key_repr\": \""
        << iteration.packed_prefill_cuda_graph_key_repr << "\",\n";
    ofs << "      \"packed_prefill_groups\": [\n";
    for (std::size_t group_idx = 0; group_idx < iteration.packed_prefill_groups.size();
         ++group_idx) {
      const auto& group = iteration.packed_prefill_groups[group_idx];
      ofs << "        {\n";
      ofs << "          \"packed_token_count\": " << group.packed_token_count << ",\n";
      ofs << "          \"segments\": [\n";
      for (std::size_t segment_idx = 0; segment_idx < group.segments.size(); ++segment_idx) {
        const auto& segment = group.segments[segment_idx];
        ofs << "            {\n";
        ofs << "              \"request_id\": \"" << segment.request_id << "\",\n";
        ofs << "              \"chunk_start\": " << segment.chunk_start << ",\n";
        ofs << "              \"chunk_end\": " << segment.chunk_end << ",\n";
        ofs << "              \"packed_token_begin\": "
            << segment.packed_token_begin << ",\n";
        ofs << "              \"packed_token_end\": " << segment.packed_token_end << "\n";
        ofs << "            }";
        if (segment_idx + 1 != group.segments.size()) {
          ofs << ",";
        }
        ofs << "\n";
      }
      ofs << "          ]\n";
      ofs << "        }";
      if (group_idx + 1 != iteration.packed_prefill_groups.size()) {
        ofs << ",";
      }
      ofs << "\n";
    }
    ofs << "      ],\n";
    ofs << "      \"total_token_count\": " << iteration.total_token_count << "\n";
    ofs << "    }";
    if (iteration_idx + 1 != result.iterations.size()) {
      ofs << ",";
    }
    ofs << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"validation_summary\": {\n";
  ofs << "    \"batch_start_time_us\": " << result.validation_summary.batch_start_time_us
      << ",\n";
  ofs << "    \"batch_end_time_us\": " << result.validation_summary.batch_end_time_us
      << ",\n";
  ofs << "    \"batch_duration_us\": " << result.validation_summary.batch_duration_us
      << ",\n";
  ofs << "    \"block_tokens\": " << result.validation_summary.block_tokens << ",\n";
  ofs << "    \"total_block_count\": " << result.validation_summary.total_block_count
      << ",\n";
  ofs << "    \"peak_active_physical_block_count\": "
      << result.validation_summary.peak_active_physical_block_count << ",\n";
  ofs << "    \"peak_active_block_capacity_tokens\": "
      << result.validation_summary.peak_active_block_capacity_tokens << ",\n";
  ofs << "    \"peak_live_token_count\": "
      << result.validation_summary.peak_live_token_count << ",\n";
  ofs << "    \"peak_slack_token_count\": "
      << result.validation_summary.peak_slack_token_count << ",\n";
  ofs << "    \"final_free_block_count\": "
      << result.validation_summary.final_free_block_count << ",\n";
  ofs << "    \"runtime_block_allocation_count\": "
      << result.validation_summary.runtime_block_allocation_count << "\n";
  ofs << "  }\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir;
    std::string tokens_json;
    std::string requests_json;
    std::string dump_steps_json;
    std::string stream_events_jsonl_path;
    bool resident_worker_stdio = false;
    std::int32_t max_new_tokens = 0;
    std::int32_t max_running_requests = 1;
    std::int32_t max_batch_tokens = 0;
    std::int32_t prefill_chunk_tokens = 0;
    mytrue_vllm::KVCacheBackendType kv_cache_backend_type =
        mytrue_vllm::KVCacheBackendType::kPaged;
    mytrue_vllm::PackedPrefillExecutionMode packed_prefill_execution_mode =
        mytrue_vllm::PackedPrefillExecutionMode::kGroupPrefillMath;
    mytrue_vllm::PackedPrefillCudaKernelMode packed_prefill_cuda_kernel_mode =
        mytrue_vllm::PackedPrefillCudaKernelMode::kBaseline;
    mytrue_vllm::DecodeCudaGraphMode decode_cuda_graph_mode =
        mytrue_vllm::DecodeCudaGraphMode::kAuto;
    mytrue_vllm::PrefillCudaGraphMode prefill_cuda_graph_mode =
        mytrue_vllm::PrefillCudaGraphMode::kAuto;
    mytrue_vllm::PackedPrefillCudaGraphMode packed_prefill_cuda_graph_mode =
        mytrue_vllm::PackedPrefillCudaGraphMode::kAuto;
    CudaProfilerRangeMode cuda_profiler_range_mode = CudaProfilerRangeMode::kOff;

    for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
      const std::string arg = argv[arg_idx];
      auto take_value = [&](const char* flag_name) -> std::string {
        if (arg_idx + 1 >= argc) {
          throw std::runtime_error(std::string("missing value for ") + flag_name);
        }
        return argv[++arg_idx];
      };

      if (arg == "--model-dir") {
        model_dir = take_value("--model-dir");
      } else if (arg == "--tokens-json") {
        tokens_json = take_value("--tokens-json");
      } else if (arg == "--requests-json") {
        requests_json = take_value("--requests-json");
      } else if (arg == "--max-new-tokens") {
        max_new_tokens = std::stoi(take_value("--max-new-tokens"));
      } else if (arg == "--max-running-requests") {
        max_running_requests = std::stoi(take_value("--max-running-requests"));
      } else if (arg == "--max-batch-tokens") {
        max_batch_tokens = std::stoi(take_value("--max-batch-tokens"));
      } else if (arg == "--prefill-chunk-tokens") {
        prefill_chunk_tokens = std::stoi(take_value("--prefill-chunk-tokens"));
      } else if (arg == "--kv-cache-backend") {
        kv_cache_backend_type = ParseKVCacheBackendType(take_value("--kv-cache-backend"));
      } else if (arg == "--packed-prefill-execution-mode") {
        packed_prefill_execution_mode = ParsePackedPrefillExecutionMode(
            take_value("--packed-prefill-execution-mode"));
      } else if (arg == "--packed-prefill-cuda-kernel-mode") {
        packed_prefill_cuda_kernel_mode = ParsePackedPrefillCudaKernelMode(
            take_value("--packed-prefill-cuda-kernel-mode"));
      } else if (arg == "--decode-cuda-graph-mode") {
        decode_cuda_graph_mode = ParseDecodeCudaGraphMode(
            take_value("--decode-cuda-graph-mode"));
      } else if (arg == "--prefill-cuda-graph-mode") {
        prefill_cuda_graph_mode = ParsePrefillCudaGraphMode(
            take_value("--prefill-cuda-graph-mode"));
      } else if (arg == "--packed-prefill-cuda-graph-mode") {
        packed_prefill_cuda_graph_mode = ParsePackedPrefillCudaGraphMode(
            take_value("--packed-prefill-cuda-graph-mode"));
      } else if (arg == "--cuda-profiler-range") {
        cuda_profiler_range_mode = ParseCudaProfilerRangeMode(
            take_value("--cuda-profiler-range"));
      } else if (arg == "--dump-steps-json") {
        dump_steps_json = take_value("--dump-steps-json");
      } else if (arg == "--stream-events-jsonl") {
        stream_events_jsonl_path = take_value("--stream-events-jsonl");
      } else if (arg == "--resident-worker-stdio") {
        resident_worker_stdio = true;
      } else {
        throw std::runtime_error("unknown argument: " + arg);
      }
    }

    if (model_dir.empty() ||
        (!resident_worker_stdio &&
         (dump_steps_json.empty() || (tokens_json.empty() && requests_json.empty())))) {
      std::cerr
          << "usage: qwen_infer --model-dir <dir> "
             "[--resident-worker-stdio] "
             "(--tokens-json <path> --max-new-tokens <n> | "
             "--requests-json <path> --max-running-requests <n> --max-batch-tokens <n>) "
             "[--prefill-chunk-tokens <n>] [--kv-cache-backend paged|continuous] "
             "[--packed-prefill-execution-mode serial|group|cuda] "
             "[--packed-prefill-cuda-kernel-mode baseline|auto|specialized] "
             "[--decode-cuda-graph-mode off|auto|force] "
             "[--prefill-cuda-graph-mode off|auto|force] "
             "[--packed-prefill-cuda-graph-mode off|auto|force] "
             "[--cuda-profiler-range off|generation] "
             "[--stream-events-jsonl <path|->] "
             "--dump-steps-json <path>\n";
      return 1;
    }

    mytrue_vllm::LLMEngine engine;
    engine.LoadModel(model_dir);

    mytrue_vllm::GenerationConfig cfg;
    cfg.max_new_tokens = max_new_tokens;
    cfg.prefill_chunk_tokens = prefill_chunk_tokens;
    cfg.kv_cache_backend_type = kv_cache_backend_type;
    cfg.packed_prefill_execution_mode = packed_prefill_execution_mode;
    cfg.packed_prefill_cuda_kernel_mode = packed_prefill_cuda_kernel_mode;
    cfg.decode_cuda_graph_mode = decode_cuda_graph_mode;
    cfg.prefill_cuda_graph_mode = prefill_cuda_graph_mode;
    cfg.packed_prefill_cuda_graph_mode = packed_prefill_cuda_graph_mode;

    if (resident_worker_stdio) {
      try {
        return RunResidentWorker(engine, cfg);
      } catch (const std::exception& ex) {
        WriteWorkerFatalMessage(std::cout, ex.what());
        throw;
      }
    }

    if (!requests_json.empty()) {
      if (max_batch_tokens <= 0) {
        throw std::runtime_error("max_batch_tokens must be positive for --requests-json");
      }
      const std::vector<mytrue_vllm::BatchRequestInput> requests =
          ParseBatchRequests(requests_json);
      mytrue_vllm::BatchGenerationResult result;
      std::unique_ptr<std::ofstream> stream_events_file;
      std::ostream* stream_events_os = nullptr;
      if (!stream_events_jsonl_path.empty()) {
        if (stream_events_jsonl_path == "-") {
          stream_events_os = &std::cout;
        } else {
          stream_events_file = std::make_unique<std::ofstream>(stream_events_jsonl_path);
          if (!*stream_events_file) {
            throw std::runtime_error(
                "failed to open stream events jsonl output: " + stream_events_jsonl_path);
          }
          stream_events_os = stream_events_file.get();
        }
      }
      std::unique_ptr<JsonlBatchObserver> observer;
      if (stream_events_os != nullptr) {
        observer = std::make_unique<JsonlBatchObserver>(*stream_events_os);
      }
      {
        ScopedCudaProfilerRange profiler_range(cuda_profiler_range_mode);
        result = engine.GenerateBatch(
            requests,
            cfg,
            max_running_requests,
            max_batch_tokens,
            observer.get());
      }
      WriteBatchStepsJson(dump_steps_json, result);
      return 0;
    }

    const std::vector<std::int32_t> prompt_token_ids = ParseTokenIds(tokens_json);
    mytrue_vllm::GenerationResult result;
    {
      ScopedCudaProfilerRange profiler_range(cuda_profiler_range_mode);
      result = engine.Generate(prompt_token_ids, cfg);
    }
    WriteStepsJson(dump_steps_json, result);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
