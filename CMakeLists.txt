cmake_minimum_required(VERSION 3.24)
project(mytrue_vllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

find_package(CUDAToolkit REQUIRED)

add_library(mytrue_vllm_common INTERFACE)
target_include_directories(
  mytrue_vllm_common
  INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(
  model_runner_staged_prefill_runtime_sources
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_prefill_metadata.cpp)

set(
  paged_kv_cache_runtime_sources
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp)

add_executable(
  qwen_infer
  src/main.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp
  src/runtime/staged_prefill_metadata.cpp
  src/runtime/cuda_graph_runner.cpp
  src/runtime/prefill_cuda_graph_runner.cpp
  src/runtime/model_runner.cpp
  src/runtime/gpu_worker.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/engine/llm_engine.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(qwen_infer PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)

add_executable(test_smoke tests/cpp/test_smoke.cpp)
target_link_libraries(test_smoke PRIVATE mytrue_vllm_common)
add_test(NAME smoke COMMAND test_smoke)
set_tests_properties(smoke PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_cuda_graph_runner
  tests/cpp/test_cuda_graph_runner.cpp
  src/runtime/cuda_graph_runner.cpp)
target_link_libraries(test_cuda_graph_runner PRIVATE mytrue_vllm_common)
add_test(NAME cuda_graph_runner COMMAND test_cuda_graph_runner)
set_tests_properties(cuda_graph_runner PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_prefill_cuda_graph_runner
  tests/cpp/test_prefill_cuda_graph_runner.cpp
  src/runtime/prefill_cuda_graph_runner.cpp)
target_link_libraries(test_prefill_cuda_graph_runner PRIVATE mytrue_vllm_common)
add_test(NAME prefill_cuda_graph_runner COMMAND test_prefill_cuda_graph_runner)
set_tests_properties(
  prefill_cuda_graph_runner
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_config_request
  tests/cpp/test_config_request.cpp
  src/model/model_config.cpp
  src/engine/request.cpp)
target_link_libraries(test_config_request PRIVATE mytrue_vllm_common)
add_test(NAME config_request COMMAND test_config_request)
set_tests_properties(config_request PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_weight_loader
  tests/cpp/test_weight_loader.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp)
target_link_libraries(test_weight_loader PRIVATE mytrue_vllm_common)
add_test(NAME weight_loader COMMAND test_weight_loader)
set_tests_properties(weight_loader PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_runtime_base
  tests/cpp/test_runtime_base.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp)
target_link_libraries(test_runtime_base PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME runtime_base COMMAND test_runtime_base)
set_tests_properties(runtime_base PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_model_runner_decode_stream
  tests/cpp/test_model_runner_decode_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  ${model_runner_staged_prefill_runtime_sources}
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_decode_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_decode_stream COMMAND test_model_runner_decode_stream)
set_tests_properties(
  model_runner_decode_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_model_runner_prefill_chunk_stream
  tests/cpp/test_model_runner_prefill_chunk_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  ${model_runner_staged_prefill_runtime_sources}
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_prefill_chunk_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_prefill_chunk_stream COMMAND test_model_runner_prefill_chunk_stream)
set_tests_properties(
  model_runner_prefill_chunk_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_model_runner_full_prefill_stream
  tests/cpp/test_model_runner_full_prefill_stream.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  ${model_runner_staged_prefill_runtime_sources}
  src/runtime/model_runner.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_model_runner_full_prefill_stream
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_test(NAME model_runner_full_prefill_stream COMMAND test_model_runner_full_prefill_stream)
set_tests_properties(
  model_runner_full_prefill_stream
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_kernel_primitives
  tests/cpp/test_kernel_primitives.cpp
  src/runtime/device_buffer.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/sampler.cu)
target_link_libraries(test_kernel_primitives PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME kernel_primitives COMMAND test_kernel_primitives)
set_tests_properties(kernel_primitives PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_paged_attention
  tests/cpp/test_paged_attention.cpp
  src/runtime/device_buffer.cpp
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu)
target_link_libraries(test_paged_attention PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME paged_attention COMMAND test_paged_attention)
set_tests_properties(paged_attention PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_continuous_kv_cache
  tests/cpp/test_continuous_kv_cache.cpp
  src/memory/continuous_kv_cache.cpp)
target_link_libraries(test_continuous_kv_cache PRIVATE mytrue_vllm_common)
add_test(NAME continuous_kv_cache COMMAND test_continuous_kv_cache)
set_tests_properties(continuous_kv_cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_paged_kv_cache
  tests/cpp/test_paged_kv_cache.cpp
  ${paged_kv_cache_runtime_sources})
target_link_libraries(test_paged_kv_cache PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME paged_kv_cache COMMAND test_paged_kv_cache)
set_tests_properties(paged_kv_cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_shared_paged_kv_cache
  tests/cpp/test_shared_paged_kv_cache.cpp
  ${paged_kv_cache_runtime_sources})
target_link_libraries(test_shared_paged_kv_cache PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME shared_paged_kv_cache COMMAND test_shared_paged_kv_cache)
set_tests_properties(shared_paged_kv_cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_block_table_boundary
  tests/cpp/test_block_table_boundary.cpp
  ${paged_kv_cache_runtime_sources})
target_link_libraries(test_block_table_boundary PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME block_table_boundary COMMAND test_block_table_boundary)
set_tests_properties(block_table_boundary PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_scheduler
  tests/cpp/test_scheduler.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE mytrue_vllm_common)
add_test(NAME scheduler COMMAND test_scheduler)
set_tests_properties(scheduler PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_batch_metadata
  tests/cpp/test_batch_metadata.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  ${paged_kv_cache_runtime_sources}
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp)
target_link_libraries(test_batch_metadata PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME batch_metadata COMMAND test_batch_metadata)
set_tests_properties(batch_metadata PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_predicted_decode_metadata
  tests/cpp/test_predicted_decode_metadata.cpp
  ${paged_kv_cache_runtime_sources})
target_link_libraries(test_predicted_decode_metadata PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME predicted_decode_metadata COMMAND test_predicted_decode_metadata)
set_tests_properties(predicted_decode_metadata PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_batch_execution_context
  tests/cpp/test_batch_execution_context.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  ${paged_kv_cache_runtime_sources}
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp)
target_link_libraries(test_batch_execution_context PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME test_batch_execution_context COMMAND test_batch_execution_context)
set_tests_properties(test_batch_execution_context PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_execution_metadata_arena
  tests/cpp/test_execution_metadata_arena.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp)
target_link_libraries(
  test_execution_metadata_arena
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME execution_metadata_arena COMMAND test_execution_metadata_arena)
set_tests_properties(
  execution_metadata_arena
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_staged_decode_metadata
  tests/cpp/test_staged_decode_metadata.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/memory/paged_kv_cache.cpp
  src/model/model_config.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp)
target_link_libraries(
  test_staged_decode_metadata
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME staged_decode_metadata COMMAND test_staged_decode_metadata)
set_tests_properties(
  staged_decode_metadata
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_staged_prefill_metadata
  tests/cpp/test_staged_prefill_metadata.cpp
  src/runtime/device_buffer.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_prefill_metadata.cpp)
target_link_libraries(
  test_staged_prefill_metadata
  PRIVATE mytrue_vllm_common CUDA::cudart)
add_test(NAME staged_prefill_metadata COMMAND test_staged_prefill_metadata)
set_tests_properties(
  staged_prefill_metadata
  PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_gpu_worker
  tests/cpp/test_gpu_worker.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp
  src/runtime/staged_prefill_metadata.cpp
  src/runtime/cuda_graph_runner.cpp
  src/runtime/prefill_cuda_graph_runner.cpp
  src/runtime/model_runner.cpp
  src/runtime/gpu_worker.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(test_gpu_worker PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_dependencies(test_gpu_worker qwen_infer)
add_test(NAME test_gpu_worker COMMAND test_gpu_worker)
set_tests_properties(test_gpu_worker PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_test(NAME gpu_worker COMMAND test_gpu_worker)
set_tests_properties(gpu_worker PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(
  test_llm_engine_batch
  tests/cpp/test_llm_engine_batch.cpp
  src/model/model_config.cpp
  src/model/safetensors_reader.cpp
  src/model/weight_loader.cpp
  src/model/decoder_layer.cpp
  src/model/decoder_only_model_base.cpp
  src/model/qwen_model.cpp
  src/model/llama_model.cpp
  src/memory/continuous_kv_cache.cpp
  src/memory/paged_kv_cache.cpp
  src/runtime/device_buffer.cpp
  src/runtime/workspace_manager.cpp
  src/runtime/gemm_runner.cpp
  src/runtime/batch_metadata.cpp
  src/runtime/predicted_decode_metadata.cpp
  src/runtime/batch_execution_context.cpp
  src/runtime/full_prefill_execution_context.cpp
  src/runtime/execution_metadata_arena.cpp
  src/runtime/staged_decode_metadata.cpp
  src/runtime/staged_prefill_metadata.cpp
  src/runtime/cuda_graph_runner.cpp
  src/runtime/prefill_cuda_graph_runner.cpp
  src/runtime/model_runner.cpp
  src/runtime/gpu_worker.cpp
  src/engine/request.cpp
  src/engine/request_state.cpp
  src/engine/scheduler.cpp
  src/engine/llm_engine.cpp
  src/kernels/embedding.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/elementwise.cu
  src/kernels/dense_attention.cu
  src/kernels/paged_attention.cu
  src/kernels/sampler.cu)
target_link_libraries(
  test_llm_engine_batch
  PRIVATE mytrue_vllm_common CUDA::cudart CUDA::cublas)
add_dependencies(test_llm_engine_batch qwen_infer)
add_test(NAME llm_engine_batch COMMAND test_llm_engine_batch)
set_tests_properties(llm_engine_batch PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
