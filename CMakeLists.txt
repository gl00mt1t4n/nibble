cmake_minimum_required(VERSION 3.24)
project(nibble VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NIBBLE_ENABLE_AVX2 "Build the AVX2/FMA/F16C kernels (selected at runtime)" ON)
set(NIBBLE_TEST_MODEL "$ENV{HOME}/models/tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf"
    CACHE FILEPATH "GGUF used by model-dependent tests; tests skip if the file is missing")

include(cmake/CompilerWarnings.cmake)
find_package(Threads REQUIRED)

add_library(nibble STATIC
  src/core/status.cpp
  src/core/element_type.cpp
  src/core/checked_math.cpp
  src/core/half.cpp
  src/core/utf8.cpp
  src/io/mapped_file.cpp
  src/io/binary_reader.cpp
  src/format/gguf_reader.cpp
  src/model/model.cpp
  src/tokenizer/vocabulary.cpp
  src/tokenizer/llama_spm.cpp
  src/quant/q4_0.cpp
  src/kernels/matvec_scalar.cpp
  src/kernels/dispatch.cpp
  src/runtime/thread_pool.cpp
  src/runtime/kv_cache.cpp
  src/runtime/sampler.cpp
  src/runtime/session.cpp
  src/runtime/generator.cpp
  src/transformer/rms_norm.cpp
  src/transformer/rope.cpp
  src/transformer/softmax.cpp
  src/transformer/swiglu.cpp
  src/transformer/attention.cpp
  src/transformer/linear.cpp
  src/transformer/llama_forward.cpp
)
target_include_directories(nibble PUBLIC include)
target_link_libraries(nibble PUBLIC Threads::Threads)
nibble_set_warnings(nibble)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2 -mfma -mf16c" NIBBLE_COMPILER_HAS_AVX2)
if(NIBBLE_ENABLE_AVX2 AND NIBBLE_COMPILER_HAS_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(nibble PRIVATE src/kernels/matvec_avx2.cpp)
  # Only this translation unit may contain AVX2 instructions; dispatch checks the CPU first.
  set_source_files_properties(src/kernels/matvec_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  target_compile_definitions(nibble PUBLIC NIBBLE_HAVE_AVX2=1)
  message(STATUS "nibble: AVX2 kernels enabled")
else()
  message(STATUS "nibble: AVX2 kernels disabled, scalar only")
endif()

add_executable(nibble-cli src/app/main.cpp src/app/cli.cpp)
target_link_libraries(nibble-cli PRIVATE nibble)
nibble_set_warnings(nibble-cli)

enable_testing()
add_executable(nibble-tests
  tests/test_main.cpp
  tests/fixtures.cpp
  tests/core_test.cpp
  tests/gguf_test.cpp
  tests/q4_0_test.cpp
  tests/tokenizer_test.cpp
  tests/transformer_test.cpp
  tests/runtime_test.cpp
)
target_link_libraries(nibble-tests PRIVATE nibble)
nibble_set_warnings(nibble-tests)
add_test(NAME nibble-tests COMMAND nibble-tests)
set_tests_properties(nibble-tests PROPERTIES
  ENVIRONMENT "NIBBLE_TEST_MODEL=${NIBBLE_TEST_MODEL};NIBBLE_TEST_DATA=${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

# Validation-only adapter around the system llama.cpp; never linked into nibble.
find_library(LLAMA_LIBRARY llama)
find_path(LLAMA_INCLUDE_DIR llama.h)
if(LLAMA_LIBRARY AND LLAMA_INCLUDE_DIR)
  add_executable(llama_cpp_dump tools/reference/llama_cpp_dump.cpp)
  target_include_directories(llama_cpp_dump PRIVATE ${LLAMA_INCLUDE_DIR})
  target_link_libraries(llama_cpp_dump PRIVATE ${LLAMA_LIBRARY})
  set_target_properties(llama_cpp_dump PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/reference)
endif()
