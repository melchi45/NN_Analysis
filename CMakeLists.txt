cmake_minimum_required(VERSION 3.16)
project(NN_Analysis VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NN_BUILD_TESTS "Build unit tests" ON)
# Cygwin's libgomp makes every parallel region extremely slow, so it is off there.
if(CYGWIN)
  set(NN_OPENMP_DEFAULT OFF)
else()
  set(NN_OPENMP_DEFAULT ON)
endif()
option(NN_USE_OPENMP "Parallelize kernels with OpenMP when available" ${NN_OPENMP_DEFAULT})
# AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang). Used by the CI
# "sanitizers" job; best combined with -DCMAKE_BUILD_TYPE=RelWithDebInfo and
# -DNN_USE_OPENMP=OFF (libgomp is not instrumented and causes false reports).
option(NN_SANITIZE "Build with -fsanitize=address,undefined (GCC/Clang only)" OFF)
if(NN_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "NN_SANITIZE is only supported with GCC or Clang")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

# ThreadSanitizer: data races between the OpenMP threads. Used by the CI
# "threads" job. Needs Clang with its OpenMP runtime and Archer, which tells the
# sanitizer where the threads wait for each other (docs/07_ci.md, 7.1).
option(NN_SANITIZE_THREAD "Build with -fsanitize=thread (Clang only, with OpenMP)" OFF)
if(NN_SANITIZE_THREAD)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NN_SANITIZE OR NOT NN_USE_OPENMP)
    message(FATAL_ERROR "NN_SANITIZE_THREAD needs Clang and OpenMP, and not NN_SANITIZE")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

# AVX2 + FMA on x86-64: the CPU matrix multiplication (src/gemm.cpp) uses a
# 6x16 AVX2 micro-kernel, and the compilers vectorize the other loops 8 wide.
# F16C (fp16 conversions, nn/precision.h) comes with every AVX2 CPU.
# MSVC otherwise targets SSE2 only. Turn it off for CPUs older than Haswell
# (2013) / Excavator (2015), which stop with an illegal instruction.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|x64)$")
  set(NN_AVX2_DEFAULT ON)
else()
  set(NN_AVX2_DEFAULT OFF)
endif()
option(NN_AVX2 "Compile for AVX2 + FMA (x86-64)" ${NN_AVX2_DEFAULT})
if(NN_AVX2)
  if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
  else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mavx2> $<$<COMPILE_LANGUAGE:CXX>:-mfma> $<$<COMPILE_LANGUAGE:CXX>:-mf16c>)
  endif()
endif()

# Put every executable in <build>/bin so the apps are easy to find.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

if(NN_USE_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(NN_SANITIZE_THREAD AND NOT OpenMP_CXX_FOUND)
    message(FATAL_ERROR "NN_SANITIZE_THREAD: no OpenMP found (Ubuntu: libomp-dev)")
  endif()
endif()

# Optional GPU backend: large matrix multiplications of ops::linear_forward /
# linear_backward run with cuBLAS (src/ops_cuda.cpp). Plain C++ against the
# CUDA runtime and cuBLAS APIs, so nvcc is not needed; FindCUDAToolkit locates
# the toolkit through CUDA_PATH or CUDAToolkit_ROOT.
option(NN_USE_CUDA "Run large matrix multiplications on the GPU with cuBLAS" OFF)
if(NN_USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  # Step 2 kernels (src/cuda_kernels.cu) need nvcc.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
endif()

# ---------------------------------------------------------------------------
# Stage 1: the original node/link network (header only, kept for learning)
# ---------------------------------------------------------------------------
add_library(nn_classic INTERFACE)
target_include_directories(nn_classic INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/classic/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
  target_compile_options(nn_classic INTERFACE /utf-8 /D_CRT_SECURE_NO_WARNINGS)
endif()

# ---------------------------------------------------------------------------
# Stage 2+: tensor based library
# ---------------------------------------------------------------------------
set(NN_SOURCES
  src/tensor.cpp
  src/ops.cpp
  src/gemm.cpp
  src/precision.cpp
  src/module.cpp
  src/loss.cpp
  src/optim.cpp
  src/layers/linear.cpp
  src/layers/activations.cpp
  src/serialize.cpp
  src/onnx_export.cpp
  src/train_state.cpp
  src/layers/embedding.cpp
  src/layers/dropout.cpp
  src/layers/layernorm.cpp
  src/layers/attention.cpp
  src/layers/transformer_block.cpp
  src/data/pattern_dataset.cpp
  src/data/tokenizer.cpp
  src/data/bpe_tokenizer.cpp
  src/data/byte_bpe.cpp
  src/data/sp_bpe.cpp
  src/data/text_dataset.cpp
  src/data/json.cpp
  src/data/chat.cpp
  src/data/calculator.cpp
  src/data/request_set.cpp
  src/models/char_mlp.cpp
  src/models/language_model.cpp
  src/models/minigpt.cpp
  src/models/attention_export.cpp
  src/models/evaluate.cpp
  src/models/gpt2_import.cpp
  src/analyst/request.cpp
  src/analyst/request_model.cpp
  src/analyst/analyst.cpp
  src/tools/registry.cpp
  src/tools/calls.cpp
  src/tools/choose.cpp
  src/analyst/picture.cpp
)

# The products of src/gemm.cpp add each element's terms in a fixed order on
# two paths (packed and few rows), which must give the same bits. The AVX2
# kernel fuses with explicit intrinsics; the portable kernel must not let the
# compiler fuse a multiply and an add on one path and not the other (Clang
# fuses by default, -ffp-contract=on), so contraction is off in this file.
if(NOT MSVC)
  set_source_files_properties(src/gemm.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

function(nn_add_library target)
  add_library(${target} STATIC ${NN_SOURCES})
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /wd4996>)
  else()
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    if(NOT OpenMP_CXX_FOUND)
      target_compile_options(${target} PRIVATE -Wno-unknown-pragmas)
    endif()
  endif()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
  endif()
  if(NN_USE_CUDA)
    target_sources(${target} PRIVATE src/ops_cuda.cpp src/device_ops.cpp src/cuda_kernels.cu)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${target} PRIVATE NN_USE_CUDA)
    if(MSVC)
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
    target_link_libraries(${target} PUBLIC CUDA::cudart CUDA::cublas)
  endif()
endfunction()

nn_add_library(nn)

# Chapter 10: pictures are looked at with ONNX Runtime. Off by default, so that
# the normal build has no dependency. ONNXRUNTIME_ROOT is the unpacked release
# of https://github.com/microsoft/onnxruntime/releases (include/, lib/).
option(NN_USE_ONNX "Find people and vehicles in pictures with ONNX Runtime (nn_mcp, tool_run)" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Folder of ONNX Runtime with include/ and lib/")
add_library(nn_detector STATIC src/analyst/detector.cpp src/tools/detect.cpp)
target_link_libraries(nn_detector PUBLIC nn)
if(MSVC)
  target_compile_options(nn_detector PRIVATE /W4 /utf-8 /wd4996)
else()
  target_compile_options(nn_detector PRIVATE -Wall -Wextra)
endif()
if(NN_USE_ONNX)
  find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT}/include PATH_SUFFIXES onnxruntime REQUIRED)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib REQUIRED)
  target_include_directories(nn_detector SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE})
  target_compile_definitions(nn_detector PRIVATE NN_USE_ONNX)
  target_link_libraries(nn_detector PUBLIC ${ONNXRUNTIME_LIBRARY})
  message(STATUS "NN_Analysis: ONNX Runtime ${ONNXRUNTIME_LIBRARY}")
endif()

message(STATUS "NN_Analysis: AVX2 + FMA ${NN_AVX2}")
if(OpenMP_CXX_FOUND)
  message(STATUS "NN_Analysis: OpenMP enabled")
else()
  message(STATUS "NN_Analysis: OpenMP not used (single thread)")
endif()
if(NN_USE_CUDA)
  message(STATUS "NN_Analysis: CUDA ${CUDAToolkit_VERSION} enabled (cuBLAS for large linear layers)")
  if(WIN32)
    message(STATUS "NN_Analysis: the programs need ${CUDAToolkit_BIN_DIR} in PATH (ctest adds it)")
  endif()
endif()

add_subdirectory(apps)

if(NN_BUILD_TESTS)
  enable_testing()
  # Double precision build of the same library for gradient checking
  nn_add_library(nn_f64)
  target_compile_definitions(nn_f64 PUBLIC NN_REAL_DOUBLE)
  add_subdirectory(tests)
endif()
