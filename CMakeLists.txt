cmake_minimum_required(VERSION 3.16)
project(NN_Analysis VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NN_BUILD_TESTS "Build unit tests" ON)

# Put every executable in <build>/bin so the apps are easy to find.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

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

add_subdirectory(apps)

if(NN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
