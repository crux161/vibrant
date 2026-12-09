# SPDX-License-Identifier: Apache-2.0
# Copyright Contributors to the Vibrant Project
cmake_minimum_required(VERSION 3.24)
project(vibrant VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Help find Homebrew packages on Apple Silicon (openvdb, tbb, glfw, glm, vulkan).
if(APPLE)
  list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew" "/opt/homebrew/opt/openvdb")
endif()

option(VIBRANT_BUILD_TESTS "Build Vibrant tests" ON)
option(VIBRANT_ENABLE_OPENVDB "Enable OpenVDB/NanoVDB ingestion in vibrant::core" ON)
option(VIBRANT_BUILD_VK "Build the vibrant::vk Vulkan layer" ON)

# --- Vendored PNanoVDB (header-only, Apache-2.0, pointer-less C99/GLSL/HLSL port) ---
add_library(pnanoVDB INTERFACE)
add_library(vibrant::pnanoVDB ALIAS pnanoVDB)
target_include_directories(pnanoVDB INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/external/pnanovdb")

add_subdirectory(core)

if(VIBRANT_BUILD_VK)
  add_subdirectory(vk)
  add_subdirectory(apps/m1_bringup)
  add_subdirectory(apps/benchmark)
endif()

if(VIBRANT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
