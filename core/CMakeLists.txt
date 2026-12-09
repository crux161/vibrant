# SPDX-License-Identifier: Apache-2.0
# vibrant::core — CPU-side format, codec math, and ingestion. ZERO Vulkan dependency.
add_library(vibrant_core
  src/haar.cpp
  src/quantize.cpp
  src/codec.cpp
)
add_library(vibrant::core ALIAS vibrant_core)

target_include_directories(vibrant_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(vibrant_core PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(vibrant_core PRIVATE /W4)
else()
  target_compile_options(vibrant_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# OpenVDB/NanoVDB ingestion is optional so the core math always builds stand-alone.
if(VIBRANT_ENABLE_OPENVDB)
  find_package(OpenVDB CONFIG QUIET)
  find_package(NanoVDB CONFIG QUIET)
  if(OpenVDB_FOUND AND NanoVDB_FOUND)
    target_sources(vibrant_core PRIVATE src/vdb_ingest.cpp)
    target_link_libraries(vibrant_core PUBLIC OpenVDB::openvdb NanoVDB::nanovdb)
    target_compile_definitions(vibrant_core PUBLIC VIBRANT_HAVE_OPENVDB=1 NANOVDB_USE_OPENVDB=1)
    message(STATUS "Vibrant: OpenVDB ingestion enabled (${OpenVDB_VERSION})")
  else()
    message(WARNING "Vibrant: OpenVDB/NanoVDB not found — building core without .vdb ingestion")
  endif()
endif()
