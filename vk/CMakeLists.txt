# SPDX-License-Identifier: Apache-2.0
# vibrant::vk — Vulkan runtime layer. Depends on vibrant::core; core stays Vulkan-free.
find_package(Vulkan REQUIRED)

find_program(VIBRANT_GLSLC NAMES glslc glslangValidator)
if(NOT VIBRANT_GLSLC)
  message(FATAL_ERROR "Vibrant: glslc or glslangValidator is required to compile shaders")
endif()

set(VIBRANT_SHADER_OUT "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${VIBRANT_SHADER_OUT}")
set(VIBRANT_SHADER_SPVS "")
foreach(S shaders/brick_decode.comp shaders/haar_decode.comp)
  get_filename_component(N "${S}" NAME)
  set(OUT "${VIBRANT_SHADER_OUT}/${N}.spv")
  if(VIBRANT_GLSLC MATCHES "glslangValidator")
    add_custom_command(OUTPUT "${OUT}"
      COMMAND ${VIBRANT_GLSLC} -V "${CMAKE_CURRENT_SOURCE_DIR}/${S}" -o "${OUT}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${S}" COMMENT "glslang ${S}")
  else()
    add_custom_command(OUTPUT "${OUT}"
      COMMAND ${VIBRANT_GLSLC} "${CMAKE_CURRENT_SOURCE_DIR}/${S}" -o "${OUT}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${S}" COMMENT "glslc ${S}")
  endif()
  list(APPEND VIBRANT_SHADER_SPVS "${OUT}")
endforeach()
add_custom_target(vibrant_shaders ALL DEPENDS ${VIBRANT_SHADER_SPVS})

add_library(vibrant_vk
  src/context.cpp
  src/atlas.cpp
  src/decoder.cpp
  src/haar_decoder.cpp
)
add_library(vibrant::vk ALIAS vibrant_vk)
target_include_directories(vibrant_vk PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(vibrant_vk PUBLIC vibrant::core Vulkan::Vulkan)
target_compile_definitions(vibrant_vk PRIVATE VIBRANT_SHADER_DIR="${VIBRANT_SHADER_OUT}")
add_dependencies(vibrant_vk vibrant_shaders)
