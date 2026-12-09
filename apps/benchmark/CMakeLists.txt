# SPDX-License-Identifier: Apache-2.0
add_executable(vibrant_benchmark main.cpp)
target_link_libraries(vibrant_benchmark PRIVATE vibrant::core vibrant::vk)
