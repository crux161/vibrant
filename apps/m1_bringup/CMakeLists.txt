# SPDX-License-Identifier: Apache-2.0
add_executable(m1_bringup main.cpp)
target_link_libraries(m1_bringup PRIVATE vibrant::core vibrant::vk)
