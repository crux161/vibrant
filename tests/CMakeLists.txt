# SPDX-License-Identifier: Apache-2.0
add_executable(vibrant_core_tests test_core.cpp)
target_link_libraries(vibrant_core_tests PRIVATE vibrant::core)
add_test(NAME vibrant_core_tests COMMAND vibrant_core_tests)
