cmake_minimum_required(VERSION 3.20)
project(inferno LANGUAGES CXX)

add_library(inferno STATIC src/runtime/weights.cpp src/kernels/scalar.cpp src/model/block.cpp)
target_compile_features(inferno PUBLIC cxx_std_20)
target_include_directories(inferno PUBLIC include)
if(MSVC)
    target_compile_options(inferno PRIVATE /W4)
else()
    target_compile_options(inferno PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(inferno_inspect tools/inspect.cpp)
target_link_libraries(inferno_inspect PRIVATE inferno)

add_executable(inferno_block tools/block.cpp)
target_link_libraries(inferno_block PRIVATE inferno)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    add_executable(inferno_tests tests/runtime.cpp)
    target_link_libraries(inferno_tests PRIVATE inferno)
    add_test(NAME scalar COMMAND inferno_tests)
    add_test(NAME interchange COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/interchange.py"
        $<TARGET_FILE:inferno_tests> $<TARGET_FILE:inferno_inspect>)
endif()
