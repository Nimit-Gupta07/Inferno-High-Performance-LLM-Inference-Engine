cmake_minimum_required(VERSION 3.20)
project(inferno LANGUAGES CXX)

add_library(inferno STATIC src/runtime/weights.cpp src/kernels/scalar.cpp
    src/model/block.cpp src/model/decoder.cpp src/model/prefix.cpp src/model/prefix_score.cpp)
target_compile_features(inferno PUBLIC cxx_std_20)
target_include_directories(inferno PUBLIC include)
option(INFERNO_AVX2 "Build runtime-selectable AVX2 projections on x86" ON)
if(INFERNO_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|i.86)$"
   AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    include(CheckCXXCompilerFlag)
    if(MSVC)
        set(avx2_flag "/arch:AVX2")
    else()
        set(avx2_flag "-mavx2")
    endif()
    check_cxx_compiler_flag("${avx2_flag}" INFERNO_CAN_COMPILE_AVX2)
    if(INFERNO_CAN_COMPILE_AVX2)
        # Keep the dispatcher and all fallback code at the baseline ISA.
        target_sources(inferno PRIVATE src/kernels/avx2.cpp)
        set_source_files_properties(src/kernels/avx2.cpp PROPERTIES COMPILE_OPTIONS "${avx2_flag}")
        target_compile_definitions(inferno PRIVATE INFERNO_HAS_AVX2=1)
    endif()
endif()

option(INFERNO_OPENMP "Enable optional OpenMP matrix-vector kernels" ON)
if(INFERNO_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(inferno PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(inferno PRIVATE INFERNO_HAS_OPENMP=1)
    else()
        message(STATUS "OpenMP unavailable, using single-threaded matvec")
    endif()
endif()
if(MSVC)
    target_compile_options(inferno PRIVATE /W4)
else()
    target_compile_options(inferno PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(inferno_inspect tools/inspect.cpp)
target_link_libraries(inferno_inspect PRIVATE inferno)

add_executable(inferno_block tools/block.cpp)
target_link_libraries(inferno_block PRIVATE inferno)

option(INFERNO_BUILD_CLI "Build the JSON Lines decoder" ON)
if(INFERNO_BUILD_CLI)
    find_path(INFERNO_JSON_INCLUDE_DIR nlohmann/json.hpp)
    if(NOT INFERNO_JSON_INCLUDE_DIR)
        set(INFERNO_JSON_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/deps")
        file(DOWNLOAD
            "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp"
            "${INFERNO_JSON_INCLUDE_DIR}/nlohmann/json.hpp"
            EXPECTED_HASH SHA256=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63
            TLS_VERIFY ON)
    endif()
    add_executable(inferno_generate tools/generate.cpp)
    target_include_directories(inferno_generate PRIVATE "${INFERNO_JSON_INCLUDE_DIR}")
    target_link_libraries(inferno_generate PRIVATE inferno)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    add_executable(inferno_tests tests/runtime.cpp)
    target_link_libraries(inferno_tests PRIVATE inferno)
    add_test(NAME scalar COMMAND inferno_tests)
    add_executable(inferno_eviction_tests tests/eviction.cpp)
    target_link_libraries(inferno_eviction_tests PRIVATE inferno)
    add_test(NAME eviction COMMAND inferno_eviction_tests)
    add_executable(inferno_score_tests tests/prefix_score.cpp)
    target_link_libraries(inferno_score_tests PRIVATE inferno)
    add_test(NAME prefix_score COMMAND inferno_score_tests)
    add_test(NAME interchange COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/interchange.py"
        $<TARGET_FILE:inferno_tests> $<TARGET_FILE:inferno_inspect>)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                    RESULT_VARIABLE numpy_status ERROR_QUIET)
    if(numpy_status EQUAL 0)
        add_test(NAME quantization COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/quantization.py"
            $<TARGET_FILE:inferno_tests> $<TARGET_FILE:inferno_inspect>)
    else()
        message(STATUS "NumPy unavailable, skipping INT8 export test")
    endif()
    set(INFERNO_TEST_WEIGHTS "" CACHE PATH "Optional FP32 weights for decoder parity tests")
    if(INFERNO_TEST_WEIGHTS AND INFERNO_BUILD_CLI)
        add_test(NAME prefix_cli COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/prefix_cli.py"
            $<TARGET_FILE:inferno_generate> "${INFERNO_TEST_WEIGHTS}")
        add_test(NAME cache_parity COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache.py"
            $<TARGET_FILE:inferno_generate> "${INFERNO_TEST_WEIGHTS}")
    endif()
    set(INFERNO_TEST_INT8_WEIGHTS "" CACHE PATH "Optional INT8 weights for dequantized parity")
    if(INFERNO_TEST_WEIGHTS OR INFERNO_TEST_INT8_WEIGHTS)
        add_executable(inferno_prefix_tests tests/prefix.cpp)
        target_link_libraries(inferno_prefix_tests PRIVATE inferno)
        if(INFERNO_TEST_WEIGHTS)
            add_test(NAME prefix_fp32 COMMAND inferno_prefix_tests "${INFERNO_TEST_WEIGHTS}")
        endif()
        if(INFERNO_TEST_INT8_WEIGHTS)
            add_test(NAME prefix_int8 COMMAND inferno_prefix_tests "${INFERNO_TEST_INT8_WEIGHTS}")
        endif()
    endif()
    if(INFERNO_TEST_INT8_WEIGHTS AND INFERNO_BUILD_CLI)
        if(NOT numpy_status EQUAL 0)
            message(FATAL_ERROR "INT8 inference test requires NumPy")
        endif()
        add_test(NAME int8_parity COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/int8.py"
            $<TARGET_FILE:inferno_generate> "${INFERNO_TEST_INT8_WEIGHTS}")
    endif()
endif()
