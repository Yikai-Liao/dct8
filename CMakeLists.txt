# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(dct8 VERSION 0.0.1 LANGUAGES C CXX)

option(DCT8_BUILD_TESTS "Build DCT8 correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_BUILD_BENCHMARKS "Build DCT8 Foundry benchmark worker (links upstream microsoft/mimalloc)" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags (PRIVATE only)" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(DCT8_MIMALLOC_TAG "v3.7.1" CACHE STRING "Upstream microsoft/mimalloc git tag for FetchContent when system mimalloc is absent")
set(DCT8_MIMALLOC_SOURCE_DIR "" CACHE PATH "Optional local path to upstream microsoft/mimalloc source tree")

if(DCT8_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(cpp)

if(DCT8_BUILD_BENCHMARKS)
    set(DCT8_MIMALLOC_TARGET "")
    if(NOT DCT8_MIMALLOC_SOURCE_DIR)
        find_package(mimalloc QUIET)
        if(TARGET mimalloc-static)
            set(DCT8_MIMALLOC_TARGET mimalloc-static)
        elseif(TARGET mimalloc)
            set(DCT8_MIMALLOC_TARGET mimalloc)
        endif()
    endif()

    if(NOT DCT8_MIMALLOC_TARGET)
        include(FetchContent)
        set(MI_OVERRIDE OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_SHARED OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_STATIC ON CACHE BOOL "" FORCE)
        set(MI_BUILD_OBJECT OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(MI_OSX_INTERPOSE OFF CACHE BOOL "" FORCE)
        set(MI_OSX_ZONE OFF CACHE BOOL "" FORCE)
        if(DCT8_MIMALLOC_SOURCE_DIR)
            FetchContent_Declare(
                mimalloc
                SOURCE_DIR "${DCT8_MIMALLOC_SOURCE_DIR}"
            )
        else()
            FetchContent_Declare(
                mimalloc
                URL "https://github.com/microsoft/mimalloc/archive/refs/tags/${DCT8_MIMALLOC_TAG}.tar.gz"
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
        endif()
        FetchContent_MakeAvailable(mimalloc)
        if(DCT8_NATIVE_FLAGS AND TARGET mimalloc-static)
            target_compile_options(mimalloc-static PRIVATE -O3 ${DCT8_NATIVE_FLAGS})
        endif()
        set(DCT8_MIMALLOC_TARGET mimalloc-static)
    endif()

    add_executable(dct8_bench_worker bench/cpp/worker.cpp)
    set_target_properties(dct8_bench_worker PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(dct8_bench_worker PRIVATE dct8::interpose ${DCT8_MIMALLOC_TARGET})
    target_compile_options(dct8_bench_worker PRIVATE -O3 -DNDEBUG ${DCT8_NATIVE_FLAGS})
    dct8_apply_warnings(dct8_bench_worker)

    include(CheckIPOSupported)
    check_ipo_supported(RESULT DCT8_HAS_LTO OUTPUT DCT8_LTO_ERR)
    if(DCT8_HAS_LTO AND CMAKE_C_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID)
        set_property(TARGET dct8_bench_worker PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        if(TARGET mimalloc-static)
            set_property(TARGET mimalloc-static PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
        get_target_property(DCT8_LIB_TYPE dct8 TYPE)
        if(DCT8_LIB_TYPE STREQUAL "STATIC_LIBRARY")
            set_property(TARGET dct8 PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
        if(TARGET dct8_interpose)
            set_property(TARGET dct8_interpose PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
    endif()
endif()
