# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(dct8 VERSION 0.2.0 LANGUAGES C CXX)

option(DCT8_BUILD_TESTS "Build DCT8 correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_BUILD_BENCHMARKS "Build DCT8 benchmark suite and Foundry worker (links upstream microsoft/mimalloc)" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags" ON)
set(DCT8_MIMALLOC_TAG "v3.7.1" CACHE STRING "Upstream microsoft/mimalloc git tag for FetchContent when system mimalloc is absent")
set(DCT8_MIMALLOC_SOURCE_DIR "" CACHE PATH "Optional local path to upstream microsoft/mimalloc source tree")

find_package(Threads REQUIRED)

find_package(hwy CONFIG QUIET)
if(TARGET hwy::hwy)
    set(DCT8_HWY_TARGET hwy::hwy)
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(DCT8_HWY QUIET IMPORTED_TARGET libhwy)
    endif()
    if(TARGET PkgConfig::DCT8_HWY)
        set(DCT8_HWY_TARGET PkgConfig::DCT8_HWY)
    else()
        include(FetchContent)
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        set(DCT8_HWY_TARGET hwy)
    endif()
endif()

add_library(dct8 INTERFACE)
add_library(dct8::dct8 ALIAS dct8)
add_library(pulsegc::pulsegc ALIAS dct8)
add_library(pulse_gc ALIAS dct8)

target_compile_features(dct8 INTERFACE cxx_std_20)
target_include_directories(dct8 INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(dct8 INTERFACE ${DCT8_HWY_TARGET} Threads::Threads)

set(DCT8_NATIVE_FLAGS "")
if(DCT8_ENABLE_NATIVE_OPT)
    include(CheckCXXCompilerFlag)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        check_cxx_compiler_flag("-mcpu=native" DCT8_HAS_MCPU_NATIVE)
        if(DCT8_HAS_MCPU_NATIVE)
            list(APPEND DCT8_NATIVE_FLAGS -mcpu=native)
        else()
            check_cxx_compiler_flag("-march=native" DCT8_HAS_MARCH_NATIVE)
            if(DCT8_HAS_MARCH_NATIVE)
                list(APPEND DCT8_NATIVE_FLAGS -march=native)
            endif()
        endif()
    else()
        check_cxx_compiler_flag("-march=native" DCT8_HAS_MARCH_NATIVE)
        if(DCT8_HAS_MARCH_NATIVE)
            list(APPEND DCT8_NATIVE_FLAGS -march=native)
        else()
            check_cxx_compiler_flag("-mcpu=native" DCT8_HAS_MCPU_NATIVE)
            if(DCT8_HAS_MCPU_NATIVE)
                list(APPEND DCT8_NATIVE_FLAGS -mcpu=native)
            endif()
        endif()
    endif()
    if(DCT8_NATIVE_FLAGS)
        target_compile_options(dct8 INTERFACE ${DCT8_NATIVE_FLAGS})
    endif()
endif()

if(DCT8_BUILD_TESTS)
    enable_testing()
    add_executable(test_dct8 tests/test_dct8.cpp)
    target_link_libraries(test_dct8 PRIVATE dct8::dct8)
    target_compile_options(test_dct8 PRIVATE -O3 -Wall -Wextra -UNDEBUG)
    add_test(NAME test_dct8 COMMAND test_dct8)
endif()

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

    add_executable(bench_cpp bench/bench_cpp.cpp)
    target_link_libraries(bench_cpp PRIVATE dct8::dct8 ${DCT8_MIMALLOC_TARGET})
    target_compile_options(bench_cpp PRIVATE -O3 -DNDEBUG -Wall -Wextra)

    add_executable(dct8_bench_worker bench/worker.cpp)
    target_link_libraries(dct8_bench_worker PRIVATE dct8::dct8 ${DCT8_MIMALLOC_TARGET})
    target_compile_options(dct8_bench_worker PRIVATE -O3 -DNDEBUG -Wall -Wextra)

    include(CheckIPOSupported)
    check_ipo_supported(RESULT DCT8_HAS_LTO OUTPUT DCT8_LTO_ERR)
    if(DCT8_HAS_LTO)
        set_property(TARGET bench_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        set_property(TARGET dct8_bench_worker PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        if(TARGET mimalloc-static)
            set_property(TARGET mimalloc-static PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
    endif()
endif()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
