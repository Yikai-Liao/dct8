cmake_minimum_required(VERSION 3.22)
project(pulsegc VERSION 0.1.0 LANGUAGES C CXX)

option(PULSEGC_BUILD_TESTS "Build PulseGC correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(PULSEGC_BUILD_BENCHMARKS "Build PulseGC W1-W8 benchmark suite (links upstream microsoft/mimalloc)" ${PROJECT_IS_TOP_LEVEL})
option(PULSEGC_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags" ON)
set(PULSEGC_MIMALLOC_TAG "v3.7.1" CACHE STRING "Upstream microsoft/mimalloc git tag for FetchContent when system mimalloc is absent")
set(PULSEGC_MIMALLOC_SOURCE_DIR "" CACHE PATH "Optional local path to upstream microsoft/mimalloc source tree")

find_package(Threads REQUIRED)

# Locate Google Highway (supports CMake config or system paths)
find_package(hwy QUIET)
if(TARGET hwy::hwy)
    set(PULSEGC_HWY_TARGET hwy::hwy)
else()
    find_path(HWY_INCLUDE_DIR
        NAMES hwy/highway.h
        PATHS /opt/homebrew/include /usr/local/include /usr/include
        REQUIRED
    )
    find_library(HWY_LIBRARY
        NAMES hwy
        PATHS /opt/homebrew/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
        REQUIRED
    )
    add_library(pulsegc_hwy_imported INTERFACE)
    target_include_directories(pulsegc_hwy_imported SYSTEM INTERFACE "${HWY_INCLUDE_DIR}")
    target_link_libraries(pulsegc_hwy_imported INTERFACE "${HWY_LIBRARY}")
    set(PULSEGC_HWY_TARGET pulsegc_hwy_imported)
endif()

add_library(pulsegc INTERFACE)
add_library(pulsegc::pulsegc ALIAS pulsegc)
add_library(pulse_gc ALIAS pulsegc)

target_compile_features(pulsegc INTERFACE cxx_std_20)
target_include_directories(pulsegc INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(pulsegc INTERFACE ${PULSEGC_HWY_TARGET} Threads::Threads)

set(PULSEGC_NATIVE_FLAGS "")
if(PULSEGC_ENABLE_NATIVE_OPT)
    include(CheckCXXCompilerFlag)
    # Probe host CPU natively so Google Highway (hwy/highway.h) automatically targets
    # AVX-512 / AVX2 on x86_64 and NEON / SVE2 / host microarchitecture on ARM64
    # without hardcoding a specific chip like -mcpu=apple-m4.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        check_cxx_compiler_flag("-mcpu=native" PULSEGC_HAS_MCPU_NATIVE)
        if(PULSEGC_HAS_MCPU_NATIVE)
            list(APPEND PULSEGC_NATIVE_FLAGS -mcpu=native)
        else()
            check_cxx_compiler_flag("-march=native" PULSEGC_HAS_MARCH_NATIVE)
            if(PULSEGC_HAS_MARCH_NATIVE)
                list(APPEND PULSEGC_NATIVE_FLAGS -march=native)
            endif()
        endif()
    else()
        check_cxx_compiler_flag("-march=native" PULSEGC_HAS_MARCH_NATIVE)
        if(PULSEGC_HAS_MARCH_NATIVE)
            list(APPEND PULSEGC_NATIVE_FLAGS -march=native)
        else()
            check_cxx_compiler_flag("-mcpu=native" PULSEGC_HAS_MCPU_NATIVE)
            if(PULSEGC_HAS_MCPU_NATIVE)
                list(APPEND PULSEGC_NATIVE_FLAGS -mcpu=native)
            endif()
        endif()
    endif()
    if(PULSEGC_NATIVE_FLAGS)
        target_compile_options(pulsegc INTERFACE ${PULSEGC_NATIVE_FLAGS})
    endif()
endif()

if(PULSEGC_BUILD_TESTS)
    enable_testing()
    add_executable(test_pulse_gc tests/test_pulse_gc.cpp)
    target_link_libraries(test_pulse_gc PRIVATE pulsegc::pulsegc)
    target_compile_options(test_pulse_gc PRIVATE -O3 -Wall -Wextra)
    add_test(NAME test_pulse_gc COMMAND test_pulse_gc)
endif()

if(PULSEGC_BUILD_BENCHMARKS)
    set(PULSEGC_MIMALLOC_TARGET "")
    if(NOT PULSEGC_MIMALLOC_SOURCE_DIR)
        find_package(mimalloc QUIET)
        if(TARGET mimalloc-static)
            set(PULSEGC_MIMALLOC_TARGET mimalloc-static)
        elseif(TARGET mimalloc)
            set(PULSEGC_MIMALLOC_TARGET mimalloc)
        endif()
    endif()

    if(NOT PULSEGC_MIMALLOC_TARGET)
        include(FetchContent)
        set(MI_OVERRIDE OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_SHARED OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_STATIC ON CACHE BOOL "" FORCE)
        set(MI_BUILD_OBJECT OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(MI_OSX_INTERPOSE OFF CACHE BOOL "" FORCE)
        set(MI_OSX_ZONE OFF CACHE BOOL "" FORCE)
        if(PULSEGC_MIMALLOC_SOURCE_DIR)
            FetchContent_Declare(
                mimalloc
                SOURCE_DIR "${PULSEGC_MIMALLOC_SOURCE_DIR}"
            )
        else()
            FetchContent_Declare(
                mimalloc
                URL "https://github.com/microsoft/mimalloc/archive/refs/tags/${PULSEGC_MIMALLOC_TAG}.tar.gz"
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
        endif()
        FetchContent_MakeAvailable(mimalloc)
        if(PULSEGC_NATIVE_FLAGS AND TARGET mimalloc-static)
            target_compile_options(mimalloc-static PRIVATE -O3 ${PULSEGC_NATIVE_FLAGS})
        endif()
        set(PULSEGC_MIMALLOC_TARGET mimalloc-static)
    endif()

    add_executable(bench_cpp bench/bench_cpp.cpp)
    target_link_libraries(bench_cpp PRIVATE pulsegc::pulsegc ${PULSEGC_MIMALLOC_TARGET})
    target_compile_options(bench_cpp PRIVATE -O3 -DNDEBUG -Wall -Wextra)

    include(CheckIPOSupported)
    check_ipo_supported(RESULT PULSEGC_HAS_LTO OUTPUT PULSEGC_LTO_ERR)
    if(PULSEGC_HAS_LTO)
        set_property(TARGET bench_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        if(TARGET mimalloc-static)
            set_property(TARGET mimalloc-static PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
    endif()
endif()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
