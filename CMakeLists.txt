cmake_minimum_required(VERSION 3.22)
project(pulsegc VERSION 0.1.0 LANGUAGES CXX)

option(PULSEGC_BUILD_TESTS "Build PulseGC correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(PULSEGC_BUILD_BENCHMARKS "Build PulseGC W1-W8 benchmark suite" ${PROJECT_IS_TOP_LEVEL})
option(PULSEGC_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags" ON)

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

if(PULSEGC_ENABLE_NATIVE_OPT)
    include(CheckCXXCompilerFlag)
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
        check_cxx_compiler_flag("-mcpu=apple-m4" PULSEGC_HAS_APPLE_M4)
        if(PULSEGC_HAS_APPLE_M4)
            target_compile_options(pulsegc INTERFACE -mcpu=apple-m4)
        else()
            check_cxx_compiler_flag("-mcpu=apple-m1" PULSEGC_HAS_APPLE_M1)
            if(PULSEGC_HAS_APPLE_M1)
                target_compile_options(pulsegc INTERFACE -mcpu=apple-m1)
            endif()
        endif()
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
    add_executable(bench_cpp bench/bench_cpp.cpp)
    target_include_directories(bench_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bench")
    target_link_libraries(bench_cpp PRIVATE pulsegc::pulsegc)
    target_compile_options(bench_cpp PRIVATE -O3 -DNDEBUG -Wall -Wextra)
endif()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
