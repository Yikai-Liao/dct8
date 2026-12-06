# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(dct8 VERSION 0.2.0 LANGUAGES C CXX)
endif()

option(DCT8_BUILD_TESTS "Build DCT8 correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags" ON)
option(DCT8_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(dct8_apply_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8 /permissive- $<$<BOOL:${DCT8_WARNINGS_AS_ERRORS}>:/WX>)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra $<$<BOOL:${DCT8_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
endfunction()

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

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(DCT8_NATIVE_FLAGS "${DCT8_NATIVE_FLAGS}" PARENT_SCOPE)
endif()

if(DCT8_BUILD_TESTS)
    enable_testing()
    add_executable(test_dct8 tests/test_dct8.cpp)
    set_target_properties(test_dct8 PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(test_dct8 PRIVATE dct8::dct8)
    target_compile_options(test_dct8 PRIVATE -O3 -UNDEBUG)
    dct8_apply_warnings(test_dct8)
    add_test(NAME test_dct8 COMMAND test_dct8)
endif()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
