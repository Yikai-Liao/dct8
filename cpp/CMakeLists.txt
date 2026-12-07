# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(dct8 VERSION 0.0.1 LANGUAGES C CXX)
endif()

option(DCT8_BUILD_TESTS "Build DCT8 correctness and concurrency tests" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_ENABLE_NATIVE_OPT "Enable target CPU microarchitectural flags (PRIVATE only)" ${PROJECT_IS_TOP_LEVEL})
option(DCT8_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(dct8_apply_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8 /permissive- $<$<BOOL:${DCT8_WARNINGS_AS_ERRORS}>:/WX>)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra $<$<BOOL:${DCT8_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
endfunction()

find_package(Threads REQUIRED)

# Mandatory, unconditional Google Highway discovery (no scalar fallback).
set(DCT8_HWY_TARGET "")
if(TARGET hwy::hwy)
    set(DCT8_HWY_TARGET hwy::hwy)
elseif(TARGET hwy)
    set(DCT8_HWY_TARGET hwy)
else()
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
        elseif(DEFINED HWY_INCLUDE_DIR AND EXISTS "${HWY_INCLUDE_DIR}/hwy/highway.h")
            find_library(DCT8_HWY_LIBRARY NAMES hwy)
            if(DCT8_HWY_LIBRARY)
                add_library(dct8_hwy_prebuilt UNKNOWN IMPORTED)
                set_target_properties(dct8_hwy_prebuilt PROPERTIES
                    IMPORTED_LOCATION "${DCT8_HWY_LIBRARY}"
                    INTERFACE_INCLUDE_DIRECTORIES "${HWY_INCLUDE_DIR}"
                )
                set(DCT8_HWY_TARGET dct8_hwy_prebuilt)
            endif()
        endif()
        if(NOT DCT8_HWY_TARGET)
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
endif()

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
endif()

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(DCT8_NATIVE_FLAGS "${DCT8_NATIVE_FLAGS}" PARENT_SCOPE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/dct8/jit_abi.h")
    # DCT8 compiled core static library (`libdct8.a`):
    # - Mandatory Google Highway linked PRIVATE (isolated to mark_sweep_simd.cpp)
    # - Never overrides ::operator new / ::operator delete
    # - Never leaks -mcpu=native / -march=native as INTERFACE
    set(DCT8_CORE_SOURCES
        src/os_vm.cpp
        src/lexical_arena.cpp
        src/va_pool.cpp
        src/heap.cpp
        src/mark_sweep_simd.cpp
    )
    set(DCT8_NATIVE_SOURCES
        src/os_vm.cpp
        src/lexical_arena.cpp
        src/va_pool.cpp
        src/heap.cpp
    )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/jit_abi.cpp")
        list(APPEND DCT8_CORE_SOURCES src/jit_abi.cpp)
        list(APPEND DCT8_NATIVE_SOURCES src/jit_abi.cpp)
    endif()
    add_library(dct8 STATIC ${DCT8_CORE_SOURCES})
    add_library(dct8::dct8 ALIAS dct8)

    set_target_properties(dct8 PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_features(dct8 PUBLIC cxx_std_20)
    target_include_directories(dct8
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(dct8
        PRIVATE ${DCT8_HWY_TARGET}
        PUBLIC  Threads::Threads
    )
    dct8_apply_warnings(dct8)
    if(DCT8_NATIVE_FLAGS)
        # Never pass -march=native / -mcpu=native to mark_sweep_simd.cpp so Highway's
        # HWY_EXPORT / HWY_DYNAMIC_DISPATCH preserves multi-ISA (AVX2 + AVX-512) dispatch.
        set_source_files_properties(
            ${DCT8_NATIVE_SOURCES}
            PROPERTIES COMPILE_OPTIONS "${DCT8_NATIVE_FLAGS}"
        )
    endif()

    # Opt-in global ::operator new / ::operator delete interposition (`libdct8_interpose.a`)
    add_library(dct8_interpose STATIC
        src/interpose.cpp
    )
    add_library(dct8::interpose ALIAS dct8_interpose)

    set_target_properties(dct8_interpose PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(dct8_interpose PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(dct8_interpose PUBLIC dct8::dct8)
    dct8_apply_warnings(dct8_interpose)
    if(DCT8_NATIVE_FLAGS)
        target_compile_options(dct8_interpose PRIVATE ${DCT8_NATIVE_FLAGS})
    endif()

    if(DCT8_BUILD_TESTS)
        enable_testing()

        add_executable(test_dct8 tests/test_dct8.cpp)
        set_target_properties(test_dct8 PROPERTIES CXX_EXTENSIONS OFF)
        target_link_libraries(test_dct8 PRIVATE dct8::dct8)
        target_compile_options(test_dct8 PRIVATE -O3 -UNDEBUG)
        target_compile_definitions(test_dct8 PRIVATE $<$<CONFIG:Debug>:DCT8_LIB_HAS_MANUAL_AUDIT_DF=1>)
        dct8_apply_warnings(test_dct8)
        add_test(NAME test_dct8 COMMAND test_dct8)

        add_executable(test_dct8_interpose tests/test_dct8_interpose.cpp)
        set_target_properties(test_dct8_interpose PROPERTIES CXX_EXTENSIONS OFF)
        target_link_libraries(test_dct8_interpose PRIVATE dct8::interpose)
        target_compile_options(test_dct8_interpose PRIVATE -O3 -UNDEBUG)
        dct8_apply_warnings(test_dct8_interpose)
        add_test(NAME test_dct8_interpose COMMAND test_dct8_interpose)

        add_executable(test_jit_abi_c tests/test_jit_abi_c.c)
        set_target_properties(test_jit_abi_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        target_link_libraries(test_jit_abi_c PRIVATE dct8::dct8)
        target_compile_options(test_jit_abi_c PRIVATE -O3 -UNDEBUG -Wall -Wextra -Wpedantic)
        add_test(NAME test_jit_abi_c COMMAND test_jit_abi_c)

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dct8_oracle.cpp")
            add_executable(test_dct8_oracle tests/test_dct8_oracle.cpp)
            set_target_properties(test_dct8_oracle PROPERTIES CXX_EXTENSIONS OFF)
            target_link_libraries(test_dct8_oracle PRIVATE dct8::dct8)
            target_compile_options(test_dct8_oracle PRIVATE -O3 -UNDEBUG)
            dct8_apply_warnings(test_dct8_oracle)
            add_test(NAME test_dct8_oracle COMMAND test_dct8_oracle)
        endif()
    endif()

    include(GNUInstallDirs)
    install(TARGETS dct8 dct8_interpose ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    # Baseline snapshot fallback used solely when Foundry swaps cpp/include to pre-1.0 main.
    add_library(dct8 INTERFACE)
    add_library(dct8::dct8 ALIAS dct8)
    add_library(dct8::interpose ALIAS dct8)
    target_compile_features(dct8 INTERFACE cxx_std_20)
    target_include_directories(dct8 INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
    target_link_libraries(dct8 INTERFACE ${DCT8_HWY_TARGET} Threads::Threads)
    if(DCT8_NATIVE_FLAGS)
        target_compile_options(dct8 INTERFACE ${DCT8_NATIVE_FLAGS})
    endif()
endif()
