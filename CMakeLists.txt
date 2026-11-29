cmake_minimum_required(VERSION 3.23)

option(BUILD_SHARED_LIBS "Build startorch as a shared library" ON)
option(BUILD_TESTS "Build startorch unit tests" ON)
option(BUILD_EXAMPLES "Build startorch example binaries" ON)
option(ENABLE_CXX_23 "Enable C++23 support for startorch" ON)
option(ENABLE_CUDA_TOOLKIT "Enable CUDA support for startorch" ON)

if(ENABLE_CUDA_TOOLKIT)
    project(startorch VERSION 0.1.0 LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED YES)
    set(CMAKE_CUDA_EXTENSIONS OFF)
else()
    project(startorch VERSION 0.1.0 LANGUAGES CXX)
endif()

if(ENABLE_CXX_23)
    set(CMAKE_CXX_STANDARD 23)
else()
    set(CMAKE_CXX_STANDARD 20)
endif()

set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(ENABLE_CUDA_TOOLKIT)
    find_package(CUDAToolkit REQUIRED)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "native")
    endif()
endif()

add_library(startorch)
add_library(startorch::startorch ALIAS startorch)

target_sources(
    startorch
    PRIVATE
        src/darkside/kernel.cu
        src/startorch/common/literals.cpp
        src/startorch/common/utilities.cpp
        src/startorch/memory/allocator.cpp
        src/startorch/memory/buffer.cpp
        src/startorch/system/memory.cpp
        src/startorch/system/device.cpp
)

target_include_directories(
    startorch
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(ENABLE_CXX_23)
    target_compile_definitions(startorch PUBLIC STARTORCH_ENABLE_CXX_23=1)
else()
    target_compile_definitions(startorch PUBLIC STARTORCH_ENABLE_CXX_23=0)
endif()

if(ENABLE_CUDA_TOOLKIT)
    target_compile_definitions(startorch PUBLIC STARTORCH_ENABLE_CUDA_TOOLKIT=1)
    target_link_libraries(startorch PRIVATE CUDA::cudart)

    set_target_properties(
        startorch
        PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    )
else()
    target_compile_definitions(startorch PUBLIC STARTORCH_ENABLE_CUDA_TOOLKIT=0)
endif()

if(BUILD_SHARED_LIBS)
    include(GenerateExportHeader)
    generate_export_header(startorch)
endif()

if(BUILD_EXAMPLES)
    add_executable(startorch_example examples/example.cpp)
    target_link_libraries(startorch_example PRIVATE startorch::startorch)
endif()

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)

    FetchContent_Declare(
        googletest
        URL
            https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(
        startorch_test
        tests/test.cpp
        tests/test_memory.cpp
        tests/test_device.cpp
    )

    target_link_libraries(
        startorch_test
        PRIVATE startorch::startorch GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(startorch_test)
endif()
