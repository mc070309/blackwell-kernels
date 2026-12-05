cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "CUDA architectures (sm_120a = Blackwell GeForce/RTX 50 w/ native FP4 PTX)" FORCE)
endif()

project(blackwell_kernels VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(BLACKWELL_KERNELS_BUILD_TESTS "Build numerical correctness test suite" ON)
option(BLACKWELL_KERNELS_BUILD_BENCHMARKS "Build microbenchmark suite" ON)

find_package(CUDAToolkit REQUIRED)

add_library(blackwell_kernels STATIC
    src/arena.cu
    src/safetensors.cpp
    src/mxfp8.cu
    src/nvfp4.cu
    src/gemm.cu
    src/norm.cu
    src/activation.cu
    src/rope.cu
    src/attention.cu
    src/sampling.cu
)
add_library(blackwell::kernels ALIAS blackwell_kernels)

target_include_directories(blackwell_kernels
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

set_target_properties(blackwell_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(blackwell_kernels
    PUBLIC
        CUDA::cudart
        CUDA::cublasLt
)

target_compile_options(blackwell_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)

if(MSVC)
    target_compile_options(blackwell_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
else()
    target_compile_options(blackwell_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
    )
endif()

if(BLACKWELL_KERNELS_BUILD_TESTS)
    add_executable(test_kernels tests/test_kernels.cu)
    target_link_libraries(test_kernels PRIVATE blackwell::kernels)
    target_compile_options(test_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
    )
    if(MSVC)
        target_compile_options(test_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
endif()

if(BLACKWELL_KERNELS_BUILD_BENCHMARKS)
    add_executable(bench_kernels benchmarks/bench_kernels.cu)
    target_link_libraries(bench_kernels PRIVATE blackwell::kernels)
    target_compile_options(bench_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
    )
    if(MSVC)
        target_compile_options(bench_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
endif()
