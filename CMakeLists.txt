cmake_minimum_required(VERSION 3.22)
project(aphelion_gate LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

option(APHELION_USE_BF16 "Enable native BF16 compute" OFF)

find_package(CUDAToolkit REQUIRED)

add_library(aphelion_core STATIC
    src/core/arena.cu
    src/kernels/rmsnorm.cu
    src/kernels/gemm.cu
    src/kernels/swiglu.cu
    src/kernels/rope_qknorm.cu
    src/kernels/attention.cu
)

target_include_directories(aphelion_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aphelion_core PUBLIC CUDA::cudart CUDA::cublasLt)

if(APHELION_USE_BF16)
    target_compile_definitions(aphelion_core PUBLIC APHELION_BF16=1)
endif()

add_executable(test_parity tests/test_parity.cu)
target_link_libraries(test_parity PRIVATE aphelion_core)