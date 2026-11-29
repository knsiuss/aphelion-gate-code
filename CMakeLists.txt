cmake_minimum_required(VERSION 3.22)
project(aphelion_gate LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

option(APHELION_USE_BF16 "Enable native BF16 compute (requires SM >= 80)" OFF)
option(APHELION_USE_NCCL "Enable multi-GPU Data Parallel via NCCL" OFF)

find_package(CUDAToolkit REQUIRED)

add_library(aphelion_core STATIC
    src/core/arena.cu
    src/core/checkpoint.cpp
    src/core/dataloader.cpp
    src/core/router_dataloader.cpp
    src/core/calibration.cpp
    src/core/router_checkpoint.cpp
    src/kernels/rmsnorm.cu
    src/kernels/gemm.cu
    src/kernels/swiglu.cu
    src/kernels/rope_qknorm.cu
    src/kernels/attention.cu
    src/kernels/loss_chunked.cu
    src/kernels/adamw.cu
    src/kernels/grad_clip.cu
    src/kernels/cast.cu
    src/model/gate_v0.cu
    src/model/router_head.cu
)

target_include_directories(aphelion_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aphelion_core PUBLIC CUDA::cudart CUDA::cublasLt)

if(APHELION_USE_BF16)
    target_compile_definitions(aphelion_core PUBLIC APHELION_BF16=1)
endif()

target_compile_options(aphelion_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

if(NOT APHELION_USE_BF16)
    add_executable(test_parity tests/test_parity.cu)
    target_link_libraries(test_parity PRIVATE aphelion_core)
endif()

add_executable(test_determinism tests/test_determinism.cu)
target_link_libraries(test_determinism PRIVATE aphelion_core)

add_executable(test_dataloader tests/test_dataloader.cpp)
target_link_libraries(test_dataloader PRIVATE aphelion_core)

add_executable(aphelion_train src/train.cu)
target_link_libraries(aphelion_train PRIVATE aphelion_core)
if(APHELION_USE_NCCL)
    find_path(NCCL_INCLUDE_DIR nccl.h HINTS /usr/include /usr/local/cuda/include)
    find_library(NCCL_LIBRARY nccl HINTS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
    if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
        message(FATAL_ERROR "APHELION_USE_NCCL=ON but nccl.h or libnccl not found")
    endif()
    target_include_directories(aphelion_train PRIVATE ${NCCL_INCLUDE_DIR})
    target_link_libraries(aphelion_train PRIVATE ${NCCL_LIBRARY})
    target_compile_definitions(aphelion_train PRIVATE APHELION_NCCL=1)
endif()


add_executable(aphelion_generate src/generate.cu)
target_link_libraries(aphelion_generate PRIVATE aphelion_core)

add_executable(test_equivariance tests/test_equivariance.cu)
target_link_libraries(test_equivariance PRIVATE aphelion_core)

add_executable(test_end2end_router tests/test_end2end_router.cu)
target_link_libraries(test_end2end_router PRIVATE aphelion_core)

add_executable(test_bf16_cast tests/test_bf16_cast.cu)
target_link_libraries(test_bf16_cast PRIVATE aphelion_core)

add_executable(test_router_dataloader tests/test_router_dataloader.cpp)
target_link_libraries(test_router_dataloader PRIVATE aphelion_core)

add_executable(test_calibration tests/test_calibration.cpp)
target_link_libraries(test_calibration PRIVATE aphelion_core)

add_executable(aphelion_train_router src/train_router.cu)
target_link_libraries(aphelion_train_router PRIVATE aphelion_core)

add_executable(test_router_checkpoint tests/test_router_checkpoint.cu)
target_link_libraries(test_router_checkpoint PRIVATE aphelion_core)

add_executable(aphelion_infer_router src/infer_router.cu)
target_link_libraries(aphelion_infer_router PRIVATE aphelion_core)