cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES native)  # (before project(), which would choose the compiler's oldest)
endif()
project(mmp_ppo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MMP_PPO_BUILD_SIMBA "Build SimBa residual-block PPO shared library" ON)
option(MMP_PPO_BUILD_RELU "Build the learner with ReLU instead of ELU hidden layers too (libmmp_ppo_relu)" ON)
option(MMP_PPO_BUILD_EXAMPLES "Build pure C++/CUDA PPO training example" ON)

set(MMP_PPO_CUTLASS "" CACHE PATH "Path to NVIDIA CUTLASS 4.x checkout (containing include/cutlass/cutlass.h)")
if(NOT MMP_PPO_CUTLASS AND DEFINED ENV{MMP_PPO_CUTLASS})
  set(MMP_PPO_CUTLASS "$ENV{MMP_PPO_CUTLASS}")
endif()
if(NOT MMP_PPO_CUTLASS AND EXISTS "$ENV{HOME}/dev/metamorphysics_external/cutlass/include/cutlass/cutlass.h")
  set(MMP_PPO_CUTLASS "$ENV{HOME}/dev/metamorphysics_external/cutlass")
endif()

find_package(CUDAToolkit REQUIRED)

if(MMP_PPO_CUTLASS AND EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
  message(STATUS "mmp_ppo: enabling CUTLASS fused epilogues & BF16 from ${MMP_PPO_CUTLASS}")
else()
  message(STATUS "mmp_ppo: CUTLASS not found; building cuBLASLt TF32/FP32 path only")
endif()

function(add_mmp_ppo name)  # the learner as a shared library; further arguments: definitions
  add_library(${name} SHARED src/MMP_PPO.cu)
  target_compile_definitions(${name} PRIVATE ${ARGN})
  target_include_directories(${name} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(${name} PRIVATE CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS})
  target_compile_options(${name} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --diag-suppress=20012>
  )
  if(MMP_PPO_CUTLASS AND EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
    target_compile_definitions(${name} PRIVATE MMP_PPO_CUTLASS)
    target_include_directories(${name} PRIVATE "${MMP_PPO_CUTLASS}/include")
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  endif()
endfunction()

add_mmp_ppo(mmp_ppo)
if(MMP_PPO_BUILD_RELU)
  add_mmp_ppo(mmp_ppo_relu MMP_PPO_RELU)
endif()

if(MMP_PPO_BUILD_SIMBA)
  add_library(mmp_ppo_simba SHARED src/MMP_PPO_SimBa.cu)
  target_link_libraries(mmp_ppo_simba PRIVATE CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS})
  target_compile_options(mmp_ppo_simba PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --diag-suppress=20012>
  )
  if(MMP_PPO_CUTLASS AND EXISTS "${MMP_PPO_CUTLASS}/include/cutlass/cutlass.h")
    target_compile_definitions(mmp_ppo_simba PRIVATE MMP_PPO_CUTLASS)
    target_include_directories(mmp_ppo_simba PRIVATE "${MMP_PPO_CUTLASS}/include")
    target_compile_options(mmp_ppo_simba PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  endif()
endif()

if(MMP_PPO_BUILD_EXAMPLES)
  add_executable(train_ppo_cpp examples/train_ppo_cpp.cu)
  target_link_libraries(train_ppo_cpp PRIVATE mmp_ppo CUDA::cudart)
  target_compile_options(train_ppo_cpp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
endif()
