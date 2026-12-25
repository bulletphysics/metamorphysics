cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  project(SpongeRub LANGUAGES CXX CUDA)
endif()

get_filename_component(MMP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

# Locate Bullet 4 core: -DB4_DIR -> $ENV{B4_DIR} -> third_party/bullet4 -> ../bullet4
set(B4_DIR "" CACHE PATH "Path to Bullet 4 repo root")
if(NOT B4_DIR AND DEFINED ENV{B4_DIR})
  set(B4_DIR "$ENV{B4_DIR}")
endif()
if(NOT B4_DIR)
  if(EXISTS "${MMP_ROOT}/third_party/bullet4/src/bullet4/deformable/kernels/deformable_material.h")
    set(B4_DIR "${MMP_ROOT}/third_party/bullet4")
  elseif(EXISTS "${MMP_ROOT}/../bullet4/src/bullet4/deformable/kernels/deformable_material.h")
    get_filename_component(B4_DIR "${MMP_ROOT}/../bullet4" ABSOLUTE)
  endif()
endif()
if(NOT EXISTS "${B4_DIR}/src/bullet4/deformable/kernels/deformable_material.h")
  message(FATAL_ERROR
    "Could not locate Bullet 4 deformable_material.h at '${B4_DIR}'. "
    "Place Bullet 4 at third_party/bullet4, ../bullet4, or set B4_DIR=/path/to/bullet4.")
endif()

if(EXISTS "${B4_DIR}/src/bullet4/cuda_architectures.cmake")
  include("${B4_DIR}/src/bullet4/cuda_architectures.cmake")
endif()

find_package(CUDAToolkit REQUIRED)
add_library(mmp_sponge SHARED Sponge.cu)
target_include_directories(mmp_sponge PRIVATE "${B4_DIR}/src")
target_compile_features(mmp_sponge PRIVATE cuda_std_17)
target_link_libraries(mmp_sponge PRIVATE CUDA::cublas CUDA::cuda_driver)
