#
# Metamorphysics: Python module (`import metamorphysics`) and unified C++/CUDA PPO learner
# built on top of Bullet 4 (pure C++/CUDA + multi-threaded CPU physics engine).
#
# Quick build (CUDA + CPU engine side-by-side):
#   cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-cuda -j
#   PYTHONPATH=build-cuda python tests/smoke.py
#
# CPU-only build (no CUDA toolkit or GPU required; supports cross-platform determinism):
#   cmake -S . -B build-cpu -G Ninja -DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-cpu -j
#   PYTHONPATH=build-cpu python tests/smoke.py
#
# pip / uv editable or wheel install runs this same CMakeLists.txt via mmp_build_backend.py.
#
cmake_minimum_required(VERSION 3.24)

option(B4_CPU "Build only the CPU backend: no CUDA toolkit; kernels run multi-threaded on the host" OFF)
option(MMP_CPU "Alias for B4_CPU (backward compatibility)" OFF)
if(MMP_CPU)
  set(B4_CPU ON CACHE BOOL "" FORCE)
endif()

option(B4_CROSS_PLATFORM_DETERMINISTIC "Bitwise deterministic CPU simulation across architectures and compilers" OFF)
option(B4_CPU_DISABLE_SIMD "Disable explicit CPU SIMD (use portable scalar fallback)" OFF)

if(NOT B4_CPU)
  if(NOT DEFINED CMAKE_CUDA_COMPILER)
    find_program(CMAKE_CUDA_COMPILER nvcc
      HINTS ENV CUDACXX ENV CUDA_HOME ENV CUDA_PATH ENV CUDAToolkit_ROOT
      PATHS /usr/local/cuda
      PATH_SUFFIXES bin)
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  project(MetamorphysicsPython LANGUAGES CXX CUDA)
else()
  project(MetamorphysicsPython LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT B4_CPU)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Locate Bullet 4 core engine: -DB4_DIR / $B4_DIR -> third_party/bullet4 -> sibling ../bullet4
set(B4_DIR "" CACHE PATH "Path to Bullet 4 repository root (containing src/bullet4/CMakeLists.txt)")
if(NOT B4_DIR AND DEFINED ENV{B4_DIR})
  set(B4_DIR "$ENV{B4_DIR}")
endif()
if(NOT B4_DIR)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bullet4/src/bullet4/CMakeLists.txt")
    set(B4_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bullet4")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../bullet4/src/bullet4/CMakeLists.txt")
    get_filename_component(B4_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../bullet4" ABSOLUTE)
  endif()
endif()

set(B4_CORE_DIR "${B4_DIR}/src/bullet4")
if(NOT EXISTS "${B4_CORE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "Could not find Bullet 4 core at '${B4_CORE_DIR}'.\n"
    "  Initialize third_party/bullet4, place bullet4 as a sibling checkout (../bullet4),\n"
    "  or pass -DB4_DIR=/path/to/bullet4.")
endif()
message(STATUS "metamorphysics: using Bullet 4 from ${B4_DIR}")

# Lockstep release version check against Bullet 4's root VERSION (SemVer 2.0 <-> PEP 440).
option(MMP_ALLOW_VERSION_MISMATCH "Allow configuring Metamorphysics against a different Bullet 4 VERSION" OFF)
set(_MMP_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
set(_MMP_PYPROJECT_FILE "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
set(_B4_VERSION_FILE "${B4_DIR}/VERSION")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_MMP_VERSION_FILE}" "${_MMP_PYPROJECT_FILE}")
file(STRINGS "${_MMP_VERSION_FILE}" MMP_VERSION_STRING LIMIT_COUNT 1)
string(STRIP "${MMP_VERSION_STRING}" MMP_VERSION_STRING)
file(READ "${_MMP_PYPROJECT_FILE}" _MMP_PYPROJECT_TEXT)
if(_MMP_PYPROJECT_TEXT MATCHES "version[ \t]*=[ \t]*\"([^\"]+)\"")
  set(_MMP_PYPROJECT_VER "${CMAKE_MATCH_1}")
  if(NOT _MMP_PYPROJECT_VER STREQUAL MMP_VERSION_STRING)
    message(FATAL_ERROR
      "Metamorphysics version mismatch: VERSION has '${MMP_VERSION_STRING}' but pyproject.toml has '${_MMP_PYPROJECT_VER}'.\n"
      "  Keep metamorphysics/VERSION and metamorphysics/pyproject.toml identical.")
  endif()
endif()
if(EXISTS "${_B4_VERSION_FILE}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_B4_VERSION_FILE}")
  file(STRINGS "${_B4_VERSION_FILE}" B4_VERSION_STRING LIMIT_COUNT 1)
  string(STRIP "${B4_VERSION_STRING}" B4_VERSION_STRING)
  set(_B4_VERSION_PEP440 "${B4_VERSION_STRING}")
  string(REGEX REPLACE "-alpha\\.([0-9]+)$" "a\\1" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  string(REGEX REPLACE "-alpha$" "a0" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  string(REGEX REPLACE "-beta\\.([0-9]+)$" "b\\1" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  string(REGEX REPLACE "-beta$" "b0" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  string(REGEX REPLACE "-rc\\.([0-9]+)$" "rc\\1" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  string(REGEX REPLACE "-rc$" "rc0" _B4_VERSION_PEP440 "${_B4_VERSION_PEP440}")
  if(NOT MMP_ALLOW_VERSION_MISMATCH AND NOT MMP_VERSION_STRING STREQUAL _B4_VERSION_PEP440)
    message(FATAL_ERROR
      "Lockstep version mismatch between Metamorphysics and Bullet 4:\n"
      "  metamorphysics/VERSION : ${MMP_VERSION_STRING}\n"
      "  ${_B4_VERSION_FILE} : ${B4_VERSION_STRING} (PEP 440: ${_B4_VERSION_PEP440})\n"
      "  Update both repos together, or pass -DMMP_ALLOW_VERSION_MISMATCH=ON for local dev.")
  endif()
else()
  set(B4_VERSION_STRING "${MMP_VERSION_STRING}")
endif()
message(STATUS "metamorphysics: version ${MMP_VERSION_STRING} (Bullet 4 ${B4_VERSION_STRING})")

if(NOT B4_CPU)
  include("${B4_CORE_DIR}/cuda_architectures.cmake")
endif()

add_subdirectory("${B4_CORE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/bullet4")

# Use the interpreter on PATH (e.g., active conda env) without linking libpython.
set(Python_FIND_STRATEGY LOCATION)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# Resolve pybind11 from that exact Python interpreter.
if(NOT pybind11_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_QUERY_RESULT
    ERROR_QUIET)
  if(PYBIND11_QUERY_RESULT EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
    set(pybind11_DIR "${PYBIND11_CMAKE_DIR}")
  else()
    message(FATAL_ERROR
      "pybind11 is not installed for ${Python_EXECUTABLE}.\n"
      "  Install it: ${Python_EXECUTABLE} -m pip install 'pybind11>=2.13'\n"
      "  or pass -Dpybind11_DIR=<dir>")
  endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

set(BINDINGS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bindings")
set(B4_COMMON_EXAMPLES_DIR "${B4_DIR}/examples/common")
set(B4_WAVEFRONT_DIR "${B4_DIR}/third_party/bullet_wavefront")

set(METAMORPHYSICS_MODULE_CU_SOURCES
  "${BINDINGS_DIR}/profile_counts_cuda.cu"
  "${B4_COMMON_EXAMPLES_DIR}/render_sync_cuda.cu"
  "${B4_COMMON_EXAMPLES_DIR}/seam_exchange_cuda.cu"
  "${BINDINGS_DIR}/robot_halo_cuda.cu"
  "${BINDINGS_DIR}/piper_cuda.cu"
  "${BINDINGS_DIR}/cloth_cuda.cu"
  "${BINDINGS_DIR}/soft_surface_cuda.cu"
  "${BINDINGS_DIR}/house_ants_cuda.cu")

set(METAMORPHYSICS_MODULE_SOURCES
  "${BINDINGS_DIR}/piper_bindings.cpp"
  "${BINDINGS_DIR}/sdf_bindings.cpp"
  "${BINDINGS_DIR}/dat_bindings.cpp"
  "${BINDINGS_DIR}/cloth_bindings.cpp"
  "${BINDINGS_DIR}/deformable_bindings.cpp"
  "${BINDINGS_DIR}/cloth_cells.cpp"
  "${BINDINGS_DIR}/house_ants_bindings.cpp"
  "${BINDINGS_DIR}/rotation_bindings.cpp"
  "${BINDINGS_DIR}/warmstart_bindings.cpp"
  "${BINDINGS_DIR}/kernel_switch_bindings.cpp"
  "${B4_WAVEFRONT_DIR}/tiny_obj_loader.cpp"
  "${BINDINGS_DIR}/mesh_query_bindings.cpp")

if(B4_CPU)
  mmp_cpu_compile_cu_as_cxx(${METAMORPHYSICS_MODULE_CU_SOURCES})
else()
  list(APPEND METAMORPHYSICS_MODULE_CU_SOURCES "${BINDINGS_DIR}/neural_clock_cuda.cu")
  list(APPEND METAMORPHYSICS_MODULE_SOURCES "${BINDINGS_DIR}/neural_clock_bindings.cpp")
endif()

if(B4_CPU)
  set(MMP_PYTHON_MODULE metamorphysics_cpu)
else()
  set(MMP_PYTHON_MODULE metamorphysics)
endif()

pybind11_add_module(${MMP_PYTHON_MODULE}
  "${BINDINGS_DIR}/metamorphysics_module.cpp"
  ${METAMORPHYSICS_MODULE_CU_SOURCES}
  ${METAMORPHYSICS_MODULE_SOURCES})

# Embed world_split.py and world_frontend.py into the extension module as raw strings.
set(MMP_WORLD_INC "${CMAKE_CURRENT_BINARY_DIR}/generated/world_frontend.inc")
file(WRITE "${MMP_WORLD_INC}.new" "// Generated from bindings/world_split.py and bindings/world_frontend.py by CMakeLists.txt.\n")
foreach(MMP_PY IN ITEMS "world_split.py:kWorldSplit" "world_frontend.py:kWorldFrontend")
  string(REPLACE ":" ";" MMP_PY "${MMP_PY}")
  list(GET MMP_PY 0 MMP_PY_FILE)
  list(GET MMP_PY 1 MMP_PY_NAME)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${BINDINGS_DIR}/${MMP_PY_FILE}")
  file(READ "${BINDINGS_DIR}/${MMP_PY_FILE}" MMP_PY_SOURCE)
  file(APPEND "${MMP_WORLD_INC}.new" "static const char* const ${MMP_PY_NAME} = R\"MMPFRONTEND(")
  file(APPEND "${MMP_WORLD_INC}.new" "${MMP_PY_SOURCE}")
  file(APPEND "${MMP_WORLD_INC}.new" ")MMPFRONTEND\";\n")
endforeach()
configure_file("${MMP_WORLD_INC}.new" "${MMP_WORLD_INC}" COPYONLY)

target_include_directories(${MMP_PYTHON_MODULE} PRIVATE
  "${BINDINGS_DIR}"
  "${B4_COMMON_EXAMPLES_DIR}"
  "${B4_WAVEFRONT_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(${MMP_PYTHON_MODULE} PRIVATE
  MMP_PYTHON_MODULE=${MMP_PYTHON_MODULE}
  MMP_VERSION_STRING="${MMP_VERSION_STRING}"
  B4_VERSION_STRING="${B4_VERSION_STRING}")

if(B4_CPU)
  target_link_libraries(${MMP_PYTHON_MODULE} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,Bullet4>")
else()
  target_link_libraries(${MMP_PYTHON_MODULE} PRIVATE Bullet4)
  if(UNIX AND NOT APPLE)
    target_link_options(${MMP_PYTHON_MODULE} PRIVATE
      "LINKER:--wrap=cudaMalloc,--wrap=cudaMallocAsync,--wrap=cudaFreeAsync")
  endif()
endif()
set_target_properties(${MMP_PYTHON_MODULE} PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  CXX_STANDARD 17)

# Pure Python runtime modules exposed via metamorphysics.__path__.
foreach(source cli.py robots.py tds_coupling.py aruco.py aruco.cu)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/python/${source}" "_mmp_modules/${source}" COPYONLY)
endforeach()

# Bundled TDS Python modules (pytinydiffsim, pytinydiffsim_ad, pytinydiffsim_dual,
# pytinykernels, pytinyopengl3, pytinypathtracer, tds_bake). Auto-enabled when TDS
# C++ headers (with CppAD/CppADCodeGen) are found; disable with -DMMP_BUILD_TDS=OFF.
set(MMP_TDS_DIR "" CACHE PATH "Path to tiny-differentiable-simulator checkout (for MMP_BUILD_TDS=ON)")
if(NOT MMP_TDS_DIR AND DEFINED ENV{TDS_ROOT})
  set(MMP_TDS_DIR "$ENV{TDS_ROOT}")
endif()
if(NOT MMP_TDS_DIR)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tiny-differentiable-simulator/src/multi_body.hpp")
    set(MMP_TDS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tiny-differentiable-simulator")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tiny-differentiable-simulator/src/multi_body.hpp")
    get_filename_component(MMP_TDS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tiny-differentiable-simulator" ABSOLUTE)
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../erwin/tiny-differentiable-simulator/src/multi_body.hpp")
    get_filename_component(MMP_TDS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../erwin/tiny-differentiable-simulator" ABSOLUTE)
  endif()
endif()
set(_MMP_TDS_DEFAULT OFF)
if(EXISTS "${MMP_TDS_DIR}/src/multi_body.hpp" AND
   EXISTS "${MMP_TDS_DIR}/third_party/CppAD/include/cppad/cppad.hpp" AND
   EXISTS "${MMP_TDS_DIR}/third_party/CppADCodeGen/include/cppad/cg.hpp")
  set(_MMP_TDS_DEFAULT ON)
endif()
option(MMP_BUILD_TDS "Build bundled TDS Python modules (tds_bake, pytinydiffsim*, pytinyopengl3, TinyPathTracer)" ${_MMP_TDS_DEFAULT})
if(MMP_BUILD_TDS)
  if(NOT EXISTS "${MMP_TDS_DIR}/src/multi_body.hpp")
    message(FATAL_ERROR "MMP_BUILD_TDS=ON could not find TDS at '${MMP_TDS_DIR}'. Pass -DMMP_TDS_DIR=/path/to/tds.")
  endif()
  message(STATUS "metamorphysics: building bundled TDS from ${MMP_TDS_DIR}")
  enable_language(C)
  add_subdirectory(bindings/tds)
endif()

# Unified C++/CUDA PPO learner wired into _mmp_modules/ppo/ for `import metamorphysics.ppo`.
# Prefer bullet4/extras/mmp_ppo as the single source of truth when present; fall back to local mmp_ppo/.
if(NOT B4_CPU)
  option(MMP_BUILD_PPO "Build and ship the unified CUDA PPO learner (mmp_ppo) with metamorphysics" ON)
  set(_MMP_PPO_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mmp_ppo")
  if(EXISTS "${B4_DIR}/extras/mmp_ppo/CMakeLists.txt")
    set(_MMP_PPO_SRC_DIR "${B4_DIR}/extras/mmp_ppo")
  endif()
  if(MMP_BUILD_PPO AND EXISTS "${_MMP_PPO_SRC_DIR}/CMakeLists.txt")
    set(ppo_dir "${CMAKE_CURRENT_BINARY_DIR}/_mmp_modules/ppo")
    set(MMP_PPO_SHARED ON CACHE BOOL "" FORCE)
    set(MMP_PPO_BUILD_RELU ON CACHE BOOL "" FORCE)
    set(MMP_PPO_BUILD_SIMBA ON CACHE BOOL "" FORCE)
    set(MMP_PPO_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${_MMP_PPO_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/mmp_ppo")
    foreach(lib mmp_ppo mmp_ppo_relu mmp_ppo_simba)
      if(TARGET ${lib})
        set_target_properties(${lib} PROPERTIES
          LIBRARY_OUTPUT_DIRECTORY "${ppo_dir}/$<0:>"
          RUNTIME_OUTPUT_DIRECTORY "${ppo_dir}/$<0:>"
          WINDOWS_EXPORT_ALL_SYMBOLS ON)
      endif()
    endforeach()
    file(GLOB MMP_PPO_PY_FILES "${CMAKE_CURRENT_SOURCE_DIR}/mmp_ppo/python/mmp_ppo/*.py")
    foreach(py_file ${MMP_PPO_PY_FILES})
      get_filename_component(py_name "${py_file}" NAME)
      configure_file("${py_file}" "${ppo_dir}/${py_name}" COPYONLY)
    endforeach()
    foreach(src_file MMP_PPO.cu MMP_PPO_cutlass.cuh mmp_ppo_value.cuh MMP_PPO_SimBa.cu)
      if(EXISTS "${_MMP_PPO_SRC_DIR}/src/${src_file}")
        configure_file("${_MMP_PPO_SRC_DIR}/src/${src_file}" "${ppo_dir}/src/${src_file}" COPYONLY)
      endif()
    endforeach()
    configure_file("${_MMP_PPO_SRC_DIR}/include/mmp_ppo.h" "${ppo_dir}/include/mmp_ppo.h" COPYONLY)
  endif()
endif()

# Build metamorphysics_cpu beside CUDA metamorphysics so World(device="cpu") works out of the box.
option(MMP_BUILD_CPU_ENGINE "Build the CPU engine (metamorphysics_cpu) beside the CUDA module, for World(device='cpu')" ON)
if(NOT B4_CPU AND MMP_BUILD_CPU_ENGINE)
  include(ExternalProject)
  set(MMP_CPU_ENGINE_ARGS
    -DB4_CPU=ON
    -DB4_DIR=${B4_DIR}
    -DB4_CROSS_PLATFORM_DETERMINISTIC=${B4_CROSS_PLATFORM_DETERMINISTIC}
    -DB4_CPU_DISABLE_SIMD=${B4_CPU_DISABLE_SIMD}
    -DMMP_BUILD_TDS=OFF
    -DMMP_BUILD_BROWSER=OFF
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DPython_EXECUTABLE=${Python_EXECUTABLE}
    -Dpybind11_DIR=${pybind11_DIR}
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR})
  if(CMAKE_C_COMPILER)
    list(APPEND MMP_CPU_ENGINE_ARGS -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
  endif()
  if(DEFINED B4_CPU_ARCH)
    list(APPEND MMP_CPU_ENGINE_ARGS -DB4_CPU_ARCH=${B4_CPU_ARCH})
  endif()
  ExternalProject_Add(metamorphysics_cpu_engine
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/cpu-engine"
    CMAKE_ARGS ${MMP_CPU_ENGINE_ARGS}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target metamorphysics_cpu
    INSTALL_COMMAND ""
    BUILD_ALWAYS ON
    USES_TERMINAL_BUILD ON)
endif()

# Optional Bullet 4 reusable Dear ImGui Example Browser Python bindings (`import b4_browser`).
option(MMP_BUILD_BROWSER "Build b4_browser Python module reusing Bullet 4's Dear ImGui Example Browser" ON)
if(MMP_BUILD_BROWSER AND EXISTS "${B4_DIR}/examples/browser/CMakeLists.txt" AND EXISTS "${B4_DIR}/examples/visualizer/CMakeLists.txt")
  enable_language(C)
  if(NOT TARGET opengl_window)
    add_subdirectory("${B4_DIR}/examples/visualizer" "${CMAKE_CURRENT_BINARY_DIR}/b4_visualizer" EXCLUDE_FROM_ALL)
  endif()
  if(NOT TARGET b4_example_browser)
    add_subdirectory("${B4_DIR}/examples/browser" "${CMAKE_CURRENT_BINARY_DIR}/b4_browser_lib" EXCLUDE_FROM_ALL)
  endif()
  pybind11_add_module(b4_browser MODULE "${BINDINGS_DIR}/browser_module.cpp")
  target_include_directories(b4_browser PRIVATE "${B4_DIR}/examples")
  target_link_libraries(b4_browser PRIVATE b4_builtin_samples b4_example_browser Bullet4)
  # Wheels copy this build artifact directly. Resolve the bundled PPO library relative to the module.
  set_target_properties(b4_browser PROPERTIES
    BUILD_RPATH_USE_ORIGIN TRUE
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<0:>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<0:>")
endif()

include(CTest)
if(BUILD_TESTING)
  add_test(NAME Smoke
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:${MMP_PYTHON_MODULE}>"
      "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.py")
endif()

message(STATUS "metamorphysics: python   ${Python_EXECUTABLE} (${Python_VERSION})")
message(STATUS "metamorphysics: pybind11 ${pybind11_VERSION} from ${pybind11_DIR}")
