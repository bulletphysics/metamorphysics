# Bundled TDS Python modules (pytinydiffsim, pytinydiffsim_ad, pytinydiffsim_dual,
# pytinykernels, pytinyopengl3, pytinypathtracer, tds_bake including coop and wgsl,
# and path-tracer cubins). The Python binding sources live here; C++ headers,
# third-party deps (CppAD, CppADCodeGen, Eigen3, tinyxml2), and robot assets come
# from MMP_TDS_DIR, and the OpenGL3/PathTracer visualizer comes from Bullet 4.
set(tds "${MMP_TDS_DIR}")
set(deps "${tds}/third_party")
set(here "${CMAKE_CURRENT_SOURCE_DIR}")
set(output "${CMAKE_BINARY_DIR}/_mmp_modules")

if(NOT EXISTS "${deps}/CppAD/include/cppad/cppad.hpp" OR
   NOT EXISTS "${deps}/CppADCodeGen/include/cppad/cg.hpp")
  message(FATAL_ERROR
    "MMP_BUILD_TDS=ON requires CppAD and CppADCodeGen inside ${tds}/third_party.\n"
    "  Initialize them inside TDS or build core Metamorphysics with -DMMP_BUILD_TDS=OFF.")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(DL "${CMAKE_DL_LIBS}")
add_subdirectory("${deps}/tinyxml2" tinyxml2 EXCLUDE_FROM_ALL)
if(EXISTS "${B4_DIR}/examples/visualizer/CMakeLists.txt")
  set(vis_root "${B4_DIR}/examples/visualizer")
  set(vis_inc "${B4_DIR}/examples")
  if(NOT TARGET opengl_window)
    add_subdirectory("${vis_root}" "${CMAKE_BINARY_DIR}/b4_visualizer" EXCLUDE_FROM_ALL)
  endif()
else()
  set(vis_root "${tds}/src/visualizer")
  set(vis_inc "${tds}/src")
  add_subdirectory("${deps}/dear_imgui" dear_imgui EXCLUDE_FROM_ALL)
  add_subdirectory("${tds}/src/visualizer/opengl" opengl_window EXCLUDE_FROM_ALL)
endif()

# Pure Python TDS runtime modules (tds_bake, pytinyopengl3 helpers).
foreach(source __init__ __main__ baked baking batch examples render urdf world wgsl)
  if(EXISTS "${here}/tds_bake/${source}.py")
    configure_file("${here}/tds_bake/${source}.py" "${output}/tds_bake/${source}.py" COPYONLY)
  endif()
endforeach()
if(EXISTS "${here}/tds_bake/wgsl_check.html")
  configure_file("${here}/tds_bake/wgsl_check.html" "${output}/tds_bake/wgsl_check.html" COPYONLY)
endif()
if(IS_DIRECTORY "${here}/tds_bake/coop")
  file(GLOB_RECURSE coop_files CONFIGURE_DEPENDS RELATIVE "${here}" "${here}/tds_bake/coop/*.py")
  foreach(cf IN LISTS coop_files)
    configure_file("${here}/${cf}" "${output}/${cf}" COPYONLY)
  endforeach()
  # the kernels that coop compiles at run time
  foreach(kernel newton_kernel.h limb_kernel.h)
    configure_file("${tds}/src/newton/${kernel}" "${output}/tds_bake/coop/${kernel}" COPYONLY)
  endforeach()
endif()
foreach(helper pytinyopengl3_imgui.py pytinyopengl3_nvrtc.py)
  if(EXISTS "${here}/${helper}")
    configure_file("${here}/${helper}" "${output}/${helper}" COPYONLY)
  endif()
endforeach()

configure_file("${tds}/LICENSE" "${output}/LICENSE-TDS" COPYONLY)
configure_file("${tds}/data/__init__.py" "${output}/pytinydiffsim_data/__init__.py" COPYONLY)
foreach(robot unitree_g1 laikago piper)
  if(IS_DIRECTORY "${tds}/data/${robot}")
    file(GLOB_RECURSE assets CONFIGURE_DEPENDS RELATIVE "${tds}/data" "${tds}/data/${robot}/*")
    foreach(asset IN LISTS assets)
      configure_file("${tds}/data/${asset}" "${output}/pytinydiffsim_data/${asset}" COPYONLY)
    endforeach()
  endif()
endforeach()

pybind11_add_module(pytinyopengl3 NO_EXTRAS "${here}/pytinyopengl3.cc")
target_link_libraries(pytinyopengl3 PRIVATE opengl_window)
pybind11_add_module(pytinydiffsim NO_EXTRAS "${here}/pytinydiffsim.cc")
pybind11_add_module(pytinydiffsim_ad NO_EXTRAS "${here}/pytinydiffsim_ad.cc")
pybind11_add_module(pytinydiffsim_dual NO_EXTRAS "${here}/pytinydiffsim_dual.cc")
pybind11_add_module(pytinykernels NO_EXTRAS "${here}/pytinykernels.cc" "${here}/pytinykernels_codegen.cc")

set(tds_py_targets pytinyopengl3 pytinydiffsim pytinydiffsim_ad pytinydiffsim_dual pytinykernels)

if(TARGET cuda_tinypathtracer)
  pybind11_add_module(pytinypathtracer NO_EXTRAS "${here}/pytinypathtracer.cc")
  target_link_libraries(pytinypathtracer PRIVATE cuda_tinypathtracer)
  list(APPEND tds_py_targets pytinypathtracer)
endif()

if(WIN32)
  set(platform Windows)
elseif(APPLE)
  set(platform OSXIntel)
else()
  set(platform Linux)
endif()

target_include_directories(pytinydiffsim_ad PRIVATE
  "${deps}/patches/CppADCodeGen${platform}/include"
  "${deps}/CppAD/include")

target_compile_definitions(pytinykernels PRIVATE TDS_KERNELS_CODEGEN USE_CPPAD USE_CPPAD_CODEGEN)
target_include_directories(pytinykernels PRIVATE "${deps}/nlohmann/include"
  "${deps}/patches/CppADCodeGen${platform}/include"
  "${deps}/CppADCodeGen/include" "${deps}/CppAD/include")
if(NOT MSVC)
  set_source_files_properties("${here}/pytinykernels_codegen.cc" PROPERTIES COMPILE_OPTIONS -O0)
endif()

foreach(target IN LISTS tds_py_targets)
  target_compile_definitions(${target} PRIVATE PYBIND11_COMPILER_TYPE="_mmp_modules")
  target_include_directories(${target} PRIVATE "${here}" "${tds}" "${tds}/src" "${deps}"
    "${deps}/eigen3" "${deps}/tinyxml2/include" "${deps}/tinyobjloader")
  target_link_libraries(${target} PRIVATE tinyxml2 ${CMAKE_DL_LIBS})
  set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${output}/$<0:>")
endforeach()

if(NOT B4_CPU)
  add_executable(mmp_pathtracer_cubins "${vis_root}/cuda/tools/tiny_path_tracer_cubins.cpp")
  target_include_directories(mmp_pathtracer_cubins PRIVATE "${vis_inc}" "${vis_root}" "${tds}/src")
  target_link_libraries(mmp_pathtracer_cubins PRIVATE ${CMAKE_DL_LIBS})
  set(cubins "${output}/pytinydiffsim_cubins")
  configure_file("${here}/pytinydiffsim_cubins/__init__.py" "${cubins}/__init__.py" COPYONLY)
  set(arches)
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(arch MATCHES "^([0-9]+)[af]?(-real)?$")
      list(APPEND arches "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES arches)
  foreach(arch IN LISTS arches)
    add_custom_target(mmp_cubin_${arch}
      COMMAND mmp_pathtracer_cubins "${cubins}" "${arch}"
      DEPENDS mmp_pathtracer_cubins VERBATIM)
    add_dependencies(pytinyopengl3 mmp_cubin_${arch})
    if(TARGET pytinypathtracer)
      add_dependencies(pytinypathtracer mmp_cubin_${arch})
    endif()
  endforeach()
endif()
