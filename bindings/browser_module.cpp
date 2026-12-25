#include "b4_browser_pybind.h"

#include "visualizer/opengl/tiny_gl_instancing_renderer.h"
#include "visualizer/opengl/tiny_opengl3_app.h"
#include "visualizer/opengl/tiny_path_tracer.h"
#include "visualizer/tiny_camera.h"
#include "visualizer/tiny_obj_shapes.h"

#include <pybind11/numpy.h>
#include <pybind11/operators.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

PYBIND11_MODULE(b4_browser, m)
{
	m.doc() = "Bullet 4 reusable Dear ImGui Example Browser bindings for Metamorphysics";
	b4::bindExampleBrowser(m);

	py::object sceneCls = m.attr("ExampleScene");

	py::setattr(
		sceneCls, "register_mesh",
		py::cpp_function(
			[](b4::ExampleScene& self,
			   py::array_t<float, py::array::c_style | py::array::forcecast> verts9,
			   py::array_t<int, py::array::c_style | py::array::forcecast> indices,
			   int textureIndex, bool doubleSided) -> int {
				const py::ssize_t nFloats = verts9.size();
				if (nFloats <= 0 || (nFloats % 9) != 0)
					throw std::invalid_argument("register_mesh expects 9 floats per vertex (x,y,z,w,nx,ny,nz,u,v)");
				const int numVerts = static_cast<int>(nFloats / 9);
				const int numIndices = static_cast<int>(indices.size());
				if (numIndices <= 0 || (numIndices % 3) != 0)
					throw std::invalid_argument("register_mesh expects triangle indices (multiple of 3)");
				if (textureIndex >= 0 || doubleSided)
					return self.registerTexturedMesh(verts9.data(), numVerts, indices.data(), numIndices, textureIndex,
													 doubleSided);
				return self.registerMesh(verts9.data(), numVerts, indices.data(), numIndices);
			},
			py::is_method(sceneCls), py::arg("verts9"), py::arg("indices"), py::arg("texture_index") = -1,
			py::arg("double_sided") = false));

	py::setattr(
		sceneCls, "register_texture",
		py::cpp_function(
			[](b4::ExampleScene& self,
			   py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> rgb,
			   bool flipY) -> int {
				if (rgb.ndim() != 3 || rgb.shape(2) != 3)
					throw std::invalid_argument("register_texture expects an (H, W, 3) uint8 RGB array");
				return self.registerTexture(rgb.data(), static_cast<int>(rgb.shape(1)),
											static_cast<int>(rgb.shape(0)), flipY);
			},
			py::is_method(sceneCls), py::arg("rgb"), py::arg("flip_y") = true));

	py::setattr(
		sceneCls, "register_textured_box",
		py::cpp_function(
			[](b4::ExampleScene& self, float hx, float hy, float hz, int textureIndex, float textureScaling) -> int {
				return self.registerTexturedBox(hx, hy, hz, textureIndex, textureScaling);
			},
			py::is_method(sceneCls), py::arg("hx"), py::arg("hy"), py::arg("hz"), py::arg("texture_index") = -1,
			py::arg("texture_scaling") = 1.0f));

	py::setattr(
		sceneCls, "bind_body_instance",
		py::cpp_function(
			[](b4::ExampleScene& self, int bodyIndex, int instanceId) {
				self.bindBodyInstance(bodyIndex, instanceId);
			},
			py::is_method(sceneCls), py::arg("body_index"), py::arg("instance_id")));

	py::setattr(
		sceneCls, "bind_body_instances",
		py::cpp_function(
			[](b4::ExampleScene& self,
			   py::array_t<int, py::array::c_style | py::array::forcecast> bodyIds,
			   py::array_t<int, py::array::c_style | py::array::forcecast> instanceIds) {
				const py::ssize_t n = bodyIds.size();
				if (instanceIds.size() != n)
					throw std::invalid_argument("body_ids and instance_ids must have the same length");
				const int* b = bodyIds.data();
				const int* inst = instanceIds.data();
				for (py::ssize_t i = 0; i < n; ++i) self.bindBodyInstance(b[i], inst[i]);
			},
			py::is_method(sceneCls), py::arg("body_ids"), py::arg("instance_ids")));

	py::setattr(
		sceneCls, "add_instances",
		py::cpp_function(
			[](b4::ExampleScene& self, int shapeId,
			   py::array_t<float, py::array::c_style | py::array::forcecast> positions,
			   py::array_t<float, py::array::c_style | py::array::forcecast> orientations,
			   py::array_t<float, py::array::c_style | py::array::forcecast> colors,
			   py::array_t<float, py::array::c_style | py::array::forcecast> scales, float opacity) {
				if (positions.ndim() != 2 || positions.shape(1) != 3)
					throw std::invalid_argument("positions must have shape (N, 3)");
				const py::ssize_t n = positions.shape(0);
				if (orientations.ndim() != 2 || orientations.shape(0) != n || orientations.shape(1) != 4)
					throw std::invalid_argument("orientations must have shape (N, 4)");
				if (colors.ndim() != 2 || colors.shape(0) != n || colors.shape(1) != 3)
					throw std::invalid_argument("colors must have shape (N, 3)");
				const bool hasScales = scales.size() > 0;
				if (hasScales && (scales.ndim() != 2 || scales.shape(0) != n || scales.shape(1) != 3))
					throw std::invalid_argument("scales must be empty or have shape (N, 3)");
				const float* pos = positions.data();
				const float* orn = orientations.data();
				const float* col = colors.data();
				const float* scl = hasScales ? scales.data() : nullptr;
				py::array_t<int> out(n);
				int* ids = out.mutable_data();
				for (py::ssize_t i = 0; i < n; ++i)
				{
					const b4::Vec3 sc = hasScales ? b4::Vec3(scl[3 * i], scl[3 * i + 1], scl[3 * i + 2])
												  : b4::Vec3(1.f, 1.f, 1.f);
					ids[i] = self.addInstance(
						shapeId, b4::Vec3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]),
						b4::Quat(orn[4 * i], orn[4 * i + 1], orn[4 * i + 2], orn[4 * i + 3]),
						b4::Vec3(col[3 * i], col[3 * i + 1], col[3 * i + 2]), sc, opacity);
				}
				return out;
			},
			py::is_method(sceneCls), py::arg("shape_id"), py::arg("positions"), py::arg("orientations"),
			py::arg("colors"), py::arg("scales") = py::array_t<float>(), py::arg("opacity") = 1.0f));

	py::setattr(
		sceneCls, "sync_bodies_from_gpu",
		py::cpp_function(
			[](b4::ExampleScene& self, std::uint64_t bodiesPtr, int numBodies, std::uint64_t streamPtr) -> bool {
				return self.syncBodiesFromGpu(reinterpret_cast<const void*>(bodiesPtr), numBodies,
											  reinterpret_cast<void*>(streamPtr));
			},
			py::is_method(sceneCls), py::arg("bodies_ptr"), py::arg("num_bodies"), py::arg("stream_ptr") = 0));

	py::setattr(
		sceneCls, "has_cuda_gl_interop",
		py::cpp_function(
			[](const b4::ExampleScene& self) -> bool { return self.hasCudaGlInterop(); },
			py::is_method(sceneCls)));

	py::setattr(
		sceneCls, "set_transforms",
		py::cpp_function(
			[](b4::ExampleScene& self,
			   py::array_t<int, py::array::c_style | py::array::forcecast> instanceIds,
			   py::array_t<float, py::array::c_style | py::array::forcecast> positions,
			   py::array_t<float, py::array::c_style | py::array::forcecast> orientations) {
				const py::ssize_t n = instanceIds.size();
				if (positions.size() < n * 3 || orientations.size() < n * 4)
					throw std::invalid_argument("positions must have 3*N floats and orientations 4*N floats");
				const int* ids = instanceIds.data();
				const float* pos = positions.data();
				const float* orn = orientations.data();
				for (py::ssize_t i = 0; i < n; ++i)
				{
					self.setTransform(ids[i], b4::Vec3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]),
									  b4::Quat(orn[4 * i], orn[4 * i + 1], orn[4 * i + 2], orn[4 * i + 3]));
				}
			},
			py::is_method(sceneCls), py::arg("instance_ids"), py::arg("positions"), py::arg("orientations")));

	// ---- Bullet 4 TinyOpenGL3App / TinyPathTracer bindings (module-local, same DSO as GLAD & CUDA PT) ----
	try
	{
		tiny_path_tracer_set_cubin_dir(
			py::module_::import("metamorphysics.pytinydiffsim_cubins").attr("directory")().cast<std::string>());
	}
	catch (...)
	{
	}

	using V3 = std::array<float, 3>;
	auto toTinyV3 = [](const V3& v) { return ::TINY::TinyVector3f(v[0], v[1], v[2]); };

	m.attr("MATERIAL_LAMBERTIAN") = int(TINY_MATERIAL_LAMBERTIAN);
	m.attr("MATERIAL_METAL") = int(TINY_MATERIAL_METAL);
	m.attr("MATERIAL_GLASS") = int(TINY_MATERIAL_GLASS);
	m.attr("MATERIAL_EMISSIVE") = int(TINY_MATERIAL_EMISSIVE);
	m.attr("TONEMAP_CLAMP") = int(TINY_TONEMAP_CLAMP);
	m.attr("TONEMAP_ACES") = int(TINY_TONEMAP_ACES);
	m.attr("TONEMAP_REINHARD") = int(TINY_TONEMAP_REINHARD);
	{
		const char* views[TINY_PT_VIEW_COUNT] = {"IMAGE",    "ALBEDO",  "NORMAL", "DEPTH",    "DIFFUSE", "SPECULAR",
												 "NOISY",    "HISTORY", "VARIANCE", "MATERIAL", "COAT"};
		for (int k = 0; k < TINY_PT_VIEW_COUNT; ++k) m.attr((std::string("VIEW_") + views[k]).c_str()) = k;
	}

	py::enum_<EnumSphereLevelOfDetail>(m, "EnumSphereLevelOfDetail", py::module_local())
		.value("SPHERE_LOD_POINT_SPRITE", SPHERE_LOD_POINT_SPRITE)
		.value("SPHERE_LOD_LOW", SPHERE_LOD_LOW)
		.value("SPHERE_LOD_MEDIUM", SPHERE_LOD_MEDIUM)
		.value("SPHERE_LOD_HIGH", SPHERE_LOD_HIGH);

	py::class_<::TINY::TinyVector3<float, ::TINY::FloatUtils>>(m, "TinyVector3f", py::module_local())
		.def(py::init<float, float, float>())
		.def("set_zero", &::TINY::TinyVector3<float, ::TINY::FloatUtils>::set_zero)
		.def_readwrite("x", &::TINY::TinyVector3<float, ::TINY::FloatUtils>::m_x)
		.def_readwrite("y", &::TINY::TinyVector3<float, ::TINY::FloatUtils>::m_y)
		.def_readwrite("z", &::TINY::TinyVector3<float, ::TINY::FloatUtils>::m_z)
		.def(py::self * float())
		.def(py::self + py::self)
		.def(py::self - py::self)
		.def(-py::self)
		.def("__getitem__", [](const ::TINY::TinyVector3<float, ::TINY::FloatUtils>& a, int i) { return a[i]; });

	py::class_<::TINY::TinyQuaternion<float, ::TINY::FloatUtils>>(m, "TinyQuaternionf", py::module_local())
		.def(py::init<float, float, float, float>())
		.def("set_identity", &::TINY::TinyQuaternion<float, ::TINY::FloatUtils>::set_identity)
		.def_readwrite("x", &::TINY::TinyQuaternion<float, ::TINY::FloatUtils>::m_x)
		.def_readwrite("y", &::TINY::TinyQuaternion<float, ::TINY::FloatUtils>::m_y)
		.def_readwrite("z", &::TINY::TinyQuaternion<float, ::TINY::FloatUtils>::m_z)
		.def_readwrite("w", &::TINY::TinyQuaternion<float, ::TINY::FloatUtils>::m_w);

	py::class_<TinyCamera>(m, "TinyCamera", py::module_local())
		.def(py::init<>())
		.def("update", &TinyCamera::update)
		.def("set_camera_distance", &TinyCamera::set_camera_distance)
		.def("set_camera_pitch", &TinyCamera::set_camera_pitch)
		.def("set_camera_yaw", &TinyCamera::set_camera_yaw)
		.def("set_camera_up_vector", &TinyCamera::set_camera_up_vector)
		.def("set_camera_up_axis", &TinyCamera::set_camera_up_axis)
		.def("set_camera_target_position", &TinyCamera::set_camera_target_position)
		.def("get_camera_projection_matrix", &TinyCamera::get_camera_projection_matrix2)
		.def("get_camera_view_matrix", &TinyCamera::get_camera_view_matrix2);

	py::class_<TinyObjShape>(m, "TinyObjShape", py::module_local())
		.def_readonly("shape", &TinyObjShape::shape)
		.def_readonly("name", &TinyObjShape::name)
		.def_readonly("material_name", &TinyObjShape::material_name)
		.def_property_readonly("color",
							   [](const TinyObjShape& s) { return V3{s.color[0], s.color[1], s.color[2]}; })
		.def_readonly("texture", &TinyObjShape::texture)
		.def_readonly("material", &TinyObjShape::material)
		.def_readonly("param", &TinyObjShape::param)
		.def_property_readonly("emission",
							   [](const TinyObjShape& s) { return V3{s.emission[0], s.emission[1], s.emission[2]}; })
		.def_property_readonly("bounds_min",
							   [](const TinyObjShape& s) { return V3{s.bounds_min[0], s.bounds_min[1], s.bounds_min[2]}; })
		.def_property_readonly("bounds_max",
							   [](const TinyObjShape& s) { return V3{s.bounds_max[0], s.bounds_max[1], s.bounds_max[2]}; });

	py::class_<TinyPathTracer>(m, "TinyPathTracer", py::module_local())
		.def_readwrite("scale", &TinyPathTracer::scale)
		.def_readwrite("tonemap", &TinyPathTracer::tonemap)
		.def_readwrite("exposure", &TinyPathTracer::exposure)
		.def_readwrite("contrast", &TinyPathTracer::contrast)
		.def_readwrite("saturation", &TinyPathTracer::saturation)
		.def_readwrite("denoise", &TinyPathTracer::denoise)
		.def_readwrite("firefly_clamp", &TinyPathTracer::firefly_clamp)
		.def_readwrite("second_device", &TinyPathTracer::second_device)
		.def_readwrite("converge", &TinyPathTracer::converge)
		.def_readwrite("converge_after", &TinyPathTracer::converge_after)
		.def_property_readonly("still_frames", &TinyPathTracer::still_frames)
		.def_property_readonly("averaged_frames", &TinyPathTracer::averaged_frames)
		.def_readwrite("taa_blend", &TinyPathTracer::taa_blend)
		.def_readwrite("taa_clamp", &TinyPathTracer::taa_clamp)
		.def_readwrite("taau_sharpness", &TinyPathTracer::taau_sharpness)
		.def_readwrite("taau_floor", &TinyPathTracer::taau_floor)
		.def_readwrite("history_frames", &TinyPathTracer::history_frames)
		.def_readwrite("spec_history_frames", &TinyPathTracer::spec_history_frames)
		.def_readwrite("denoise_passes", &TinyPathTracer::denoise_passes)
		.def_readwrite("moving_history", &TinyPathTracer::moving_history)
		.def_readwrite("history_clamp", &TinyPathTracer::history_clamp)
		.def_readwrite("specular_bounces", &TinyPathTracer::specular_bounces)
		.def_readwrite("coat_samples", &TinyPathTracer::coat_samples)
		.def_readwrite("sun_scale", &TinyPathTracer::sun_scale)
		.def_readwrite("sky_scale", &TinyPathTracer::sky_scale)
		.def_readwrite("lamp_scale", &TinyPathTracer::lamp_scale)
		.def_readwrite("taa", &TinyPathTracer::taa)
		.def_readwrite("environment_rotation", &TinyPathTracer::environment_rotation)
		.def_readwrite("view", &TinyPathTracer::view)
		.def_property_readonly("cuda_device", &TinyPathTracer::cuda_device)
		.def_property_readonly("gpu_count", &TinyPathTracer::gpu_count)
		.def_property_readonly("split", &TinyPathTracer::split)
		.def_property_readonly("frame_index", &TinyPathTracer::frame_index)
		.def_property_readonly("width", &TinyPathTracer::width)
		.def_property_readonly("height", &TinyPathTracer::height)
		.def_property_readonly("trace_width", &TinyPathTracer::trace_width)
		.def_property_readonly("trace_height", &TinyPathTracer::trace_height)
		.def_property_readonly("last_error", &TinyPathTracer::last_error)
		.def("register_environment",
			 [](TinyPathTracer& t, py::array_t<float, py::array::c_style | py::array::forcecast> rgb) {
				 if (rgb.ndim() != 3 || rgb.shape(2) != 3)
					 throw std::invalid_argument("Expected H x W x 3 linear RGB");
				 return t.register_environment(rgb.data(), int(rgb.shape(1)), int(rgb.shape(0)));
			 })
		.def("set_environment", &TinyPathTracer::set_environment)
		.def("set_sky",
			 [toTinyV3](TinyPathTracer& t, V3 zenith, V3 horizon, V3 ground) {
				 t.set_sky(toTinyV3(zenith), toTinyV3(horizon), toTinyV3(ground));
			 },
			 py::arg("zenith"), py::arg("horizon"), py::arg("ground"))
		.def("set_sun",
			 [toTinyV3](TinyPathTracer& t, V3 direction, V3 radiance, float angle, float diskScale) {
				 t.set_sun(toTinyV3(direction), toTinyV3(radiance), angle, diskScale);
			 },
			 py::arg("direction"), py::arg("radiance"), py::arg("angle_degrees") = 1.5f, py::arg("disk_scale") = 8.f)
		.def("disable_sun", &TinyPathTracer::disable_sun)
		.def("set_lamp",
			 [toTinyV3](TinyPathTracer& t, V3 corner, V3 u, V3 v, V3 radiance, bool seen) {
				 t.set_lamp(toTinyV3(corner), toTinyV3(u), toTinyV3(v), toTinyV3(radiance), seen);
			 },
			 py::arg("corner"), py::arg("edge_u"), py::arg("edge_v"), py::arg("radiance"),
			 py::arg("seen_in_reflections") = false)
		.def("set_lamp_sphere",
			 [toTinyV3](TinyPathTracer& t, V3 center, float radius, V3 radiance, bool seen) {
				 t.set_lamp_sphere(toTinyV3(center), radius, toTinyV3(radiance), seen);
			 },
			 py::arg("center"), py::arg("radius"), py::arg("radiance"), py::arg("seen_in_reflections") = false)
		.def("disable_lamp", &TinyPathTracer::disable_lamp)
		.def("set_default_lights", &TinyPathTracer::set_default_lights, py::arg("sun") = 1.f, py::arg("sky") = 1.f)
		.def("set_background",
			 [toTinyV3](TinyPathTracer& t, V3 tl, V3 tr, V3 bl, V3 br) {
				 t.set_background(toTinyV3(tl), toTinyV3(tr), toTinyV3(bl), toTinyV3(br));
			 },
			 py::arg("top_left"), py::arg("top_right"), py::arg("bottom_left"), py::arg("bottom_right"))
		.def("disable_background", &TinyPathTracer::disable_background)
		.def("reset", &TinyPathTracer::reset)
		.def("synchronize", &TinyPathTracer::synchronize);

	py::class_<TinyGLInstancingRenderer>(m, "TinyGLInstancingRenderer", py::module_local())
		.def("register_shape",
			 [](TinyGLInstancingRenderer& renderer, py::array_t<float, py::array::c_style> vertices,
				py::array_t<int, py::array::c_style> indices, int textureIndex, bool doubleSided) {
				 if (vertices.size() % 9) throw std::invalid_argument("register_shape: vertices are rows of 9 floats");
				 return renderer.register_shape(vertices.data(), int(vertices.size() / 9), indices.data(),
												int(indices.size()), B3_GL_TRIANGLES, textureIndex, doubleSided);
			 },
			 py::arg("vertices").noconvert(), py::arg("indices").noconvert(), py::arg("textureIndex") = -1,
			 py::arg("double_sided") = true)
		.def("register_shape", &TinyGLInstancingRenderer::register_shape1, py::arg("vertices"), py::arg("indices"),
			 py::arg("textureIndex") = -1, py::arg("double_sided") = true)
		.def("register_texture",
			 [](TinyGLInstancingRenderer& renderer, py::array_t<unsigned char, py::array::c_style> texels, int width,
				int height, bool flipPixelsY) {
				 if (texels.size() < py::ssize_t(width) * height * 3)
					 throw std::invalid_argument("register_texture: texels needs width * height * 3 bytes");
				 return renderer.register_texture(texels.data(), width, height, flipPixelsY);
			 },
			 py::arg("texels").noconvert(), py::arg("width"), py::arg("height"), py::arg("flipPixelsY") = true)
		.def("register_texture", &TinyGLInstancingRenderer::register_texture1, py::arg("texels"), py::arg("width"),
			 py::arg("height"), py::arg("flipPixelsY") = true)
		.def("register_graphics_instance", &TinyGLInstancingRenderer::register_graphics_instance)
		.def("write_single_instance_color_to_cpu", &TinyGLInstancingRenderer::write_single_instance_color_to_cpu2)
		.def("write_single_instance_transform_to_cpu",
			 &TinyGLInstancingRenderer::write_single_instance_transform_to_cpu)
		.def("write_transforms", &TinyGLInstancingRenderer::write_transforms)
		.def("remove_all_instances", &TinyGLInstancingRenderer::remove_all_instances)
		.def("set_camera", &TinyGLInstancingRenderer::set_camera)
		.def("set_shape_material",
			 [toTinyV3](TinyGLInstancingRenderer& r, int shape, int material, float param, V3 emission) {
				 r.set_shape_material(shape, material, param, toTinyV3(emission));
			 },
			 py::arg("shape"), py::arg("material"), py::arg("param") = 0.f,
			 py::arg("emission") = V3{0.f, 0.f, 0.f})
		.def("set_shape_coat", &TinyGLInstancingRenderer::set_shape_coat, py::arg("shape"), py::arg("reflectance"),
			 py::arg("fuzz") = 0.f, py::arg("grazing") = 1.f)
		.def("set_shape_sphere", &TinyGLInstancingRenderer::set_shape_sphere)
		.def("set_shape_surface",
			 [](TinyGLInstancingRenderer& r, int shape, int normal, float scale, int map, float roughness,
				py::object tangents, float anisotropy, float rotation, py::object film, V3 absorption,
				bool singleSidedEmission) {
				 TinyPathTracerSurface s;
				 s.normal_texture = normal;
				 s.normal_scale = scale;
				 s.roughness_texture = map;
				 s.roughness = roughness;
				 s.anisotropy = anisotropy;
				 s.rotation = rotation;
				 std::copy(absorption.begin(), absorption.end(), s.absorption);
				 s.single_sided_emission = singleSidedEmission;
				 auto readArr = [](py::object obj, int cols, std::vector<float>& dst) {
					 if (obj.is_none()) return;
					 auto a = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(obj);
					 if (!a || a.ndim() != 2 || a.shape(1) != cols || a.shape(0) < 1)
						 throw std::invalid_argument("Expected N x 4 tangents or N x 3 film reflectance");
					 dst.assign(a.data(), a.data() + a.size());
				 };
				 readArr(tangents, 4, s.tangents);
				 readArr(film, 3, s.film);
				 if ((normal >= 0 || anisotropy != 0.f) && s.tangents.empty())
					 throw std::invalid_argument("Normal maps and anisotropy require tangents");
				 r.set_shape_surface(shape, s);
			 },
			 py::arg("shape"), py::arg("normal_texture") = -1, py::arg("normal_scale") = 1.f,
			 py::arg("roughness_texture") = -1, py::arg("roughness") = 1.f, py::arg("tangents") = py::none(),
			 py::arg("anisotropy") = 0.f, py::arg("rotation") = 0.f, py::arg("film") = py::none(),
			 py::arg("absorption") = V3{0.f, 0.f, 0.f}, py::arg("single_sided_emission") = false)
		.def("enable_path_tracer", &TinyGLInstancingRenderer::enable_path_tracer, py::arg("enable") = true,
			 py::arg("cuda_device") = 0)
		.def_property_readonly("path_tracing", &TinyGLInstancingRenderer::path_tracer_enabled)
		.def_property_readonly("path_tracer", &TinyGLInstancingRenderer::get_path_tracer,
							   py::return_value_policy::reference_internal);

	py::class_<TinyOpenGL3App>(m, "TinyOpenGL3App", py::module_local())
		.def_property_readonly("renderer", [](TinyOpenGL3App& a) { return a.m_renderer; },
							   py::return_value_policy::reference_internal)
		.def("register_graphics_unit_sphere_shape", &TinyOpenGL3App::register_graphics_unit_sphere_shape,
			 py::arg("lod"), py::arg("texture_id") = -1);

	m.def("load_obj",
		  [](TinyOpenGL3App& app, const std::string& filename, bool doubleSided, const std::string& cacheDir) {
			  auto shapes = tiny_load_obj_shapes(*app.m_renderer, filename, doubleSided, cacheDir);
			  app.m_renderer->write_transforms();
			  return shapes;
		  },
		  py::arg("app"), py::arg("filename"), py::arg("double_sided") = true, py::arg("cache_dir") = "");

	py::setattr(sceneCls, "native_app",
				py::cpp_function([](b4::ExampleScene& self) -> TinyOpenGL3App* { return self.nativeApp(); },
								 py::is_method(sceneCls), py::return_value_policy::reference));
}
