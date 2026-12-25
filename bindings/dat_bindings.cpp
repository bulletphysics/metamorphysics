// SdfStep: the step of a World whose contacts come from an SdfCollider - an SDF world, or a mixed one of convex and
// SDF bodies - with DAT (src/Metamorphysics/RigidBody/b4_SdfStepCUDA.h: the collider, the World's stages, the SDF
// DAT and in a mixed world the convex DAT, on the World's device and stream, no count read back, the collision and
// solve captured as a CUDA graph). Its DAT's shapes are made natively from the plate's hulls (b4_DatSdfShapesCUDA;
// dat_sdf_shapes returns them, for checks). (A World with only convex hulls runs DAT inside World.step: set_shape_dat,
// set_dat.)
// DatHullUnion and DatHullRuler: the exact geometry of a plate's hulls (b4_DatHullsCUDA.h) - plates/sdf_exact.py's
// exact distances and plates/hull_ruler.py's SAT penetration readout.
//	(first: b4_CudaArray's b4_Scalar.h defines the b4_Sin and b4_Cos that b4_CudaMath.h would make macros)
#include "b4_pybind_bridge.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"

#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include "bullet4/rigidbody/dat_hulls_cuda.h"
#include "bullet4/rigidbody/dat_sdf_shapes_cuda.h"
#include "bullet4/rigidbody/sdf_step_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace
{
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int64Array = py::array_t<long long, py::array::c_style | py::array::forcecast>;

//	A World's native world (a native world as it is).
py::object nativeOf(const py::object& world) { return py::hasattr(world, "native") ? world.attr("native") : world; }

//	This module (metamorphysics, or the CPU engine's metamorphysics_cpu: this file is built into both; a reference
//	kept for the process) and its name.
py::handle g_module;
std::string g_moduleName;

//	o must be this module's `type` (NativeWorld, SdfCollider). The other engine's are refused: their pybind11 types
//	are module-local, but pybind11 still loads one as this module's (the same C++ type), and its pointers are the other
//	build's - a CPU engine's World stepped by the CUDA module's SdfStep crashed. (The class itself: world_frontend.py
//	keeps a routed class's as _native_<type>, the routed one taking either engine's objects.)
void requireOwn(const py::object& o, const char* type, const char* who, const char* what)
{
	const std::string native = std::string("_native_") + type;
	if (py::isinstance(o, py::hasattr(g_module, native.c_str()) ? g_module.attr(native.c_str()) : g_module.attr(type)))
		return;
	const std::string from = py::str(py::type::of(o).attr("__module__"));
	throw std::invalid_argument(std::string(who) + ": the " + what + " is " + from + "'s, this " + who + " " +
								g_moduleName + "'s - use the World's engine's (world.engine." + who + ")");
}

template <class T>
T* pointer(const py::object& o, const char* name)
{
	return reinterpret_cast<T*>(o.attr(name).cast<std::uintptr_t>());
}

cudaStream_t streamOf(const py::object& w)
{
	return reinterpret_cast<cudaStream_t>(w.attr("stream_ptr").cast<std::uintptr_t>());
}

struct DeviceScope
{
	int old = -1;
	explicit DeviceScope(int device)
	{
		int current = 0;
		if (device >= 0 && cudaGetDevice(&current) == cudaSuccess && current != device)
		{
			old = current;
			cudaSetDevice(device);
		}
	}
	~DeviceScope()
	{
		if (old >= 0)
			cudaSetDevice(old);
	}
};

//	An (N, width) array's rows (N into *n; any N when n is null and rows is given)
template <class A>
const typename A::value_type* rows(const A& a, int width, const char* name, int* n, int want = -1)
{
	if (a.ndim() != 2 || a.shape(1) != width || (want >= 0 && a.shape(0) != want))
		throw std::invalid_argument(std::string(name) + ": an (" + (want >= 0 ? std::to_string(want) : "N") + ", " +
									std::to_string(width) + ") array");
	if (n)
		*n = int(a.shape(0));
	return a.data();
}

//	A plate's hulls as [(vertices (n, 3), triangle indices (3 t or (t, 3)))], held while they are read.
struct Pieces
{
	std::vector<DoubleArray> vertices;
	std::vector<Int64Array> triangles;
	std::vector<b4_DatSdfShapesCUDA::Hull> hulls;
	explicit Pieces(const py::list& pieces)
	{
		for (py::handle piece : pieces)
		{
			py::tuple t = py::reinterpret_borrow<py::tuple>(piece);
			if (t.size() != 2)
				throw std::invalid_argument("pieces: (vertices, triangle indices) per hull");
			vertices.push_back(DoubleArray::ensure(t[0]));
			triangles.push_back(Int64Array::ensure(t[1]));
			if (!vertices.back() || vertices.back().size() % 3 || !triangles.back() || triangles.back().size() % 3)
				throw std::invalid_argument("pieces: vertices (n, 3) and triangle indices (3 t) per hull");
			b4_DatSdfShapesCUDA::Hull h;
			h.vertices = vertices.back().data();
			h.numVertices = int(vertices.back().size() / 3);
			h.triangles = triangles.back().data();
			h.numTriangles = int(triangles.back().size() / 3);
			hulls.push_back(h);
		}
	}
};

std::unique_ptr<b4_DatSdfShapesCUDA> makeShapes(const py::list& pieces, FloatArray grid, const std::vector<double>& origin,
												 double voxel, const std::vector<double>& half, int firstPlate, int worlds,
												 int perWorld, int numBodies, double pad, double maxReach, double spacing,
												 double edgeSpacing, bool conservative, bool exactPoints,
												 const int* kinds, bool sdfMixed)
{
	Pieces p(pieces);
	if (grid.ndim() != 3 || origin.size() != 3 || half.size() != 3)
		throw std::invalid_argument("grid: (nx, ny, nz); origin, half: 3 values");
	const int dims[3] = {int(grid.shape(0)), int(grid.shape(1)), int(grid.shape(2))};
	b4_DatSdfShapesCUDA::Layout layout;
	layout.firstPlate = firstPlate;
	layout.worlds = worlds;
	layout.perWorld = perWorld;
	layout.numBodies = numBodies;
	layout.kinds = kinds;
	layout.sdfMixed = sdfMixed;
	b4_DatSdfShapesCUDA::Settings st;
	st.pad = pad;
	st.maxReach = maxReach;
	st.spacing = spacing;
	st.edgeSpacing = edgeSpacing;
	st.conservative = conservative;
	st.exactPoints = exactPoints;
	py::gil_scoped_release release;
	return std::make_unique<b4_DatSdfShapesCUDA>(b4Span(p.hulls), grid.data(), dims, origin.data(), voxel, half.data(), layout, st);
}

struct SdfStep
{
	py::object world;     //	as given (a World or its native world)
	py::object collider;  //	(kept alive: the step reads it)
	int device = 0;
	std::uintptr_t pipeline = 0;
	std::vector<int> kinds;
	bool sdfMixed = true;
	std::unique_ptr<b4_SdfStepCUDA> step;

	py::object native() const
	{
		py::object w = nativeOf(world);
		if (w.attr("device").cast<int>() != device || w.attr("pipeline_ptr").cast<std::uintptr_t>() != pipeline)
			throw std::runtime_error("SdfStep: the World moved or was made anew; make a new SdfStep");
		return w;
	}
};

std::unique_ptr<SdfStep> makeStep(py::object world, py::object collider, py::object kinds, bool sdfMixed)
{
	auto s = std::make_unique<SdfStep>();
	s->world = world;
	s->collider = collider;
	py::object w = nativeOf(world);
	requireOwn(w, "NativeWorld", "SdfStep", "World");
	requireOwn(collider, "SdfCollider", "SdfStep", "collider");
	s->device = w.attr("device").cast<int>();
	s->pipeline = w.attr("pipeline_ptr").cast<std::uintptr_t>();
	b4_SdfCollisionCUDA& c = collider.cast<b4_SdfCollisionCUDA&>();
	if (c.device() != s->device)
		throw std::invalid_argument("SdfStep: the collider and the World must be on the same device");
	const int n = w.attr("num_bodies").cast<int>();
	if (!kinds.is_none())
	{
		IntArray k = IntArray::ensure(kinds);
		if (!k || k.ndim() != 1 || k.shape(0) != n)
			throw std::invalid_argument("kinds: one per body (0 table, 1 convex, 2 SDF), or None");
		s->kinds.assign(k.data(), k.data() + n);
	}
	s->sdfMixed = sdfMixed;
	DeviceScope scope(s->device);
	s->step = std::make_unique<b4_SdfStepCUDA>(reinterpret_cast<b4_GpuRigidBodyPipelineCUDA*>(s->pipeline), &c,
												s->kinds.empty() ? nullptr : s->kinds.data(), sdfMixed);
	return s;
}

py::dict statsDict(const b4_DatSdfCUDA::Stats& st)
{
	py::dict d;
	d["projected"] = st.projected;
	d["scaled"] = st.scaled;
	d["isotropic"] = st.isotropic;
	d["stopped"] = st.stopped;
	d["all_back"] = st.allBack;
	d["min_t"] = st.minT;
	d["dropped"] = st.dropped;
	d["dropped_checks"] = st.droppedChecks;
	d["reach"] = 0.0;
	return d;
}

py::dict optionsDict(const b4_SdfStepCUDA::DatOptions& o)
{
	static const char* const projectors[] = {"plane", "ls", "mix"};
	py::dict d;
	d["enabled"] = o.enabled;
	d["gamma"] = o.gamma;
	d["skin"] = o.skin;
	d["samples"] = o.samples;
	d["mode"] = o.project ? "project" : "scale";
	d["passes"] = o.passes;
	d["rounds"] = o.rounds;
	d["velocity"] = o.displacement ? "displacement" : "keep";
	d["isotropic"] = o.isotropic;
	d["auto_reach"] = o.autoReach;
	d["max_reach"] = o.maxReach;
	d["gravity"] = o.gravity;
	d["motion_history"] = o.motionHistory;
	d["fallback_scope"] = o.perTable ? "table" : "all";
	d["kept_pairs"] = o.keptPairs;
	d["cuda_graph"] = o.cudaGraph;
	d["slack"] = o.slack;
	d["floor"] = o.floor;
	d["clearance"] = o.clearance;
	d["share_lo"] = o.shareLo;
	d["table_motion"] = o.tableMotion;
	d["partner_scale"] = o.partnerScale;
	d["partner_hops"] = o.partnerHops;
	d["group"] = o.group;
	d["levels"] = o.levels;
	d["max_levels"] = o.maxLevels;
	d["level_passes"] = o.levelPasses;
	d["active_set"] = o.activeSet;
	d["projector"] = projectors[std::min(std::max(o.projector, 0), 2)];
	d["ls_weighted"] = o.lsWeighted;
	return d;
}

//	set_dat's keyword arguments onto the options (None keeps one).
void setOptions(b4_SdfStepCUDA::DatOptions& o, const py::kwargs& kw)
{
	for (auto item : kw)
	{
		const std::string key = item.first.cast<std::string>();
		const py::handle v = item.second;
		if (v.is_none())
			continue;
		auto text = [&]() { return v.cast<std::string>(); };
		if (key == "enabled")
			o.enabled = v.cast<bool>();
		else if (key == "gamma")
			o.gamma = v.cast<double>();
		else if (key == "skin")
			o.skin = v.cast<double>();
		else if (key == "samples")
			o.samples = v.cast<int>();
		else if (key == "mode")
		{
			if (text() != "project" && text() != "scale")
				throw std::invalid_argument("mode: 'project' or 'scale'");
			o.project = text() == "project";
		}
		else if (key == "passes")
			o.passes = v.cast<int>();
		else if (key == "rounds")
			o.rounds = v.cast<int>();
		else if (key == "velocity")
		{
			if (text() != "keep" && text() != "displacement")
				throw std::invalid_argument("velocity: 'keep' or 'displacement'");
			o.displacement = text() == "displacement";
		}
		else if (key == "isotropic")
			o.isotropic = v.cast<bool>();
		else if (key == "auto_reach")
			o.autoReach = v.cast<bool>();
		else if (key == "max_reach")
			o.maxReach = v.cast<double>();
		else if (key == "gravity")
			o.gravity = v.cast<double>();
		else if (key == "motion_history")
			o.motionHistory = v.cast<bool>();
		else if (key == "fallback_scope")
		{
			if (text() != "table" && text() != "all")
				throw std::invalid_argument("fallback_scope: 'table' or 'all'");
			o.perTable = text() == "table";
		}
		else if (key == "kept_pairs")
			o.keptPairs = v.cast<bool>();
		else if (key == "cuda_graph")
			o.cudaGraph = v.cast<bool>();
		else if (key == "slack")
			o.slack = v.cast<double>();
		else if (key == "floor")
			o.floor = v.cast<double>();
		else if (key == "clearance")
			o.clearance = v.cast<double>();
		else if (key == "share_lo")
			o.shareLo = v.cast<double>();
		else if (key == "table_motion")
			o.tableMotion = v.cast<double>();
		else if (key == "partner_scale")
			o.partnerScale = v.cast<double>();
		else if (key == "partner_hops")
			o.partnerHops = v.cast<int>();
		else if (key == "group")
			o.group = v.cast<int>();
		else if (key == "levels")
			o.levels = v.cast<bool>();
		else if (key == "max_levels")
			o.maxLevels = v.cast<int>();
		else if (key == "level_passes")
			o.levelPasses = v.cast<int>();
		else if (key == "active_set")
			o.activeSet = v.cast<bool>();
		else if (key == "projector")
		{
			if (text() != "plane" && text() != "ls" && text() != "mix")
				throw std::invalid_argument("projector: 'plane', 'ls' or 'mix'");
			o.projector = text() == "ls" ? 1 : text() == "mix" ? 2 : 0;
		}
		else if (key == "ls_weighted")
			o.lsWeighted = v.cast<bool>();
		else
			throw std::invalid_argument("SdfStep.set_dat: no setting '" + key + "'");
	}
}

struct DatHullUnion
{
	int device = 0;
	std::unique_ptr<b4_DatHullUnionCUDA> u;
};

std::unique_ptr<DatHullUnion> makeHullUnion(FloatArray vertices, IntArray triangles, IntArray triangleRange,
											FloatArray planes, IntArray planeRange, FloatArray lo, FloatArray hi,
											int device)
{
	b4_DatHullUnionCUDA::Hulls h;
	h.vertices = rows(vertices, 3, "vertices", &h.numVertices);
	h.triangles = rows(triangles, 3, "triangles", &h.numTriangles);
	h.triangleRange = rows(triangleRange, 2, "triangle_range", &h.numHulls);
	h.planes = rows(planes, 4, "planes", &h.numPlanes);
	h.planeRange = rows(planeRange, 2, "plane_range", nullptr, h.numHulls);
	h.lo = rows(lo, 3, "lo", nullptr, h.numHulls);
	h.hi = rows(hi, 3, "hi", nullptr, h.numHulls);
	auto s = std::make_unique<DatHullUnion>();
	s->device = device;
	DeviceScope scope(device);
	s->u = std::make_unique<b4_DatHullUnionCUDA>(h);
	return s;
}

struct DatHullRuler
{
	py::object world;
	int device = 0, numBodies = 0;
	std::unique_ptr<b4_DatHullRulerCUDA> r;

	py::object native() const
	{
		py::object w = nativeOf(world);
		if (w.attr("device").cast<int>() != device)
			throw std::runtime_error("DatHullRuler: the World moved to another device; make a new DatHullRuler");
		if (w.attr("num_bodies").cast<int>() != numBodies)
			throw std::runtime_error("DatHullRuler: the World's body count changed; make a new DatHullRuler");
		return w;
	}
};

std::unique_ptr<DatHullRuler> makeHullRuler(py::object world, int firstPlate, IntArray cand, FloatArray vertices,
											IntArray vertexRange, FloatArray normals, IntArray normalRange,
											FloatArray edges, IntArray edgeRange, FloatArray centre,
											FloatArray radius, int plateHulls, int tableHull, float plateRadius,
											std::vector<float> half)
{
	auto s = std::make_unique<DatHullRuler>();
	s->world = world;
	py::object w = nativeOf(world);
	requireOwn(w, "NativeWorld", "DatHullRuler", "World");
	s->device = w.attr("device").cast<int>();
	s->numBodies = w.attr("num_bodies").cast<int>();
	b4_DatHullRulerCUDA::Hulls h;
	h.cand = rows(cand, 2, "cand", &h.numCand);
	for (int c = 0; c < h.numCand; c++)
	{
		const int a = h.cand[2 * c], b = h.cand[2 * c + 1];
		if (a < firstPlate || a >= s->numBodies || b < 0 || b >= s->numBodies)
			throw std::invalid_argument("cand: rows of a plate (>= first_plate), then a plate or a table, all bodies");
	}
	h.vertices = rows(vertices, 3, "vertices", &h.numVertices);
	h.vertexRange = rows(vertexRange, 2, "vertex_range", &h.numHulls);
	h.normals = rows(normals, 3, "normals", &h.numNormals);
	h.normalRange = rows(normalRange, 2, "normal_range", nullptr, h.numHulls);
	h.edges = rows(edges, 3, "edges", &h.numEdges);
	h.edgeRange = rows(edgeRange, 2, "edge_range", nullptr, h.numHulls);
	h.centre = rows(centre, 3, "centre", nullptr, h.numHulls);
	if (radius.ndim() != 1 || radius.shape(0) != h.numHulls)
		throw std::invalid_argument("radius: one per hull");
	h.radius = radius.data();
	if (half.size() != 3)
		throw std::invalid_argument("half: 3 values");
	h.firstPlate = firstPlate;
	h.plateHulls = plateHulls;
	h.tableHull = tableHull;
	h.plateRadius = plateRadius;
	for (int k = 0; k < 3; k++)
		h.half[k] = half[k];
	DeviceScope scope(s->device);
	s->r = std::make_unique<b4_DatHullRulerCUDA>(h);
	return s;
}

//	scipy.ndimage.distance_transform_edt of a 3D array, exactly (b4_DatSdfShapesCUDA::distanceTransform).
py::array_t<double> distanceTransform(py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask)
{
	if (mask.ndim() != 3)
		throw std::invalid_argument("dat_distance_transform: a 3D array");
	const int nx = int(mask.shape(0)), ny = int(mask.shape(1)), nz = int(mask.shape(2));
	py::array_t<double> out({nx, ny, nz});
	double* o = out.mutable_data();
	const unsigned char* m = mask.data();
	py::gil_scoped_release release;
	b4_DatSdfShapesCUDA::distanceTransform(m, nx, ny, nz, o);
	return out;
}
}  // namespace

void bindDat(py::module_& m)
{
	g_module = m.inc_ref();
	g_moduleName = m.attr("__name__").cast<std::string>();
	py::class_<SdfStep>(
		m, "SdfStep",
		"The step of a World whose contacts come from an SdfCollider, with DAT (Divide and Truncate; Chen et al., "
		"SIGGRAPH 2026), on the World's device and stream (b4_SdfStepCUDA.h): the World's stages around the collider, "
		"no count read back, each DAT a CUDA graph of its own (set_use_cuda_graph: the collision and solve too). "
		"kinds None: an SDF world, every pair the collider's; else per body 0 table, 1 convex, 2 SDF - a mixed world, "
		"every body with both shapes (its hulls in the World, its SDF in the collider): a pair with an SDF body is the "
		"collider's (a convex-SDF pair the World's narrowphase's if not sdf_mixed), the others the World's, the two "
		"merged and solved as one. DAT: set_dat_shapes once, then set_dat(enabled=True, ...).")
		.def(py::init(&makeStep), py::arg("world"), py::arg("collider"), py::arg("kinds") = py::none(),
			 py::arg("sdf_mixed") = true,
			 "world: finalized, every body's SDF shape set in collider (on the World's device).")
		.def_property_readonly("device", [](const SdfStep& s) { return s.device; })
		.def_property_readonly("num_bodies", [](const SdfStep& s) { return s.step->numBodies(); })
		.def_property_readonly("mixed", [](const SdfStep& s) { return s.step->mixed(); })
		.def(
			"set_dat_shapes",
			[](SdfStep& s, py::list pieces, FloatArray grid, std::vector<double> origin, double voxel,
			   std::vector<double> half, int firstPlate, int worlds, int perWorld, double pad, double maxReach,
			   double spacing, double edgeSpacing, bool conservative, bool exactPoints, bool ownedOnly) {
				py::object w = s.native();
				DeviceScope scope(s.device);
				const int* kinds = ownedOnly && !s.kinds.empty() ? s.kinds.data() : nullptr;
				auto shapes = makeShapes(pieces, grid, origin, voxel, half, firstPlate, worlds, perWorld,
										 s.step->numBodies(), pad, maxReach, spacing, edgeSpacing, conservative,
										 exactPoints, kinds, s.sdfMixed);
				py::gil_scoped_release release;
				s.step->setDatShapes(*shapes, maxReach);
			},
			py::arg("pieces"), py::arg("grid"), py::arg("origin"), py::arg("voxel"), py::arg("half"),
			py::arg("first_plate"), py::arg("worlds"), py::arg("per_world"), py::arg("pad") = 0.006,
			py::arg("max_reach") = 0.04, py::arg("spacing") = 0.002, py::arg("edge_spacing") = 0.0005,
			py::arg("conservative") = true, py::arg("exact_points") = true, py::arg("owned_only") = false,
			"The SDF DAT's shapes, made once (b4_DatSdfShapesCUDA.h): pieces, the plate's hulls [(vertices (n, 3), "
			"triangle indices)] (body frame); grid, its signed distances (nx, ny, nz) from origin, voxel apart; half, "
			"the tables' box. Bodies: `worlds` tables, then per_world plates a table from first_plate on; the candidate "
			"pairs each table with its plates and the plates of a table with each other (owned_only: only those the "
			"collider owns, in a mixed world). The grid made conservative (never more than the exact distance to the "
			"hulls) and extended to max_reach; samples every `spacing` on the hulls (exact_points: kept exactly on them, "
			"and every edge_spacing along sharp edges) and along the tables' edges.")
		.def_property_readonly("has_dat_shapes", [](const SdfStep& s) { return s.step->hasDatShapes(); })
		.def(
			"set_dat",
			[](SdfStep& s, py::kwargs kw) {
				b4_SdfStepCUDA::DatOptions o = s.step->dat();
				setOptions(o, kw);
				DeviceScope scope(s.device);
				s.step->setDat(o);
			},
			"DAT on or off (enabled) and its settings, by keyword (None keeps one): gamma, skin, samples, mode "
			"('project', 'scale'), passes, rounds, velocity ('keep', 'displacement'), motion_history, fallback_scope "
			"('table', 'all'), cuda_graph; the convex DAT's (a mixed world's convex-owned pairs) isotropic, auto_reach, "
			"max_reach, gravity, kept_pairs; the SDF DAT's slack, floor, clearance, share_lo, table_motion, "
			"partner_scale, partner_hops, group, levels, max_levels, level_passes, active_set, projector ('plane', "
			"'ls', 'mix'), ls_weighted.")
		.def("get_dat", [](const SdfStep& s) { return optionsDict(s.step->dat()); })
		.def(
			"set_auto_margin",
			[](SdfStep& s, bool on, double lo, double hi) {
				DeviceScope scope(s.device);
				s.step->setAutoMargin(on, lo, hi);
			},
			py::arg("on"), py::arg("lo") = 0.002, py::arg("hi") = 0.04,
			"With DAT on: the collider's margin each step min(hi, max(lo, 2.5 / gamma x the fastest body's motion in the "
			"last step)), on the device.")
		.def(
			"set_use_cuda_graph",
			[](SdfStep& s, bool on) { s.step->setUseCudaGraph(on); }, py::arg("on"),
			"The collision and solve captured into a CUDA graph each step and the graph updated (default off: it costs "
			"about what launching them does, but before the device starts; the DATs' graphs, replayed: "
			"set_dat(cuda_graph=), on by default).")
		.def(
			"reserve_point_pairs",
			[](SdfStep& s, int count) {
				DeviceScope scope(s.device);
				s.step->reservePointPairs(count);
			},
			py::arg("count"),
			"Room for at least this many of the SDF DAT's point pairs (168 bytes each). It follows the counts of earlier "
			"steps (1.5 x the most); a step that finds more than the room holds the bodies of the pairs past it where "
			"they started (take_dat_stats()['dropped']).")
		.def(
			"step",
			[](SdfStep& s, float dt) {
				if (!std::isfinite(dt) || dt <= 0.f)
					throw std::invalid_argument("dt must be finite and positive");
				py::object w = s.native();
				DeviceScope scope(s.device);
				py::gil_scoped_release release;
				return s.step->step(dt);
			},
			py::arg("dt") = 1.f / 60.f,
			"One step: the contacts, the solve, DAT. Returns the contacts' capacity (their count: contact_count_ptr).")
		.def_property_readonly("contacts_ptr",
							   [](const SdfStep& s) { return reinterpret_cast<std::uintptr_t>(s.step->contacts()); })
		.def_property_readonly(
			"contact_count_ptr", [](const SdfStep& s) { return reinterpret_cast<std::uintptr_t>(s.step->contactCountGpu()); })
		.def(
			"counts",
			[](SdfStep& s) {
				py::object w = s.native();
				DeviceScope scope(s.device);
				const b4_SdfStepCUDA::Counts c = s.step->counts();
				py::dict d;
				d["contacts"] = c.contacts;
				d["convex_pairs"] = c.convexPairs;
				d["convex_manifolds"] = c.convexManifolds;
				d["sdf_pairs"] = c.sdfPairs;
				d["sdf_contacts"] = c.sdfContacts;
				d["sdf_dropped"] = c.sdfDropped;
				return d;
			},
			"The last step's contacts and (a mixed world) convex-owned pairs, their manifolds, SDF-owned pairs, their "
			"contacts, SDF-owned pairs past the collider's room (waits for the stream: a readout).")
		.def(
			"take_dat_stats",
			[](SdfStep& s) {
				py::object w = s.native();
				DeviceScope scope(s.device);
				py::dict sdf = statsDict(s.step->takeSdfStats());
				if (!s.step->mixed())
					return sdf;
				const b4_DatCUDA::Stats c = s.step->takeConvexStats();
				py::dict convex;
				convex["projected"] = c.projected;
				convex["scaled"] = c.scaled;
				convex["isotropic"] = c.isotropic;
				convex["stopped"] = c.stopped;
				convex["all_back"] = c.allBack;
				convex["min_t"] = c.minT;
				convex["kept_dropped"] = c.keptDropped;
				convex["reach"] = c.reachMax;
				py::dict out;
				for (const char* k : {"projected", "scaled", "isotropic", "stopped", "all_back"})
					out[k] = convex[k].cast<int>() + sdf[k].cast<int>();
				out["min_t"] = std::min(convex["min_t"].cast<float>(), sdf["min_t"].cast<float>());
				out["reach"] = c.reachMax;
				out["dropped"] = sdf["dropped"];
				out["dropped_checks"] = sdf["dropped_checks"];
				out["convex"] = convex;
				out["sdf"] = sdf;
				return out;
			},
			"Since the last call (waits for the stream): body steps projected, scaled back, held by the bound, stopped, "
			"scaled back because a level or the rounds failed; the smallest scale; the SDF DAT's point pairs that had "
			"no room (dropped); the convex DAT's largest reach (a mixed world: also each DAT's own, 'convex' and 'sdf').")
		.def(
			"dat_readout",
			[](SdfStep& s) {
				py::object w = s.native();
				DeviceScope scope(s.device);
				const b4_DatSdfCUDA::Readout r = s.step->readout();
				py::dict d;
				d["checked_pairs"] = r.checkedPairs;
				d["point_pairs"] = r.pointPairs;
				d["room"] = r.room;
				d["held"] = r.held;
				d["last_motion_max"] = r.lastMotionMax;
				return d;
			},
			"The SDF DAT's last step (waits for the stream): candidate pairs checked, point pairs found and the room for "
			"them, bodies held by the bound's cap, the fastest body's motion [m].")
		.def(
			"dat_clearances",
			[](SdfStep& s) {
				py::object w = s.native();
				py::array_t<float> out(s.step->numCand());
				DeviceScope scope(s.device);
				s.step->clearances(out.mutable_data());
				return out;
			},
			"Per candidate pair within 6 mm at the current poses: the least signed distance of either's 2 mm samples "
			"from the other's surface [m] (< 0: in it; 1e30: farther). Waits for the stream.")
		.def_property_readonly(
			"graph_counts",
			[](const SdfStep& s) {
				unsigned long long captured = 0, instantiated = 0, uncaptured = 0, replays = 0;
				s.step->graphCounts(&captured, &instantiated, &uncaptured, &replays);
				py::dict d;
				d["captured"] = captured;
				d["instantiated"] = instantiated;
				d["uncaptured"] = uncaptured;
				d["dat_replays"] = replays;
				return d;
			},
			"Steps whose collision and solve were captured into a CUDA graph, executable graphs made, steps not "
			"captured (the first, those after a step that waited, those with CPU joints), the DATs' graph replays.");

	m.def(
		"dat_sdf_shapes",
		[](py::list pieces, FloatArray grid, std::vector<double> origin, double voxel, std::vector<double> half,
		   int firstPlate, int worlds, int perWorld, int numBodies, double pad, double maxReach, double spacing,
		   double edgeSpacing, bool conservative, bool exactPoints, py::object kinds, bool sdfMixed) {
			IntArray k;
			if (!kinds.is_none())
			{
				k = IntArray::ensure(kinds);
				if (!k || k.ndim() != 1 || k.shape(0) != numBodies)
					throw std::invalid_argument("kinds: one per body");
			}
			auto shapes = makeShapes(pieces, grid, origin, voxel, half, firstPlate, worlds, perWorld, numBodies, pad,
									 maxReach, spacing, edgeSpacing, conservative, exactPoints,
									 kinds.is_none() ? nullptr : k.data(), sdfMixed);
			auto rows3 = [](const b4_Array<float>& v) {
				py::array_t<float> a(std::vector<py::ssize_t>{py::ssize_t(v.size() / 3), 3});
				std::copy(v.begin(), v.end(), a.mutable_data());
				return a;
			};
			py::array_t<float> g(std::vector<py::ssize_t>{shapes->dims()[0], shapes->dims()[1], shapes->dims()[2]});
			std::copy(shapes->grid().begin(), shapes->grid().end(), g.mutable_data());
			py::array_t<int> cand(std::vector<py::ssize_t>{py::ssize_t(shapes->candidates().size() / 2), 2});
			std::copy(shapes->candidates().begin(), shapes->candidates().end(), cand.mutable_data());
			py::array_t<float> radii(shapes->radii().size());
			std::copy(shapes->radii().begin(), shapes->radii().end(), radii.mutable_data());
			py::dict d;
			d["grid"] = g;
			d["origin"] = std::vector<float>(shapes->origin(), shapes->origin() + 3);
			d["points"] = rows3(shapes->points());
			d["measure"] = rows3(shapes->measure());
			d["table"] = rows3(shapes->tablePoints());
			d["cand"] = cand;
			d["plate_radius"] = shapes->plateRadius();
			d["radii"] = radii;
			return d;
		},
		py::arg("pieces"), py::arg("grid"), py::arg("origin"), py::arg("voxel"), py::arg("half"), py::arg("first_plate"),
		py::arg("worlds"), py::arg("per_world"), py::arg("num_bodies"), py::arg("pad") = 0.006, py::arg("max_reach") = 0.04,
		py::arg("spacing") = 0.002, py::arg("edge_spacing") = 0.0005, py::arg("conservative") = true,
		py::arg("exact_points") = true, py::arg("kinds") = py::none(), py::arg("sdf_mixed") = true,
		"The SDF DAT's shapes as SdfStep.set_dat_shapes makes them (on the current device, or the CPU engine): the "
		"extended grid and its origin, the surface samples (points), the clearance readout's (measure), the tables' "
		"(table), the candidate pairs (kinds: those the collider owns), the plate's radius and each body's.");

	py::class_<DatHullUnion>(m, "DatHullUnion",
							 "The exact signed distance to a union of convex hulls (body frame), on a CUDA device or the "
							 "CPU engine: inside a hull, the largest of its face-plane distances, the smallest over the "
							 "hulls holding the point; outside, the distance to the nearest hull's surface. "
							 "plates/sdf_exact.py's HullUnion.")
		.def(py::init(&makeHullUnion), py::arg("vertices"), py::arg("triangles"), py::arg("triangle_range"),
			 py::arg("planes"), py::arg("plane_range"), py::arg("lo"), py::arg("hi"), py::arg("device") = 0,
			 "vertices (V, 3); triangles (T, 3): vertex indices; planes (P, 4): n, d with n.p - d <= 0 inside; per "
			 "hull (H rows) its runs of triangles and planes [start, end) (H, 2) and its box lo, hi (H, 3), grown a "
			 "little. device: the CUDA device (the CPU engine: ignored).")
		.def_property_readonly("device", [](const DatHullUnion& s) { return s.device; })
		.def(
			"phi",
			[](DatHullUnion& s, FloatArray points, float maxDist) {
				int n = 0;
				const float* p = rows(points, 3, "points", &n);
				py::array_t<float> out(n);
				float* o = out.mutable_data();
				{
					py::gil_scoped_release release;
					DeviceScope scope(s.device);
					s.u->phi(p, n, maxDist, o);
				}
				return out;
			},
			py::arg("points"), py::arg("max_dist") = 0.05f,
			"The exact signed distance at points (N, 3) [m], at most max_dist (float32, N).")
		.def(
			"cell_overshoot",
			[](DatHullUnion& s, FloatArray values, std::vector<float> origin, float voxel, IntArray cells, int sub,
			   float maxDist, float floor) {
				if (values.ndim() != 3)
					throw std::invalid_argument("values: a 3D array (x, y, z)");
				if (origin.size() != 3)
					throw std::invalid_argument("origin: 3 values");
				int n = 0;
				const int* c = rows(cells, 3, "cells", &n);
				py::array_t<float> out(n);
				float* o = out.mutable_data();
				{
					py::gil_scoped_release release;
					DeviceScope scope(s.device);
					s.u->cellOvershoot(values.data(), int(values.shape(0)), int(values.shape(1)), int(values.shape(2)),
									   origin.data(), voxel, c, n, sub, maxDist, floor, o);
				}
				return out;
			},
			py::arg("values"), py::arg("origin"), py::arg("voxel"), py::arg("cells"), py::arg("sub") = 6,
			py::arg("max_dist") = 0.05f, py::arg("floor") = -0.0005f,
			"A grid (nx, ny, nz), its first value at origin, voxel apart, and cells of it (N, 3: each cell's lowest "
			"corner): per cell, the most its trilinear value overstates the exact distance (at most max_dist) at "
			"(sub + 1)^3 points in it and on its faces where the exact distance is above floor; 0 if nowhere.");

	py::class_<DatHullRuler>(m, "DatHullRuler",
							 "The exact penetration of a World's candidate pairs of bodies (plates, and the tables' "
							 "box), on the World's device and stream: every two hulls of a pair whose bounding spheres "
							 "touch, by SAT (all face normals, all edge-edge cross products). plates/hull_ruler.py.")
		.def(py::init(&makeHullRuler), py::arg("world"), py::arg("first_plate"), py::arg("cand"), py::arg("vertices"),
			 py::arg("vertex_range"), py::arg("normals"), py::arg("normal_range"), py::arg("edges"),
			 py::arg("edge_range"), py::arg("centre"), py::arg("radius"), py::arg("plate_hulls"),
			 py::arg("table_hull"), py::arg("plate_radius"), py::arg("half"),
			 "cand (C, 2): a plate, then a plate or a table (a body before first_plate). Per hull (the plate's "
			 "plate_hulls, then the tables' box, table_hull; body frame): vertices, outward face normals and edge "
			 "directions (N, 3) and their runs [start, end) (H, 2), bounding sphere centre (H, 3) and radius (H). "
			 "plate_radius: the plate's farthest vertex from its centre of mass; half: the tables' box.")
		.def_property_readonly("device", [](const DatHullRuler& s) { return s.device; })
		.def(
			"clearances",
			[](DatHullRuler& s) {
				py::object w = s.native();
				py::array_t<float> out(s.r->numCand());
				DeviceScope scope(s.device);
				s.r->clearances(pointer<const b4_cuRigidBodyData>(w, "bodies_ptr"), out.mutable_data(), streamOf(w));
				return out;
			},
			"Per candidate pair at the current poses: -depth of its deepest overlapping hull pair [m], 1e30 where "
			"none overlap (waits for the stream).");

	m.def("dat_distance_transform", &distanceTransform, py::arg("mask"),
		  "scipy.ndimage.distance_transform_edt of a 3D array, exactly (on the host): each non-zero element's "
		  "Euclidean distance, in elements, to the nearest zero one (float64). The SDF DAT's grid extension.");
}
