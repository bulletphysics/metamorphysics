#include "b4_pybind_bridge.h"
#include "bullet4/narrowphase/sdf_collision_cuda.h"
#include <array>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <tuple>
namespace py = pybind11;
namespace {
using Collider = b4_SdfCollisionCUDA;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
std::vector<float> seedValues(py::object obj) {
    if (obj.is_none())
        return {};
    Array a = Array::ensure(obj);
    if (!a || a.ndim() != 2 || a.shape(1) != 3)
        throw std::invalid_argument("seeds must be an (N,3) array");
    return std::vector<float>(a.data(), a.data() + a.size());
}
int compute(Collider &self, py::object world, bool deviceCounts = false) {
    if (py::hasattr(world, "native"))
        world = world.attr("native");  // a World: its native world (whose device is a number on either engine)
    if (world.attr("device").cast<int>() != self.device())
        throw std::invalid_argument("SDF collider and world must use the same CUDA device");
    int n = world.attr("num_bodies").cast<int>();
    world.attr("compute_aabbs")();
    auto stream = reinterpret_cast<cudaStream_t>(world.attr("stream_ptr").cast<std::uintptr_t>());
    auto bodies = reinterpret_cast<void *>(world.attr("bodies_ptr").cast<std::uintptr_t>());
    auto aabbs = reinterpret_cast<void *>(world.attr("aabbs_ptr").cast<std::uintptr_t>());
    {
        //  The GIL is released around the CUDA work, so a scene split across GPUs computes on all of them at once.
        py::gil_scoped_release release;
        self.updateAabbs(n, bodies, aabbs, stream);
    }
    int pairs = deviceCounts ? world.attr("compute_overlapping_pairs_device")(self.pairCapacity()).cast<int>()
                             : world.attr("compute_overlapping_pairs")().cast<int>();
    auto pairsPtr = reinterpret_cast<void *>(world.attr("pairs_ptr").cast<std::uintptr_t>());
    auto countPtr = deviceCounts ? reinterpret_cast<const int*>(world.attr("pair_count_ptr").cast<std::uintptr_t>()) : nullptr;
    py::gil_scoped_release release;
    if (deviceCounts) return self.computeDevice(pairs, countPtr, pairsPtr, bodies, aabbs, stream);
    return self.compute(pairs, pairsPtr, bodies, aabbs, stream);
}
} // namespace
void bindSdf(py::module_ &m) {
    py::class_<Collider>(m, "SdfCollider", py::module_local(),
                         "Optional CUDA SDF narrowphase using native SAP pairs and contact solver buffers. "
                         "Every body needs an assigned SDF.")
        .def(py::init<int, int, int>(), py::arg("max_bodies"), py::arg("max_pairs") = 65536,
             py::arg("device") = -1)
        .def(
            "register_shape",
            [](Collider &self, const std::string &kind, const std::vector<float> &p,
               const std::vector<float> &bounds, py::object seeds) {
                Collider::Kind k;
                if (kind == "sphere")
                    k = Collider::SPHERE;
                else if (kind == "box")
                    k = Collider::BOX;
                else if (kind == "cylinder")
                    k = Collider::CYLINDER;
                else if (kind == "torus")
                    k = Collider::TORUS;
                else if (kind == "capsule")
                    k = Collider::CAPSULE;
                else if (kind == "plane")
                    k = Collider::PLANE;
                else if (kind == "bolt")
                    k = Collider::BOLT;
                else if (kind == "nut")
                    k = Collider::NUT;
                else
                    throw std::invalid_argument("Unknown SDF shape: " + kind);
                auto sv = seedValues(seeds);
                b4_ClearLastError();
                int idx = self.addShape(k, b4Span(p), b4Span(bounds), b4Span(sv));
                b4CheckLastError();
                return idx;
            },
            py::arg("kind"), py::arg("parameters"), py::arg("bounds"), py::arg("seeds") = py::none())
        .def(
            "register_grid",
            [](Collider &self, Array values, const std::vector<float> &origin,
               const std::vector<float> &spacing, py::object seeds) {
                if (values.ndim() != 3 || origin.size() != 3 || spacing.size() != 3)
                    throw std::invalid_argument("Expected a 3D grid, origin XYZ and spacing XYZ");
                int dims[3] = {(int)values.shape(0), (int)values.shape(1), (int)values.shape(2)};
                auto sv = seedValues(seeds);
                b4_ClearLastError();
                int idx = self.addGrid(values.data(), dims, origin.data(), spacing.data(), b4Span(sv));
                b4CheckLastError();
                return idx;
            },
            py::arg("values"), py::arg("origin"), py::arg("spacing"), py::arg("seeds") = py::none())
        .def(
            "register_compound",
            [](Collider &self,
               const std::vector<std::tuple<int, std::array<float, 3>, std::array<float, 4>>> &children) {
                std::vector<int> shapes;
                std::vector<float> poses;
                for (const auto &[shape, position, orientation] : children) {
                    shapes.push_back(shape);
                    poses.insert(poses.end(), position.begin(), position.end());
                    poses.insert(poses.end(), orientation.begin(), orientation.end());
                }
                b4_ClearLastError();
                int idx = self.addCompound(b4Span(shapes), b4Span(poses));
                b4CheckLastError();
                return idx;
            },
            py::arg("children"),
            "Union of registered SDF shapes, for a body using World.register_compound_shape.\n"
            "children is a list of (shape_index, (x, y, z), (qx, qy, qz, qw)) in the compound's\n"
            "frame, the same layout as the rigid-body compound, so one list can describe both.\n"
            "Children cannot be compounds. Bounds and surface seeds come from the children.")
        .def(
            "register_triangles",
            [](Collider &self, py::array_t<int, py::array::c_style | py::array::forcecast> vertexBodies, float radius) {
                if (vertexBodies.ndim() != 2 || vertexBodies.shape(1) != 3)
                    throw std::invalid_argument("vertex_bodies must be an (N,3) array of body indices");
                const int count = (int)vertexBodies.shape(0), first = self.addTriangles(vertexBodies.data(), count, radius);
                py::list shapes;
                for (int i = 0; i < count; ++i)
                    shapes.append(first + i);
                return shapes;
            },
            py::arg("vertex_bodies"), py::arg("radius"),
            "Deforming triangles, one shape each (returned): triangle i's corners are the positions of the bodies\n"
            "vertex_bodies[i] (an (N,3) array), rounded by radius, read from the world's bodies each step. One body\n"
            "uses a triangle (such as cloth.py's triangle hulls), in any pose: its bounds and seeds (the corners and\n"
            "centroid) follow the triangle.")
        .def(
            "register_mesh",
            [](Collider &self, Array triangles, py::array_t<int, py::array::c_style | py::array::forcecast> bvhNodes,
               std::array<float, 3> aabbMin, std::array<float, 3> aabbMax, std::array<float, 3> quantization,
               float radius) {
                if (triangles.ndim() != 3 || triangles.shape(1) != 3 || triangles.shape(2) != 3)
                    throw std::invalid_argument("triangles must be an (N,3,3) array of corners");
                if (bvhNodes.ndim() != 2 || bvhNodes.shape(1) != 4)
                    throw std::invalid_argument("bvh_nodes must be an (M,4) int32 array of 16-byte nodes");
                return self.addMesh(triangles.data(), (int)triangles.shape(0), bvhNodes.data(), (int)bvhNodes.shape(0),
                                    aabbMin.data(), aabbMax.data(), quantization.data(), radius);
            },
            py::arg("triangles"), py::arg("bvh_nodes"), py::arg("bvh_aabb_min"), py::arg("bvh_aabb_max"),
            py::arg("bvh_quantization"), py::arg("radius"),
            "A static triangle mesh with its quantized BVH (World.concave_mesh_data's; register_world_mesh takes it\n"
            "from the World): triangles (N,3,3) in the frame of the body that uses it, rounded by radius (> 0: a\n"
            "surface, not a solid; more than the contacts' depths). A pair with it is searched once per triangle of the\n"
            "BVH under the other body's box; those pairs count against max_pairs. Returns the shape.")
        .def(
            "register_world_mesh",
            [](Collider &self, py::object world, int body, float radius) {
                py::dict mesh = world.attr("concave_mesh_data")(body);
                Array triangles = Array::ensure(mesh["triangles"]);
                auto nodes = py::array_t<int, py::array::c_style | py::array::forcecast>::ensure(mesh["bvh_nodes"]);
                auto vec = [](py::handle h) {
                    auto t = h.cast<std::array<float, 3>>();
                    return t;
                };
                auto lo = vec(mesh["bvh_aabb_min"]), hi = vec(mesh["bvh_aabb_max"]), q = vec(mesh["bvh_quantization"]);
                return self.addMesh(triangles.data(), (int)triangles.shape(0), nodes.data(), (int)nodes.shape(0),
                                    lo.data(), hi.data(), q.data(), radius);
            },
            py::arg("world"), py::arg("body"), py::arg("radius"),
            "register_mesh with a World body's concave mesh (register_concave_mesh_shape): its triangles and the BVH\n"
            "the World built, so SDF bodies collide with it by SDF-DCD. Give the returned shape to that body\n"
            "(set_body_shape). Returns the shape.")
        .def("set_body_shape", &Collider::setBodyShape, py::arg("body"), py::arg("shape"))
        .def(
            "set_body_shapes",
            [](Collider &self, py::array_t<int, py::array::c_style | py::array::forcecast> bodies,
               py::array_t<int, py::array::c_style | py::array::forcecast> shapes) {
                if (bodies.ndim() != 1 || shapes.ndim() != 1 || (shapes.shape(0) != bodies.shape(0) && shapes.shape(0) != 1))
                    throw std::invalid_argument("bodies and shapes must be 1-D, of one length (or one shape for all)");
                for (py::ssize_t i = 0; i < bodies.shape(0); ++i)
                    self.setBodyShape(bodies.data()[i], shapes.data()[shapes.shape(0) == 1 ? 0 : i]);
            },
            py::arg("bodies"), py::arg("shapes"), "set_body_shape for many bodies (shapes: one per body, or one for all).")
        .def(
            "configure",
            [](Collider &self, py::object iterations, py::object tolerance, py::object epsilon,
               py::object alpha, py::object margin, py::object seeds, py::object contactOffset,
               py::object stochasticSampling, py::object cacheReplacementThreshold, py::object contacts,
               py::object shallowOverlap, py::object threadContacts, py::object capsuleContacts, py::object lanesPerPair,
               py::object packContacts, py::object sphereContacts) {
                auto s = self.settings();
                if (!iterations.is_none())
                    s.iterations = iterations.cast<int>();
                if (!tolerance.is_none())
                    s.tolerance = tolerance.cast<float>();
                if (!epsilon.is_none())
                    s.epsilon = epsilon.cast<float>();
                if (!alpha.is_none())
                    s.alpha = alpha.cast<float>();
                if (!margin.is_none())
                    s.margin = margin.cast<float>();
                if (!seeds.is_none())
                    s.seeds = seeds.cast<int>();
                if (!contactOffset.is_none())
                    s.contactOffset = contactOffset.cast<float>();
                if (!stochasticSampling.is_none())
                    s.stochasticSampling = stochasticSampling.cast<bool>();
                if (!cacheReplacementThreshold.is_none())
                    s.cacheReplacementThreshold = cacheReplacementThreshold.cast<float>();
                if (!contacts.is_none())
                    s.contacts = contacts.cast<int>();
                if (!shallowOverlap.is_none())
                    s.shallowOverlap = shallowOverlap.cast<bool>();
                if (!threadContacts.is_none())
                    s.threadContacts = threadContacts.cast<bool>();
                if (!capsuleContacts.is_none())
                    s.capsuleContacts = capsuleContacts.cast<bool>();
                if (!sphereContacts.is_none())
                    s.sphereContacts = sphereContacts.cast<bool>();
                if (!lanesPerPair.is_none())
                    s.lanesPerPair = lanesPerPair.cast<int>();
                if (!packContacts.is_none())
                    s.packAngle = py::isinstance<py::bool_>(packContacts) ? (packContacts.cast<bool>() ? 5.f : 0.f)
                                                                           : packContacts.cast<float>();
                self.setSettings(s);
            },
            py::arg("iterations") = py::none(), py::arg("tolerance") = py::none(),
            py::arg("epsilon") = py::none(), py::arg("alpha") = py::none(), py::arg("margin") = py::none(),
            py::arg("seeds") = py::none(), py::arg("contact_offset") = py::none(),
            py::arg("stochastic_sampling") = py::none(), py::arg("cache_replacement_threshold") = py::none(),
            py::arg("contacts") = py::none(), py::arg("shallow_overlap") = py::none(),
            py::arg("thread_contacts") = py::none(), py::arg("capsule_contacts") = py::none(),
            py::arg("lanes_per_pair") = py::none(), py::arg("pack_contacts") = py::none(),
            py::arg("sphere_contacts") = py::none(),
            "contacts: the points kept per pair (the temporal manifold, 1 to 32, default 4), each a contact;\n"
            "pack_contacts: publish those points as manifolds of up to four whose normals are within this angle\n"
            "[degrees, 0 to 90] of the manifold's first (best-ranked) point (True: 5, False or 0: off, the default:\n"
            "every point a one-point contact). Fewer, fuller manifolds take fewer solver batches and get the PGS\n"
            "manifold model's friction (at the manifold's centre, plus twist). The search path only; thread and\n"
            "capsule contacts stay one-point;\n"
            "shallow_overlap: overlaps as twice the shallower depth, not the sum of both (for fields that are not\n"
            "distances away from their surfaces, such as grids of thin walls);\n"
            "thread_contacts: bolt-nut pairs' contacts sampled on the nut's flanks, crests and faces in seeds / 4\n"
            "sectors around its axis, instead of the search (seeds >= 4);\n"
            "capsule_contacts (default on): pairs with a capsule (a \"capsule\" shape, along its y axis, or a compound\n"
            "of one, such as one turned onto z for a World.register_capsule_shape body) get contacts from the capsule's\n"
            "segment in the other shape's field - its ends and the distance's minima along it, at most\n"
            "min(contacts, seeds) - instead of the search;\n"
            "sphere_contacts (default off): pairs with a sphere (a \"sphere\" shape, or a compound of one) and any shape but\n"
            "a capsule get one contact from the sphere's centre projected onto the other shape's surface (along the\n"
            "field's gradient, then corrected there) instead of the search: exact for distance fields, deterministic,\n"
            "and read inside a grid's band;\n"
            "lanes_per_pair: minimum CUDA tile width (0 or a power of two <=32). Changes scheduling only, not seeds or iterations.")
        .def(
            "evaluate",
            [](Collider &self, int shape, Array points) {
                if (points.ndim() != 2 || points.shape(1) != 3)
                    throw std::invalid_argument("points must be an (N,3) array");
                py::array_t<float> result(std::vector<py::ssize_t>{points.shape(0), 4});
                self.evaluate(shape, points.shape(0), points.data(), result.mutable_data());
                return result;
            },
            py::arg("shape"), py::arg("points"),
            "Return (N,4) rows containing distance and gradient XYZ, evaluated on CUDA.")
        .def("compute", [](Collider& self, py::object world) { return compute(self,world); }, py::arg("world"),
             "Update conservative SDF AABBs, run native broadphase and CUDA SDF narrowphase; return contact "
             "count.")
        .def("compute_device", [](Collider& self, py::object world) { return compute(self,world,true); }, py::arg("world"),
             "CUDA-only SAP/SDF counts. Returns contact capacity; pass contact_count_ptr to solve_and_integrate.")
        .def_property_readonly("contact_count_ptr", [](Collider& self) { return reinterpret_cast<std::uintptr_t>(self.contactCountGpu()); })
        .def_property_readonly("pair_capacity", &Collider::pairCapacity,
                               "The body pairs compute_pairs and compute_pairs_device take at most (max_pairs).")
        .def(
            "step",
            [](Collider &self, py::object world, float dt) {
                int count = compute(self, world);
                world.attr("solve_joints")(dt);
                world.attr("solve_and_integrate")(count, reinterpret_cast<std::uintptr_t>(self.contacts()),
                                                  dt);
                return count;
            },
            py::arg("world"), py::arg("dt") = 1.f / 60.f)
        .def(
            "update_aabbs",
            [](Collider &self, int bodies, std::uintptr_t bodiesPtr, std::uintptr_t aabbsPtr, std::uintptr_t stream) {
                py::gil_scoped_release release;
                self.updateAabbs(bodies, reinterpret_cast<const void *>(bodiesPtr), reinterpret_cast<void *>(aabbsPtr),
                                 reinterpret_cast<cudaStream_t>(stream), true);
            },
            py::arg("num_bodies"), py::arg("bodies_ptr"), py::arg("aabbs_ptr"), py::arg("stream_ptr"),
            "The SDF bounds of the bodies with SDF shapes into an AABB buffer (2 float4 per body, as World's); the\n"
            "others' are left as they are. For serving a subset of a world's bodies with compute_pairs.")
        .def(
            "compute_pairs",
            [](Collider &self, int pairs, std::uintptr_t pairsPtr, std::uintptr_t bodiesPtr, std::uintptr_t aabbsPtr,
               std::uintptr_t stream) {
                py::gil_scoped_release release;
                return self.compute(pairs, reinterpret_cast<const void *>(pairsPtr),
                                    reinterpret_cast<const void *>(bodiesPtr), reinterpret_cast<const void *>(aabbsPtr),
                                    reinterpret_cast<cudaStream_t>(stream));
            },
            py::arg("num_pairs"), py::arg("pairs_ptr"), py::arg("bodies_ptr"), py::arg("aabbs_ptr"), py::arg("stream_ptr"),
            "The SDF narrowphase of the given body pairs (int4 per pair: the two bodies) with update_aabbs' boxes;\n"
            "pairs with a body without an SDF shape are skipped. Returns the contact count (contacts_ptr).")
        .def(
            "compute_pairs_device",
            [](Collider &self, int capacity, std::uintptr_t countPtr, std::uintptr_t pairsPtr, std::uintptr_t bodiesPtr,
               std::uintptr_t aabbsPtr, std::uintptr_t stream) {
                py::gil_scoped_release release;
                return self.computeDevice(capacity, reinterpret_cast<const int *>(countPtr),
                                          reinterpret_cast<const void *>(pairsPtr),
                                          reinterpret_cast<const void *>(bodiesPtr),
                                          reinterpret_cast<const void *>(aabbsPtr),
                                          reinterpret_cast<cudaStream_t>(stream));
            },
            py::arg("pair_capacity"), py::arg("pair_count_ptr"), py::arg("pairs_ptr"), py::arg("bodies_ptr"),
            py::arg("aabbs_ptr"), py::arg("stream_ptr"),
            "compute_pairs with the pairs' count on the device (pair_capacity of them at most), and no read-back:\n"
            "returns the contact capacity; the count is at contact_count_ptr.")
        .def("clear_cache", &Collider::clearCache)
        .def_property_readonly(
            "contacts_ptr", [](Collider &self) { return reinterpret_cast<std::uintptr_t>(self.contacts()); })
        .def_property_readonly("device", &Collider::device);
}
