#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include "cloth_cuda.h"
#include "soft_surface_cuda.h"
namespace py = pybind11;
namespace {
using ptr = std::uintptr_t;
template <class T = void> T* P(ptr p) { return reinterpret_cast<T*>(p); }
cudaStream_t S(ptr s) { return reinterpret_cast<cudaStream_t>(s); }
void check()
{
    auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
void bindCloth(py::module_& parent)
{
    auto m = parent.def_submodule("cloth", "Device-resident stages of cloth.py; every pointer is a device address.");
    m.def("update_soft_surface", [](int count, ptr topology, ptr bodies, ptr vertices, long long first_vertex, ptr stream) {
        if (count < 1 || !topology || !bodies || !vertices || first_vertex < 0)
            throw std::invalid_argument("Invalid soft surface buffers");
        b4_cuda::cloth::updateSoftSurface(count, P<const int>(topology), P(bodies), P<float>(vertices),
                                           first_vertex, S(stream));
        check();
    }, py::arg("count"), py::arg("topology"), py::arg("bodies"), py::arg("vertices"),
       py::arg("first_vertex"), py::arg("stream"),
       "Write two-sided positions and normals for an indexed deformable into a renderer vertex buffer.");
    m.def("update_hulls", [](int count, ptr triangles, ptr vertex_map, ptr bodies, py::dict pools, float half_thickness, ptr stream) {
        if (count < 0 || (count && (!triangles || !vertex_map || !bodies))) throw std::invalid_argument("Invalid hull buffers");
        b4_cuda::cloth::ShapePools p;
        p.collidables = P(pools["collidables"].cast<ptr>());
        p.polyhedra = P(pools["polyhedra"].cast<ptr>());
        p.vertices = P(pools["vertices"].cast<ptr>());
        p.faces = P(pools["faces"].cast<ptr>());
        p.indices = P<const int>(pools["indices"].cast<ptr>());
        p.edges = P(pools["edges"].cast<ptr>());
        p.aabbs = P(pools["local_aabbs"].cast<ptr>());
        b4_cuda::cloth::updateHulls(count, P<const int>(triangles), P<const int>(vertex_map), P(bodies), p, half_thickness, S(stream));
        check();
    }, py::arg("count"), py::arg("triangles"), py::arg("vertex_map"), py::arg("bodies"), py::arg("pools"),
       py::arg("half_thickness"), py::arg("stream"));
    m.attr("CONTACT_BYTES") = (int)sizeof(b4_cuda::cloth::ClothContact);
    m.attr("SDF_BODY") = b4_cuda::cloth::SDF_BODY;
    m.def("compact", [](int slots, ptr live_count, ptr input, ptr output, ptr selected, ptr owners,
                        ptr flags, ptr scratch, size_t bytes, ptr stream, bool sdf_pairs) {
        if (slots <= 0 || !input || !output || !selected || !flags || (scratch && !bytes) || (sdf_pairs && !owners))
            throw std::invalid_argument("Invalid cloth selection buffers");
        size_t required = b4_cuda::cloth::compact(slots, P<const int>(live_count), P(input), P(output),
            P<int>(selected), P<const int>(owners), P<unsigned char>(flags), P(scratch), bytes, S(stream), sdf_pairs);
        check();
        return required;
    }, py::arg("slots"), py::arg("live_count"), py::arg("input"), py::arg("output"), py::arg("selected"),
       py::arg("owners"), py::arg("flags"), py::arg("scratch"), py::arg("bytes"), py::arg("stream"),
       py::arg("sdf_pairs") = false,
       "Stable selection of pairs (owners: the narrowphase's, or with sdf_pairs the SDF collider's: the pairs with a\n"
       "body whose owner code is SDF_BODY) or of active manifolds (no owners).");
    m.def("append_contacts", [](ptr dst, ptr dst_count, int dst_capacity, ptr src, ptr src_count, int src_slots,
                                ptr stream) {
        if (!dst || !dst_count || dst_capacity < 0 || src_slots < 0 || (src_slots && !src))
            throw std::invalid_argument("Invalid contact append buffers");
        b4_cuda::cloth::appendContacts(P(dst), P<int>(dst_count), dst_capacity, P(src), P<const int>(src_count),
                                        src_slots, S(stream));
        check();
    }, py::arg("dst"), py::arg("dst_count"), py::arg("dst_capacity"), py::arg("src"), py::arg("src_count"),
       py::arg("src_slots"), py::arg("stream"),
       "Append the b4_Contact4 records src[0, *src_count) (src_count 0: src_slots of them) after dst's *dst_count\n"
       "records and raise *dst_count, on the device.");
    m.def("collect", [](int count, ptr contacts, ptr bodies, ptr owners, ptr cloth_contacts, ptr cloth_count,
                        int capacity, ptr stream, ptr live_count, bool append) {
        if (count < 0 || capacity < 0 || !bodies || !owners || !cloth_contacts || !cloth_count || (count && !contacts))
            throw std::invalid_argument("Invalid contact buffers");
        b4_cuda::cloth::collectContacts(count, P(contacts), P(bodies), P<const int>(owners), P(cloth_contacts),
                                       P<int>(cloth_count), capacity, S(stream), P<const int>(live_count), append);
        check();
    }, py::arg("count"), py::arg("contacts"), py::arg("bodies"), py::arg("owners"), py::arg("cloth_contacts"),
       py::arg("cloth_count"), py::arg("capacity"), py::arg("stream"), py::arg("live_count") = 0,
       py::arg("append") = false);
    m.def("solve", [](ptr cloth_contacts, ptr cloth_count, int capacity, ptr bodies, int num_bodies, ptr owner_scratch,
                      int iterations, int colors, float position_factor, float slop, float max_push_speed, float friction,
                      py::sequence gravity, float dt, ptr stream, ptr inertias) {
        if (!cloth_contacts || !cloth_count || !bodies || !owner_scratch || num_bodies < 1 || iterations < 0 || colors < 0)
            throw std::invalid_argument("Invalid cloth solver arguments");
        b4_cuda::cloth::ClothSolverParams p;
        p.iterations = iterations; p.colors = colors; p.positionFactor = position_factor; p.slop = slop;
        p.maxPushSpeed = max_push_speed; p.friction = friction; p.inertias = P(inertias);
        b4_cuda::cloth::solveContacts(P(cloth_contacts), P<const int>(cloth_count), capacity, P(bodies), num_bodies,
                                     P<int>(owner_scratch), p, gravity[0].cast<float>(), gravity[1].cast<float>(),
                                     gravity[2].cast<float>(), dt, S(stream));
        check();
    }, py::arg("cloth_contacts"), py::arg("cloth_count"), py::arg("capacity"), py::arg("bodies"), py::arg("num_bodies"),
       py::arg("owner_scratch"), py::arg("iterations") = 4, py::arg("colors") = 8, py::arg("position_factor") = 0.2f,
       py::arg("slop") = 0.005f, py::arg("max_push_speed") = 2.f, py::arg("friction") = 0.5f,
       py::arg("gravity"), py::arg("dt"), py::arg("stream"), py::arg("inertias") = 0);
    py::class_<b4_cuda::cloth::CellBatcher>(m, "CellBatcher", py::module_local(),
        "Solves the collected cloth contacts on the pipeline's cell batching instead of the graph colouring of solve().")
        .def(py::init([](int capacity, std::vector<int> grid, float cell_size, ptr stream) {
                 if (grid.size() != 3) throw std::invalid_argument("grid must have three dimensions");
                 return new b4_cuda::cloth::CellBatcher(capacity, grid[0], grid[1], grid[2], cell_size, S(stream));
             }), py::arg("capacity"), py::arg("grid"), py::arg("cell_size"), py::arg("stream"))
        .def("solve", [](b4_cuda::cloth::CellBatcher& self, ptr cloth_contacts, ptr cloth_count, ptr bodies, int iterations,
                         float position_factor, float slop, float max_push_speed, float friction, py::sequence gravity,
                         float dt, ptr inertias) {
                 b4_cuda::cloth::ClothSolverParams p;
                 p.iterations = iterations; p.positionFactor = position_factor; p.slop = slop;
                 p.maxPushSpeed = max_push_speed; p.friction = friction; p.inertias = P(inertias);
                 self.solve(P(cloth_contacts), P<const int>(cloth_count), P(bodies), p, gravity[0].cast<float>(),
                            gravity[1].cast<float>(), gravity[2].cast<float>(), dt);
                 check();
             }, py::arg("cloth_contacts"), py::arg("cloth_count"), py::arg("bodies"), py::arg("iterations") = 4,
             py::arg("position_factor") = 0.2f, py::arg("slop") = 0.005f, py::arg("max_push_speed") = 2.f,
             py::arg("friction") = 0.5f, py::arg("gravity"), py::arg("dt"), py::arg("inertias") = 0);
    m.def("update_surface", [](int nx, int ny, ptr grid_bodies, ptr bodies, ptr vertices, long long first_vertex, ptr stream) {
        if (nx < 1 || ny < 1 || !grid_bodies || !bodies || !vertices) throw std::invalid_argument("Invalid surface buffers");
        b4_cuda::cloth::updateSurface(nx, ny, P<const int>(grid_bodies), P(bodies), P<float>(vertices), first_vertex, S(stream));
        check();
    }, py::arg("nx"), py::arg("ny"), py::arg("grid_bodies"), py::arg("bodies"), py::arg("vertices"),
       py::arg("first_vertex"), py::arg("stream"));
}
