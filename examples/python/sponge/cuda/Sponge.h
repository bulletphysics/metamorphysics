#pragma once
#include <cstddef>

// All arrays contiguous, native byte order (see sponge/foam.py:pack_model).
struct SpongeMesh {
    static constexpr int N = 105, T = 288, K = 24;
    int tets[T][4];
    float B[T][10]; // inverse rest matrix, row-major, then volume
    int adj[N][16];
    float rest[N][3], modes[K][N][3], eigen[K];
    float mass, mu, lambda, lmax;
};
enum SpongeMethod { NeoHookean, Corotated, Reduced, NeDO, NeDOXPBD };

// Init copies host data once. Call foamFree even on error. Bodies are borrowed
// device storage, stride 80 bytes, position and velocity at offsets 0 and 32.
// Optional fusedConfig is the shared NeDO Fused descriptor. Its device
// buffers must stay alive until foamFree. Without it, NeDO uses cuBLAS.
extern "C" const char *foamCreate(void **handle, void *stream, float *bodies, int first, int copies,
                                const SpongeMesh *mesh, size_t sizeBytes, const void *weights = nullptr,
                                size_t bytes = 0, const void *fusedConfig = nullptr);
// Enqueue the velocity solve on the supplied stream. Optional device test buffer
// [copies][N][3] selects a force-only evaluation for the two full FEM laws.
extern "C" const char *foamStep(void *handle, int method, int iterations, float dt,
                                float *testForces = nullptr);
extern "C" void foamFree(void *handle);

// Single-sponge interaction. Device input is two [links][13] state tables,
// or two xyz mouse targets + enabled flag for direct dragging (links == 0).
// Tool links occupy the contiguous body range just before the sponge. With
// links, set world gravity to zero. This kernel applies gravity to the foam.
extern "C" const char *foamDrive(void *handle, const float *input, int links, int phase, int steps, float dt);

// Force-limited world spring for the translating tool. Input: two local link
// tables as above, followed by target xyz (m), mass (kg), frequency (Hz), max
// force (N). Split mass equally among the links. Device state: center xyz (m),
// velocity xyz (m/s), force xyz and frame peak force (N). Call for phases 0
// through steps inclusive, with one foam/contact step between successive calls.
extern "C" const char *foamServo(void *handle, const float *input, float *state,
                                int links, int phase, int steps, float dt);
