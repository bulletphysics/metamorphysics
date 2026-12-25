//	The neural clock's CUDA kernels: mechanical_clock_train.py's network stepping mechanical_clock.py's clock,
//	without PyTorch (neural_clock_bindings.cpp binds them as metamorphysics.neural_clock).
//
//	A clock's state is in joint coordinates: the hinge angles (float64, summed over the whole run) and rates of
//	the six arbors and the pendulum, and the orientation and angular velocity of the cord's 20 links and the
//	weight, whose positions follow from the hour arbor's angle along their chain of ball joints. A frame computes
//	each clock's inputs (Features), runs them through the network's dense layers (Dense), and adds the network's
//	changes to the state (Advance). Each kernel reproduces the PyTorch code of the same purpose in
//	mechanical_clock_train.py (Clock.features, Net, advance and Model.mesh), in float32 but for the angles.

#pragma once

#include <cuda_runtime.h>

namespace b4_cuda
{
namespace neural_clock
{
constexpr int HINGES = 7;      // the six arbors and the pendulum
constexpr int CHAIN = 21;      // the cord's 20 links and the weight
constexpr int CANDIDATES = 4;  // the bodies a grab may take
constexpr int MESHES = 5;      // the gear meshes down the train
constexpr int TOOTH = 11;      // each arbor's place within a tooth of its wheel, and of its pinion (not the hour's)
//	sin and cos of the tooth places, the meshes, the pendulum's angle, the hinge rates, each chain body's first two
//	rotation columns, angular velocity, center and velocity, the grab's candidate and its pull
constexpr int INPUTS = 2 * TOOTH + MESHES + 1 + HINGES + 6 * CHAIN + 3 * 3 * CHAIN + CANDIDATES + 3;
constexpr int OUTPUTS = 2 * HINGES + 6 * CHAIN;  // each coordinate's change: angles, rates, turns, angular velocities
constexpr int STATE = 13;  // a body's row: position, quaternion (x, y, z, w), linear and angular velocity

//	The clock's fixed layout, from the network's file, and where its bodies go in a world.
struct Layout
{
	double teeth[6], pinions[6];
	double meshLow[MESHES], meshHigh[MESHES];  // the backlash the mesh correction keeps, when `correct`
	int correct;
	float anchor[3];            // where the cord is tied, in the hour arbor's frame
	float pa[CHAIN - 1][3];     // each ball joint down the chain, in the body above it
	float pb[CHAIN][3];         // and in the body below it (the first: the cord's tie)
	float axles[HINGES][3];     // each hinge's axle from the hour axle
	float hingePivots[HINGES][3];  // and its pivot in its body (the pendulum's frame is at its center of mass)
	int grabBodies[CANDIDATES];    // each grab candidate's body: hinge 0-6, chain 7-27
	float grabPoints[CANDIDATES][3];
	//	Drawing: the world's rows of a clock's bodies, and where its hour axle is.
	float axle[3];
	int perClock;
	int hingeRows[HINGES], chainRows[CHAIN];
};

//	x [n, INPUTS]: each clock's inputs, normalized by in_mean and in_std. grab [n] is the candidate held (-1: none)
//	and target [n, 3] its target from the hour axle.
void Features(const Layout& layout, const double* theta, const float* omega, const float* quat, const float* wvel,
			  const int* grab, const float* target, const float* inMean, const float* inStd, float* x, int n,
			  cudaStream_t stream);

//	y [n, outputs] = x [n, inputs] times weight [outputs, inputs] transposed, plus bias, through SiLU if `silu`.
void Dense(const float* x, const float* weight, const float* bias, float* y, int n, int inputs, int outputs,
		   bool silu, cudaStream_t stream);

//	The precision of the dense layers' products. Fp32 runs on the CUDA cores (Dense); the others on the tensor
//	cores (DenseTensorCores), their sums, biases and SiLU in float32.
enum class Precision
{
	Fp32,  // float32 products
	Tf32,  // float32 numbers rounded to 10 bits of mantissa
	Fp16,  // float16 weights and activations
	Bf16,  // bfloat16 weights and activations
};

//	The size of an activation or weight between tensor-core layers: 4 bytes for Fp32 and Tf32, 2 otherwise.
int StorageBytes(Precision precision);

//	count float32 values as Fp16 or Bf16 (for Fp32 and Tf32, a copy).
void ToStorage(Precision precision, const float* in, void* out, size_t count, cudaStream_t stream);

//	Dense on the tensor cores: x is float32 if xFloat, else stored in `precision`; weight is stored in `precision`;
//	y is float32 if yFloat, else stored in `precision`.
void DenseTensorCores(Precision precision, const void* x, bool xFloat, const void* weight, const float* bias, void* y,
					  bool yFloat, int n, int inputs, int outputs, bool silu, cudaStream_t stream);

//	The state moved by the network's normalized changes y [n, OUTPUTS], then the meshes kept within their backlash
//	if layout.correct.
void Advance(const Layout& layout, const float* y, const float* outMean, const float* outStd, double* theta,
			 float* omega, float* quat, float* wvel, int n, cudaStream_t stream);

//	Each clock's moving bodies' rows of poses [n, layout.perClock, STATE], world frame, the clock at offsets [n, 3].
void Poses(const Layout& layout, const double* theta, const float* omega, const float* quat, const float* wvel,
		   const float* offsets, float* poses, int n, cudaStream_t stream);
}  // namespace neural_clock
}  // namespace b4_cuda
