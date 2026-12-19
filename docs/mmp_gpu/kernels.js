// The WebGPU kernels, each defined by its CUDA kernel's arguments in order (see gpu.js): [name, type] for a value,
// [name, 'ptr', WGSL element type] for a pointer. `block`: CUDA's block size, which the WGSL file's @workgroup_size
// has (checked against a capture's launch), unless `workgroup` says otherwise (a kernel written for another size,
// launched with the same grid). `extra`: buffers beyond CUDA's arguments, [name, element type, bytes(launch)].
// `compare` (for the replay test): how to compare an argument's buffer after the launch when not word for word -
// 'set' (records in any order: pairs appended by atomics), 'xyz' (float4s whose w CUDA leaves undefined).
import { STRUCTS } from './gpu.js';
import { BROADPHASE_KERNELS } from './kernels_broadphase.js';
import { NARROWPHASE_KERNELS } from './kernels_narrowphase.js';
import { SOLVER_SETUP_KERNELS } from './kernels_solver_setup.js';
import { PGS_KERNELS } from './kernels_pgs.js';

Object.assign(STRUCTS, {
  // MMP_cuSpeculative (shared/MMP_Collidable.h)
  Speculative: { size: 32, align: 8, fields: [['convex', 'f32'], ['sphere', 'f32'], ['maxSpeculativePairs', 'i32'],
    ['convexGpu', 'ptr64'], ['convexBodies', 'ptr64']] },
});

export const KERNELS = { ...BROADPHASE_KERNELS, ...NARROWPHASE_KERNELS, ...SOLVER_SETUP_KERNELS, ...PGS_KERNELS };

// The kernel a capture's launch name stands for ('solvePassKernel<PASS_PUSH>' stays as it is; a template's
// decltype noise is dropped).
export function kernelForLaunch(name) {
  if (KERNELS[name]) return name;
  const base = name.replace(/<decltype.*$/, '');
  return KERNELS[base] ? base : null;
}
