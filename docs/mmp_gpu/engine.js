// The WebGPU engine's host side: a port of the C++ host code that launches the kernels (MMP_GpuRigidBodyPipelineCUDA,
// MMP_GpuSapBroadphaseCUDA, MMP_GpuNarrowPhaseCUDA, MMP_GpuPgsContactSolverCUDA) for the box scene, as a step with
// device-side counts runs it (MMP_EXACT_COUNTS=0): launches sized by capacities, the counts read by the kernels.
// As the CUDA engine captures its step into a CUDA graph, the step's commands are recorded once (pipelines, bind
// groups with their uniforms, grids, buffer clears) and replayed every frame.
import { createDevice, KernelLibrary, packParams, pointerMask, dummySlot } from './gpu.js';
import { KERNELS } from './kernels.js';
import { buildBoxScene } from './scene_boxes.js';
import { UNIT_SPHERE_162 } from './unit_sphere162.js';

const blocks = (n, size = 64) => Math.max(1, Math.ceil(n / size));
const f32 = Math.fround;
const MMP_RADIX_BLOCK_SORT_MAX = 8192;

export class MmpWebGpuEngine {
  static async create({ nx, ny, nz, device = null, baseUrl = new URL('./', import.meta.url) }) {
    const gpu = device ? { device } : await createDevice();
    const engine = new MmpWebGpuEngine(gpu.device, baseUrl, buildBoxScene(nx, ny, nz));
    await engine.init();
    return engine;
  }

  constructor(device, baseUrl, scene) {
    this.device = device;
    this.scene = scene;
    this.lib = new KernelLibrary(device, KERNELS, baseUrl);
    this.buffers = {};
    this.stages = [];       // the recorded step: [{ name, ops }] in order
    this.ops = null;        // (the stage being recorded)
    this.frames = 0;
  }

  // A storage buffer (also copyable both ways), initialized from `data` if given.
  buffer(name, bytes, data = null) {
    const size = Math.max(256, Math.ceil(bytes / 16) * 16);
    const b = this.device.createBuffer({ size, label: name,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (data) {
      const bytesOf = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      const padded = new Uint8Array(Math.ceil(bytesOf.length / 4) * 4);
      padded.set(bytesOf);
      this.device.queue.writeBuffer(b, 0, padded);
    }
    this.buffers[name] = b;
    return b;
  }

  async init() {
    const s = this.scene;
    const c = s.config;
    this.numBodies = s.numBodies;
    this.numSmall = s.smallMapping.length;
    this.numLarge = s.largeMapping.length;
    this.maxPairs = c.maxBroadphasePairs;
    this.pairCapacity = c.maxBroadphasePairs;   // (the C++ grows it with the counts; here the maximum)

    // the narrowphase's bodies and shapes
    this.buffer('bodies', c.maxConvexBodies * 80, s.bodies);
    this.buffer('inertias', c.maxConvexBodies * 96, s.inertias);
    this.buffer('collidables', c.maxConvexShapes * 16, s.collidables);
    this.buffer('localAabbs', c.maxConvexShapes * 32, s.localAabbs);
    this.buffer('convexPolyhedra', c.maxConvexShapes * 96, s.convexPolyhedra);
    this.buffer('vertices', s.vertices.byteLength, s.vertices);
    this.buffer('uniqueEdges', s.uniqueEdges.byteLength, s.uniqueEdges);
    this.buffer('faces', s.faces.byteLength, s.faces);
    this.buffer('indices', s.indices.byteLength, s.indices);
    // the SAP broadphase (MMP_GpuSapBroadphaseCUDA's arrays)
    this.buffer('allAabbs', s.numBodies * 32, s.allAabbs);
    this.buffer('smallAabbsMapping', this.numSmall * 4, s.smallMapping);
    this.buffer('largeAabbsMapping', this.numLarge * 4, s.largeMapping);
    this.buffer('sum', this.numSmall * 16);
    this.buffer('sum2', this.numSmall * 16);
    this.reduceBlocks = blocks(this.numSmall);
    this.buffer('variancePartials', this.reduceBlocks * 16);
    this.buffer('variancePartials2', this.reduceBlocks * 16);
    this.buffer('varianceTotal', 16);
    this.buffer('varianceTotal2', 16);
    this.buffer('bestAxis', 4);
    this.buffer('smallSortData', this.numSmall * 8);
    this.buffer('sortScratch', MMP_RADIX_BLOCK_SORT_MAX * 8);
    this.buffer('smallSortedAabbs', this.numSmall * 32);
    this.buffer('overlappingPairs', this.maxPairs * 16);
    this.buffer('pairCount', 4);     // m_pairCount: the pairs found (the kernels' atomic counter)
    this.buffer('numPairs', 4);      // m_numPairs: that count clamped to the capacity, which later stages read

    // the narrowphase (MMP_GpuNarrowPhaseCUDA, GpuSatCollisionCUDA): per pair (P, the pairs' capacity) its separating
    // axis and the clipping's scratch, the unit sphere's directions, the compound pairs (none here), and the
    // contacts (m_pBufContactOutGPU) with their count (raw, as the kernels append; clamped to the capacity)
    const P = this.pairCapacity;
    this.contactCapacity = c.maxContactCapacity;
    this.vertexFaceCapacity = 2 * 4;   // twice the largest face's vertices (a box's quads)
    this.buffer('separatingNormals', P * 16);
    this.buffer('hasSeparatingAxis', P * 4);
    this.buffer('dmins', P * 4);
    this.buffer('unitSphereDirections', UNIT_SPHERE_162.byteLength, UNIT_SPHERE_162);
    this.compoundPairCapacity = 1024;   // (the C++ reserves 1 << 20; this scene has no compound)
    this.buffer('compoundPairs', this.compoundPairCapacity * 16);
    this.buffer('numCompoundPairs', 4);
    this.buffer('childShapes', 4096);
    this.buffer('clippingFaces', P * 16);
    this.buffer('worldNormalsA1', P * 16);
    this.buffer('worldVertsA1', this.vertexFaceCapacity * P * 16);
    this.buffer('worldVertsB1', this.vertexFaceCapacity * P * 16);
    this.buffer('worldVertsB2', this.vertexFaceCapacity * P * 16);
    this.buffer('contacts', this.contactCapacity * 112);
    this.buffer('contactCountRaw', 4);
    this.buffer('contactCount', 4);
    // the contacts' determinism sort and the batching (MMP_GpuPgsContactSolverCUDA's buffers), for N contacts:
    // the capacity the narrowphase reports (its count stays on the device)
    const N = this.contactCapacity;
    const R = Math.ceil(N / 8192) * 8192;   // reserveForContacts
    this.solverN = N;
    this.buffer('contactsCopy', R * 112);           // m_pBufContactOutGPUCopy
    this.buffer('determinismKeys0', R * 8);
    this.buffer('determinismKeys1', R * 8);
    this.buffer('determinismValues0', R * 4);
    this.buffer('determinismValues1', R * 4);
    this.buffer('determinismTempKeys', N * 8);
    this.buffer('determinismTempValues', N * 4);
    this.sortTiles = Math.ceil(N / 1024);           // determinismSort.wgsl's TILE
    this.buffer('determinismHistogram', 64 * this.sortTiles);
    this.cellSortSize = Math.ceil(N / 512) * 512;   // S
    this.buffer('cellSortData', this.cellSortSize * 8);    // m_sortDataBuffer
    this.buffer('cellSortWork', this.cellSortSize * 8);
    this.buffer('cellSortHistogram', 16 * 120 * 4);
    this.numCells = 32 * 16 * 32;                   // the solver grid (setSolverGridDimensions(32, 16, 32))
    this.buffer('cellLower', (this.numCells + 1) * 4);
    this.buffer('cellUpper', (this.numCells + 1) * 4);
    this.buffer('cellCounts', this.numCells * 4);    // numConstraints
    this.buffer('cellOffsets', this.numCells * 4);
    this.buffer('cellScanWork', (Math.ceil(this.numCells / 256) + 1) * 4);
    this.buffer('contactBuffer2', R * 112);          // the batched contacts the solver reads
    this.buffer('batchScratch', R * 112);
    this.buffer('batchWork', R * 16);
    this.buffer('batchSizes', this.numCells * 4);
    // the PGS manifold solver (MMP_GpuPgsContactSolverCUDA's manifold model): the bodies' solver state and masses,
    // the constraints, the collidables' flags (MMP_COLLIDABLE_*: none here), and two sets of warm-start data (the
    // previous frame's and this frame's, alternating), each a manifold per contact slot
    this.buffer('bodyStates', c.maxConvexBodies * 64);
    this.buffer('bodyMasses', c.maxConvexBodies * 112);
    this.buffer('constraints', N * 384);
    this.buffer('collidableFlags', c.maxConvexShapes * 4);
    for (const set of [0, 1]) {
      this.buffer(`warmContacts${set}`, N * 240);
      this.buffer(`warmKeys${set}`, N * 8);
      this.buffer(`warmImpulses${set}`, N * 32);
    }
    this.buffer('numPrevWarm', 4);

    if (this.numSmall > MMP_RADIX_BLOCK_SORT_MAX)
      throw new Error(`more than ${MMP_RADIX_BLOCK_SORT_MAX} boxes: the broadphase's multi-pass sort is not wired up yet`);
    await this.recordStep();
  }

  // Records a launch: args in the CUDA kernel's order - a buffer name (or null) for a pointer, a value otherwise.
  async launch(name, grid, args, extra = [], embedded = []) {
    const compiled = await this.lib.get(name);
    const kernel = compiled.kernel;
    if (args.length !== kernel.args.length) throw new Error(`${name}: ${args.length} arguments, ${kernel.args.length} expected`);
    grid = [grid[0] ?? grid, grid[1] ?? 1, grid[2] ?? 1];
    if (typeof grid[0] !== 'number') grid[0] = grid[0][0];
    const pointers = {};
    kernel.args.forEach(([argName, type], i) => {
      if (type !== 'ptr') return;
      if (args[i] === null) { pointers[i] = null; return; }
      const b = this.buffers[args[i]];
      if (!b) throw new Error(`${name}: no buffer ${args[i]} for ${argName}`);
      pointers[i] = { buffer: b, offset: 0 };
    });
    const mask = pointerMask(kernel, (i) => pointers[i] === null);
    const params = packParams(kernel, args, mask, grid);
    const uniform = this.device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: name });
    this.device.queue.writeBuffer(uniform, 0, params);
    const entries = [{ binding: 0, resource: { buffer: uniform } }];
    let nulls = 0;
    kernel.args.forEach(([, type], i) => {
      if (type === 'ptr') entries.push({ binding: i + 1, resource: pointers[i] ? { buffer: pointers[i].buffer } : dummySlot(this.lib.dummy, nulls++) });
    });
    (kernel.extra || []).forEach((_, j) => entries.push({ binding: 100 + j, resource: { buffer: this.buffers[extra[j]] } }));
    (kernel.embedded || []).forEach((_, k) => entries.push({ binding: 200 + k,
      resource: embedded[k] ? { buffer: this.buffers[embedded[k]] } : dummySlot(this.lib.dummy, nulls++) }));
    const bindGroup = this.device.createBindGroup({ layout: compiled.bindGroupLayout, entries, label: name });
    this.ops.push({ kind: 'dispatch', name, pipeline: compiled.pipeline, bindGroup, grid });
  }

  // A new stage (choose(frame): which of its variants a frame runs).
  stage(name, choose = null) {
    this.ops = [];
    this.stages.push({ name, variants: [this.ops], choose });
  }

  // The current stage's next variant.
  variant() {
    this.ops = [];
    this.stages[this.stages.length - 1].variants.push(this.ops);
  }

  // cudaMemsetAsync(buffer, 0, bytes)
  clear(name, bytes = null) {
    this.ops.push({ kind: 'clear', buffer: this.buffers[name], size: bytes });
  }

  // ---- the step's stages, as MMP_GpuRigidBodyPipelineCUDA::stepStages runs them ---------------------------------------
  async recordStep() {
    this.stage('computeAabbs');
    await this.recordComputeAabbs();
    this.stage('computeOverlappingPairs');
    await this.recordOverlappingPairs();
    this.stage('computeContacts');
    await this.recordComputeContacts();
    this.stage('sortContactsForDeterminism');
    await this.recordSortContactsForDeterminism();
    this.stage('batchContacts');
    await this.recordBatchContacts();
    // (the manifold step in three variants: the first frame, with no previous warm starts, then frames that read
    // set 1 and write set 0 (odd) or read set 0 and write set 1 (even), as the CUDA engine keeps two graphs)
    this.stage('solveManifoldStep', (frame) => (frame === 0 ? 0 : frame % 2 === 1 ? 1 : 2));
    await this.recordSolveManifoldStep(null, 1);
    this.variant();
    await this.recordSolveManifoldStep(1, 0);
    this.variant();
    await this.recordSolveManifoldStep(0, 1);
  }

  // computeAabbs -> setupGpuAabbsFull: every body's world AABB, written into the broadphase's
  async recordComputeAabbs() {
    // MMP_cuSpeculative: the convex and sphere speculative distances (0 in this scene), no device values
    const spec = { convex: 0, sphere: 0 };
    await this.launch('initializeGpuAabbsFullKernel', blocks(this.numBodies),
      [this.numBodies, 'bodies', 'collidables', 'localAabbs', 'allAabbs', spec]);
  }

  // computeOverlappingPairs -> MMP_GpuSapBroadphaseCUDA::calculateOverlappingPairs (the device path)
  async recordOverlappingPairs() {
    const n = this.numSmall;
    // computeBestAxis: the axis of the largest variance of the small AABBs' centres
    await this.launch('prepareSumVarianceKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'sum', 'sum2', n]);
    await this.launch('reduceVarianceSumsStage1Kernel', this.reduceBlocks, ['sum', 'sum2', n, 'variancePartials', 'variancePartials2']);
    // (the C++ reduces the partials in place; WebGPU binds no buffer twice for writing in a launch, so the totals
    // go to buffers of their own)
    await this.launch('reduceVarianceSumsStage1Kernel', 1,
      ['variancePartials', 'variancePartials2', this.reduceBlocks, 'varianceTotal', 'varianceTotal2']);
    await this.launch('selectBestVarianceAxisKernelImpl', 1, ['varianceTotal', 'varianceTotal2', n, 'bestAxis']);
    // the small AABBs sorted by their minimum along it
    await this.launch('flipFloatKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'smallSortData', n, 0, 'bestAxis']);
    await this.launch('blockSortDataKernel', 1, ['smallSortData', n, null, 32, 0x7fffffff], ['sortScratch']);
    await this.launch('scatterKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'smallSortData', 'smallSortedAabbs', n]);
    // the pairs: the large AABBs (the floor) against every small one, then the sweep
    this.clear('pairCount');
    await this.launch('computePairsKernelTwoArraysImpl', [1, blocks(n)],
      ['allAabbs', 'largeAabbsMapping', 'smallAabbsMapping', 'overlappingPairs', 'pairCount', this.numLarge, n, 0,
        this.maxPairs, 'bestAxis', null]);
    await this.launch('computePairsKernelLocalSharedMemoryImpl', blocks(n),
      ['smallSortedAabbs', 'overlappingPairs', 'pairCount', n, 0, this.maxPairs, 'bestAxis', null]);
    // setPairs: the count clamped to the capacity; computeOverlappingPairs: each pair's cached contact unused
    await this.launch('clampCountKernel', 1, ['pairCount', this.pairCapacity, 'numPairs', false]);
    await this.launch('clearOverlappingPairsKernelImpl', blocks(this.pairCapacity),
      ['overlappingPairs', this.pairCapacity, 'numPairs']);
  }

  // computeContacts -> MMP_GpuNarrowPhaseCUDA::computeContacts -> GpuSatCollisionCUDA's
  // computeConvexConvexContactsGPUSAT for convex hulls: the separating axis of each pair (MPR, the faces' and vertices',
  // the edges'), the faces to clip, the clipping, and the contacts reduced to at most four a pair
  async recordComputeContacts() {
    const P = this.pairCapacity, room = this.contactCapacity, vf = this.vertexFaceCapacity, gP = 'numPairs';
    const hull = ['overlappingPairs', 'bodies', 'collidables', 'convexPolyhedra', 'vertices', 'uniqueEdges', 'faces', 'indices'];
    const spec = { convex: 0, sphere: 0, maxSpeculativePairs: 0 };
    this.clear('contactCountRaw');
    await this.launch('primitiveContactsKernelImpl', blocks(P),
      [...hull, 'contacts', 'contactCountRaw', P, room, gP, spec, null]);
    this.clear('numCompoundPairs');
    await this.launch('mprPenetrationKernelImpl', blocks(P),
      ['overlappingPairs', 'bodies', 'collidables', 'convexPolyhedra', 'vertices', 'separatingNormals',
        'hasSeparatingAxis', 'contacts', 'contactCountRaw', room, P, gP]);
    await this.launch('findSeparatingAxisVertexFaceKernelImpl', blocks(P),
      [...hull, 'allAabbs', 'separatingNormals', 'hasSeparatingAxis', 'dmins', P, gP, spec]);
    await this.launch('findSeparatingAxisEdgeEdgeKernelImpl', blocks(P),
      [...hull, 'allAabbs', 'separatingNormals', 'hasSeparatingAxis', 'dmins', 'unitSphereDirections', 162, P, gP, spec]);
    await this.launch('findSeparatingAxisUnitSphereKernelImpl', blocks(P),
      ['overlappingPairs', 'bodies', 'collidables', 'convexPolyhedra', 'vertices', 'unitSphereDirections',
        'separatingNormals', 'hasSeparatingAxis', 'dmins', 162, P, gP, spec]);
    await this.launch('findCompoundPairsKernelImpl', blocks(P),
      [...hull, 'localAabbs', 'childShapes', 'compoundPairs', 'numCompoundPairs', null, null, null, P,
        this.compoundPairCapacity, gP, 2, spec]);
    await this.launch('findClippingFacesKernelImpl', blocks(P),
      [...hull, 'separatingNormals', 'hasSeparatingAxis', 'clippingFaces', 'worldVertsA1', 'worldNormalsA1',
        'worldVertsB1', vf, P, gP]);
    await this.launch('clipFacesAndFindContactsKernelImpl', blocks(P),
      ['separatingNormals', 'hasSeparatingAxis', 'clippingFaces', 'worldVertsA1', 'worldNormalsA1', 'worldVertsB1',
        'worldVertsB2', vf, P, 0, gP]);
    await this.launch('newContactReductionKernelImpl', blocks(P),
      ['overlappingPairs', 'bodies', 'separatingNormals', 'hasSeparatingAxis', 'contacts', 'clippingFaces',
        'worldVertsB2', 'contactCountRaw', vf, room, P, gP]);
    // the count the later stages read, clamped to the capacity
    await this.launch('clampCountKernel', 1, ['contactCountRaw', room, 'contactCount', false]);
  }

  contactCountBuffer() { return this.buffers.contactCount; }

  // MMP_GpuRigidBodyPipelineCUDA::sortContactsForDeterminism -> MMP_cuda::DeterminismSortCub and ReorderContacts:
  // the contacts in an order that does not depend on the order the narrowphase's threads appended them in (by
  // their bodies), with CUB's 64-bit radix sort replaced by determinismSort*Kernel (the same stable result)
  async recordSortContactsForDeterminism() {
    const N = this.solverN, count = 'contactCount';
    await this.launch('copyConstraintKernelImpl', blocks(N), ['contacts', 'contactsCopy', [N, 0, 0, 0], count]);
    let bodyBits = 1;
    while ((1 << bodyBits) < 2 * this.numBodies) bodyBits++;
    await this.launch('determinismKeysKernel', blocks(N, 256),
      ['contactsCopy', 'determinismKeys0', 'determinismValues0', null, N, this.numBodies, bodyBits, 0, count]);
    // cub::DeviceRadixSort::SortPairs(keys[0] -> keys[1], values[0] -> values[1], bits [0, 2 * bodyBits))
    const endBit = 2 * bodyBits, passes = Math.ceil(endBit / 4);
    let inK = 'determinismKeys0', inV = 'determinismValues0';
    for (let p = 0; p < passes; p++) {
      const last = p === passes - 1, pad = last && p > 0;
      const toOut = (passes - 1 - p) % 2 === 0;
      const outK = toOut ? 'determinismKeys1' : 'determinismTempKeys', outV = toOut ? 'determinismValues1' : 'determinismTempValues';
      await this.launch('determinismSortCountKernel', this.sortTiles, [inK, 'determinismHistogram', N, 4 * p, endBit, count]);
      await this.launch('determinismSortScanKernel', 1, ['determinismHistogram', N]);
      await this.launch('determinismSortScatterKernel', this.sortTiles, [inK, inV, 'determinismHistogram', outK, outV,
        pad ? 'determinismKeys0' : null, pad ? 'determinismValues0' : null, N, 4 * p, endBit, last ? 1 : 0, count]);
      inK = outK; inV = outV;
    }
    await this.launch('reorderContactsKernel', blocks(N, 256), ['contactsCopy', 'contacts', 'determinismValues1', N, count]);
  }

  // MMP_GpuRigidBodyPipelineCUDA::batchContacts (the manifold solver: its slots stamped first), the parallel
  // batching: the contacts sorted into the solver grid's cells, and each cell's contacts into batches that share no
  // dynamic body
  async recordBatchContacts() {
    const N = this.solverN, S = this.cellSortSize, count = 'contactCount', cells = this.numCells;
    await this.launch('stampSlotsKernel', blocks(N), [N, 'contacts', count]);
    // (scale: 1 / the batch cell size, 6 by default; the grid 32 x 16 x 32; the static body 0)
    await this.launch('setSortDataKernelImpl', S / 64,
      ['contacts', 'bodies', 'cellSortData', N, Math.fround(1 / 6), [32, 16, 32, 0], 0, count, null, 0]);
    if (S <= MMP_RADIX_BLOCK_SORT_MAX) {
      await this.launch('blockSortDataKernel', 1, ['cellSortData', S, count, 16, 0x7fffffff], ['sortScratch']);
    } else {
      await this.launch('padSortDataKernel', 1, ['cellSortData', count, S]);
      let src = 'cellSortData', dst = 'cellSortWork';
      for (let startBit = 0; startBit < 16; startBit += 4) {
        const cb = [S, 120, startBit, 0];
        await this.launch('streamCountSortDataKernel', 120, [src, 'cellSortHistogram', cb, count, -1]);
        await this.launch('prefixScanKernel', 1, ['cellSortHistogram', cb, null, -1]);
        await this.launch('sortAndScatterSortDataKernel', 120, [src, 'cellSortHistogram', dst, cb, count, -1]);
        [src, dst] = [dst, src];
      }
    }
    // each cell's first and last contact, and their count
    await this.launch('fillUnsignedIntKernel', blocks(cells), ['cellLower', cells, 0, 0]);
    await this.launch('fillUnsignedIntKernel', blocks(cells), ['cellUpper', cells, 0, 0]);
    await this.launch('searchSortDataLowerKernel', blocks(N), ['cellSortData', 'cellLower', N, cells, count]);
    await this.launch('searchSortDataUpperKernel', blocks(N), ['cellSortData', 'cellUpper', N, cells, count]);
    await this.launch('subtractKernel', blocks(cells), ['cellUpper', 'cellLower', 'cellCounts', N, cells]);
    // MMP_PrefixScanCUDA::execute: the cells' offsets
    const scanBlocks = Math.ceil(cells / 256);
    let pow2 = 1;
    while (pow2 < scanBlocks) pow2 <<= 1;
    const scb = [cells, scanBlocks, pow2, 0];
    await this.launch('localScanKernel', scanBlocks, ['cellOffsets', 'cellCounts', 'cellScanWork', scb]);
    await this.launch('topLevelScanKernel', 1, ['cellScanWork', scb]);
    if (scanBlocks > 1) await this.launch('addOffsetKernel', scanBlocks - 1, ['cellOffsets', 'cellScanWork', scb]);
    // the contacts in their cells' order, then each cell's batches
    await this.launch('reorderContactKernelImpl', blocks(N), ['contacts', 'contactBuffer2', 'cellSortData', [N, 0, 0, 0], count]);
    await this.launch('copyConstraintKernelImpl', blocks(N), ['contactBuffer2', 'contacts', [N, 0, 0, 0], count]);
    await this.launch('createBatchesFastImpl', cells,
      ['contactBuffer2', 'batchScratch', 'batchWork', 'cellCounts', 'cellOffsets', 'batchSizes', 0, 0]);
  }

  // The PGS solver's parameters (MMP_cuda::pgsmanifold::Params) for a step of dt with 4 sub-steps, as
  // MMP_GpuPgsContactSolverCUDA computes them for the box scene's options (soft contacts, linear slop 0.005, warm
  // start tolerance 0.05), in float arithmetic; collidableFlags: whether that pointer is set.
  pgsParams(dt) {
    const f = Math.fround;
    dt = f(dt);
    const substeps = 4;
    const h = f(dt / substeps), invDt = f(1 / dt), invH = f(substeps * invDt);
    // Box2D's b2MakeSoft(hertz, zeta, h)
    const makeSoft = (hz, zeta) => {
      const omega = f(f(2 * f(3.14159265359)) * hz);
      const a1 = f(f(2 * zeta) + f(h * omega));
      const a2 = f(f(h * omega) * a1);
      const a3 = f(1 / f(1 + a2));
      return { biasRate: f(omega / a1), massScale: f(a2 * a3), impulseScale: a3, pad: 0 };
    };
    const contactHertz = Math.min(30, f(0.125 * invH));
    const soft = (prefix, s) => Object.fromEntries(Object.entries(s).map(([k, v]) => [`${prefix}_${k}`, v]));
    const cos2 = (deg) => f(Math.cos(deg * Math.PI / 180) ** 2);
    return {
      h, invH, dt, invDt,
      ...soft('contactSoftness', makeSoft(contactHertz, 10)),
      ...soft('staticSoftness', makeSoft(f(2 * contactHertz), 5)),
      contactSpeed: 3, maxLinearSpeed: 400, maxAngularSpeed: f(f(0.25 * f(Math.PI)) * invDt),
      linearDamping: 0, angularDamping: 0, restitutionThreshold: 1, warmStartScale: 1,
      warmStartTolerance2: f(f(0.05) * f(0.05)), speculativeDistance: f(4 * f(0.005)),
      enableGyroscopic: 1, deferNormalImpulseAccumulation: 0, pushPassFriction: 0, twistFriction: 1,
      robotContactErp: 0, staticContactErp: 0, restOffset: 0,
      recycleDistance: f(10 * f(0.005)), recycleAngularDistance: cos2(5), recycleDistanceMulti: f(0.005),
      recycleAngularDistanceMulti: cos2(1.5),
      persistentContacts: 0, splitPush: 0, frictionAnchors: 0, anchorMaxSlip: f(0.02), anchorMaxTwist: 0.25,
      pushVelocities: null, collidableFlags: 'collidableFlags', gravity: [0, f(-9.8), 0, 0],
    };
  }

  // MMP_GpuRigidBodyPipelineCUDA::solveManifoldStep -> MMP_cuda::pgsmanifold's stepManifold: the bodies prepared,
  // the contacts' constraints prepared (warm-started from the previous frame's set `prev`, null in the first frame,
  // into set `next`), per sub-step the velocities integrated, the warm start, push and relax passes over the 8
  // colours of cells, and the positions integrated; then the impulses stored for the next frame, and the bodies.
  async recordSolveManifoldStep(prev, next) {
    const N = this.solverN, nb = this.numBodies, count = 'contactCount';
    const p = this.pgsParams(1 / 60);
    const emb = [null, 'collidableFlags'];   // (Params' pointers: pushVelocities, collidableFlags)
    await this.launch('prepareBodiesKernel', blocks(nb),
      [nb, 'bodies', 'inertias', 'bodyStates', 'bodyMasses', 'localAabbs', null, null]);
    const has = prev !== null;
    await this.launch('prepareContactsKernel', blocks(N),
      [N, 'contactBuffer2', 'bodies', 'bodyStates', 'bodyMasses', 'constraints',
        has ? `warmContacts${prev}` : null, has ? `warmKeys${prev}` : null, null, has ? `warmImpulses${prev}` : null,
        has ? N : 0, `warmContacts${next}`, `warmKeys${next}`, 1, p, count, has ? 'numPrevWarm' : null], [], emb);
    const solve = ['bodyMasses', 'bodyStates', 'constraints', 'cellCounts', 'cellOffsets', 'batchSizes'];
    const grid = [32, 16, 32, 0], groups = this.numCells / 8;
    for (let k = 0; k < 4; k++) {
      await this.launch('integrateVelocitiesKernel', blocks(nb), [nb, 'bodies', 'bodyMasses', 'bodyStates', p, null, null], [], emb);
      for (const pass of ['PASS_WARM_START', 'PASS_PUSH']) {
        for (let colour = 0; colour < 8; colour++)
          await this.launch(`solvePassKernel<${pass}>`, groups, [...solve, colour, grid, p], [], emb);
      }
      await this.launch('integratePositionsKernel', blocks(nb), [nb, 'bodyMasses', 'bodyStates', p, null, null], [], emb);
      for (let colour = 0; colour < 8; colour++)
        await this.launch('solvePassKernel<PASS_RELAX>', groups, [...solve, colour, grid, p], [], emb);
    }
    await this.launch('storeImpulsesKernel', blocks(N),
      [N, 'constraints', 'contactBuffer2', `warmImpulses${next}`, null, 1, count, null, 'bodyStates', null,
        f32(0.02), 0.25]);
    this.copy('contactCount', 'numPrevWarm', 4);   // the count the next frame's warm starts look up
    await this.launch('finalizeBodiesKernel', blocks(nb), [nb, 'bodies', 'bodyStates', null, null]);
  }

  // cudaMemcpyAsync(dst, src, bytes, device to device)
  copy(src, dst, bytes) {
    this.ops.push({ kind: 'copy', src: this.buffers[src], dst: this.buffers[dst], size: bytes });
  }

  // Encodes the recorded step (or only the named stages) `frames` times into one command buffer.
  encodeSteps(encoder, frames = 1, only = null) {
    for (let f = 0; f < frames; f++) {
      const frame = this.frames + f;
      const ops = this.stages.filter(st => !only || only.includes(st.name))
        .flatMap(st => st.variants[st.choose ? st.choose(frame) : 0]);
      let pass = null;
      for (const op of ops) {
        if (op.kind === 'dispatch') {
          if (!pass) pass = encoder.beginComputePass();
          pass.setPipeline(op.pipeline);
          pass.setBindGroup(0, op.bindGroup);
          pass.dispatchWorkgroups(op.grid[0], op.grid[1], op.grid[2]);
        } else {
          if (pass) { pass.end(); pass = null; }
          if (op.kind === 'clear') encoder.clearBuffer(op.buffer, 0, op.size ?? undefined);
          else if (op.kind === 'copy') encoder.copyBufferToBuffer(op.src, 0, op.dst, 0, op.size);
        }
      }
      if (pass) pass.end();
    }
  }

  step(frames = 1, only = null) {
    const encoder = this.device.createCommandEncoder();
    this.encodeSteps(encoder, frames, only);
    this.device.queue.submit([encoder.finish()]);
    this.frames += frames;
  }

  // A buffer's bytes (for tests and the renderer).
  async read(name, bytes = null) {
    const src = this.buffers[name];
    const size = bytes ? Math.ceil(bytes / 4) * 4 : src.size;
    const rb = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(src, 0, rb, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Uint8Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    return out;
  }

  write(name, data, offset = 0) {
    this.device.queue.writeBuffer(this.buffers[name], offset, data);
  }
}
