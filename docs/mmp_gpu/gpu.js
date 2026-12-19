// The WebGPU side of the Metamorphysics port: the device, and the kernels as the CUDA engine launches them.
//
// A kernel is defined once, in kernels.js, by its CUDA arguments in order (kernel.args): a pointer argument becomes a
// storage buffer at @binding(index + 1), every other argument a field of the uniform `P` at @binding(0), laid out as
// the C++ compiler lays out the arguments one after the other (so a capture's argument bytes are the uniform's bytes).
// After them P has ptrMask (bit i: pointer argument i is not null; a null one is bound to a dummy buffer) and the
// launch's grid (gridX, gridY, gridZ, as CUDA's gridDim). Buffers a WGSL kernel needs beyond CUDA's arguments
// (kernel.extra, such as a sort's scratch) follow at @binding(100 + j), and a pointer held in a value argument (a
// struct passed by value, kernel.embedded: [argIndex, byte offset in it, name, element type]) at @binding(200 + k);
// its 8 bytes stay in P too (name_lo, name_hi: both 0 when it is null). This file writes those declarations and puts
// them before the kernel's WGSL file (wgsl/<file>), whose `#include "x.wgsl"` lines it replaces by those files.

export async function createDevice() {
  if (!navigator.gpu) throw new Error('This browser has no WebGPU (navigator.gpu).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter.');
  const want = ['maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
    'maxComputeWorkgroupSizeX', 'maxStorageBufferBindingSize', 'maxBufferSize'];
  const requiredLimits = {};
  for (const k of want) requiredLimits[k] = adapter.limits[k];
  const device = await adapter.requestDevice({ requiredLimits });
  device.lost.then((info) => console.error('WebGPU device lost:', info.message));
  return { adapter, device };
}

// C sizes and alignments of the argument types; a struct type is { size, align, fields: [[name, type], ...] }
const SCALARS = {
  i32: { size: 4, align: 4, wgsl: 'i32' },
  u32: { size: 4, align: 4, wgsl: 'u32' },
  f32: { size: 4, align: 4, wgsl: 'f32' },
  bool: { size: 1, align: 1, wgsl: null },        // (a C++ bool argument: read as (byte) in P via its own u32 below)
  int4: { size: 16, align: 16, wgsl: 'vec4<i32>' },
  uint4: { size: 16, align: 16, wgsl: 'vec4<u32>' },
  float4: { size: 16, align: 16, wgsl: 'vec4<f32>' },
  int2: { size: 8, align: 4, wgsl: null },        // (as two i32: name_x, name_y)
  ptr64: { size: 8, align: 8, wgsl: null },       // (a pointer inside a struct: name_lo, name_hi)
  empty: { size: 1, align: 1, wgsl: null },       // (an empty struct: nothing to read)
};

export const STRUCTS = {};   // filled by kernels.js

const alignUp = (x, a) => Math.ceil(x / a) * a;
export const DUMMY_SLOT = 4096;
// The binding of the k-th null pointer of a launch.
export const dummySlot = (dummy, k) => ({ buffer: dummy, offset: k * DUMMY_SLOT, size: DUMMY_SLOT });

function typeInfo(type) {
  if (SCALARS[type]) return SCALARS[type];
  const s = STRUCTS[type];
  if (!s) throw new Error(`unknown argument type ${type}`);
  return s;
}

// The fields of P (name, WGSL type, byte offset) for a kernel's non-pointer arguments, laid out as C does.
function paramLayout(kernel) {
  const fields = [];
  let off = 0;
  const addScalar = (name, type, at) => {
    const t = SCALARS[type];
    if (type === 'int2') { fields.push([name + '_x', 'i32', at], [name + '_y', 'i32', at + 4]); return; }
    if (type === 'ptr64') { fields.push([name + '_lo', 'u32', at], [name + '_hi', 'u32', at + 4]); return; }
    if (type === 'empty') return;
    if (type === 'bool') { fields.push([name, 'u32', at, 'bool']); return; }   // (the low byte; see packParams)
    fields.push([name, t.wgsl, at]);
  };
  const args = [];
  kernel.args.forEach(([name, type], i) => {
    if (type === 'ptr') { args.push(null); return; }
    const t = typeInfo(type);
    off = alignUp(off, Math.min(t.align, 16));
    args.push({ index: i, offset: off, size: t.size, align: t.align });
    if (SCALARS[type]) addScalar(name, type, off);
    else {
      let inner = 0;
      for (const [fname, ftype] of t.fields) {
        const ft = SCALARS[ftype];
        inner = alignUp(inner, ft.align);
        addScalar(`${name}_${fname}`, ftype, off + inner);
        inner += ft.size;
      }
    }
    off += t.size;
  });
  off = alignUp(off, 4);
  const tail = off;
  fields.push(['ptrMask', 'u32', off], ['gridX', 'u32', off + 4], ['gridY', 'u32', off + 8], ['gridZ', 'u32', off + 12]);
  return { fields, args, tail, size: alignUp(off + 16, 16) };
}

// The WGSL declarations of a kernel's P and buffers.
function declarations(kernel) {
  const layout = paramLayout(kernel);
  // (fields in offset order, with padding where C leaves a gap; a bool sits in a byte that a u32 field covers)
  const sorted = [...layout.fields].sort((a, b) => a[2] - b[2]);
  let off = 0, pad = 0;
  const lines = ['struct Params {'];
  const boolNotes = [];
  for (const [name, wgsl, at, note] of sorted) {
    if (note === 'bool') {
      // a bool shares its 4-byte word with what follows it only if C put something in the same word; keep a u32
      // covering the aligned word, and read the byte from it
      const word = Math.floor(at / 4) * 4;
      if (word < off) { boolNotes.push([name, word, at - word, true]); continue; }
      while (off < word) { lines.push(`  _pad${pad++}: u32,`); off += 4; }
      lines.push(`  ${name}_word: u32,`); off += 4;
      boolNotes.push([name, word, at - word, false]);
      continue;
    }
    const size = wgsl.startsWith('vec4') ? 16 : 4;
    const align = size;
    while (off < at) {
      if (alignUp(off, align) === at && off % 4 === 0 && (at - off) % 4 === 0) { lines.push(`  _pad${pad++}: u32,`); off += 4; }
      else { lines.push(`  _pad${pad++}: u32,`); off += 4; }
    }
    if (off !== at) throw new Error(`${kernel.name}: P.${name} at ${at}, not ${off}`);
    lines.push(`  ${name}: ${wgsl},`);
    off += size;
  }
  while (off < layout.size) { lines.push(`  _pad${pad++}: u32,`); off += 4; }
  lines.push('}');
  lines.push('@group(0) @binding(0) var<uniform> P: Params;');
  kernel.args.forEach(([name, type, elem], i) => {
    if (type !== 'ptr') return;
    lines.push(`@group(0) @binding(${i + 1}) var<storage, read_write> ${name}: array<${elem}>;`);
  });
  (kernel.extra || []).forEach(([name, elem], j) => {
    lines.push(`@group(0) @binding(${100 + j}) var<storage, read_write> ${name}: array<${elem}>;`);
  });
  (kernel.embedded || []).forEach(([, , name, elem], k) => {
    lines.push(`@group(0) @binding(${200 + k}) var<storage, read_write> ${name}: array<${elem}>;`);
  });
  // a pointer argument's null test, as CUDA's `if (p)`
  lines.push('fn notNull(arg: u32) -> bool { return (P.ptrMask & (1u << arg)) != 0u; }');
  for (const [name, word, byte] of boolNotes) {
    const wordName = sorted.find(f => f[2] === word && f[3] !== 'bool')?.[0] ?? `${name}_word`;
    lines.push(`fn ${name}() -> bool { return ((P.${wordName} >> ${byte * 8}u) & 0xffu) != 0u; }`);
  }
  return lines.join('\n') + '\n';
}

// The uniform's bytes from a capture's arguments (launch.json's args, with each value's bytes as hex).
export function packParamsFromCapture(kernel, captured, ptrMask, grid) {
  const layout = paramLayout(kernel);
  const bytes = new Uint8Array(layout.size);
  layout.args.forEach((a, i) => {
    const c = captured[i];
    if (!a) { if (!c.pointer) throw new Error(`${kernel.name}: argument ${i} is not a pointer in the capture`); return; }
    if (c.pointer) throw new Error(`${kernel.name}: argument ${i} is a pointer in the capture`);
    if (c.size !== a.size || c.align !== a.align)
      throw new Error(`${kernel.name}: argument ${i} (${kernel.args[i][0]}) is ${c.size} bytes aligned ${c.align} in the capture, ${a.size}/${a.align} here`);
    for (let b = 0; b < c.size; b++) bytes[a.offset + b] = parseInt(c.bytes.substr(2 * b, 2), 16);
  });
  new Uint32Array(bytes.buffer, layout.tail, 4).set([ptrMask, grid[0], grid[1], grid[2]]);
  return bytes;
}

// The uniform's bytes from values: a number for a scalar, an array for int4/float4/int2, an object of fields for a
// struct (missing fields 0), nothing for pointers.
export function packParams(kernel, values, ptrMask, grid) {
  const layout = paramLayout(kernel);
  const buf = new ArrayBuffer(layout.size);
  const dv = new DataView(buf);
  const put = (type, at, v) => {
    v = v ?? 0;
    switch (type) {
      case 'i32': dv.setInt32(at, v, true); break;
      case 'u32': dv.setUint32(at, v >>> 0, true); break;
      case 'f32': dv.setFloat32(at, v, true); break;
      case 'bool': dv.setUint8(at, v ? 1 : 0); break;
      case 'int4': for (let k = 0; k < 4; k++) dv.setInt32(at + 4 * k, (v[k] ?? 0), true); break;
      case 'uint4': for (let k = 0; k < 4; k++) dv.setUint32(at + 4 * k, (v[k] ?? 0) >>> 0, true); break;
      case 'float4': for (let k = 0; k < 4; k++) dv.setFloat32(at + 4 * k, (v[k] ?? 0), true); break;
      case 'int2': dv.setInt32(at, v[0] ?? 0, true); dv.setInt32(at + 4, v[1] ?? 0, true); break;
      case 'ptr64': if (v) dv.setUint32(at, 1, true); break;   // (a pointer: only whether it is null)
      case 'empty': break;
      default: throw new Error(type);
    }
  };
  layout.args.forEach((a, i) => {
    if (!a) return;
    const [, type] = kernel.args[i];
    if (SCALARS[type]) put(type, a.offset, values[i]);
    else {
      let inner = 0;
      for (const [fname, ftype] of STRUCTS[type].fields) {
        const ft = SCALARS[ftype];
        inner = alignUp(inner, ft.align);
        put(ftype, a.offset + inner, values[i]?.[fname]);
        inner += ft.size;
      }
    }
  });
  new Uint32Array(buf, layout.tail, 4).set([ptrMask, grid[0], grid[1], grid[2]]);
  return new Uint8Array(buf);
}

// Compiles kernels on first use.
export class KernelLibrary {
  constructor(device, kernels, baseUrl) {
    this.device = device;
    this.kernels = kernels;
    this.baseUrl = baseUrl;
    this.files = new Map();
    this.compiled = new Map();
    // (each null pointer of a launch gets its own 4096-byte slice: WebGPU rejects writable bindings that overlap)
    this.dummy = device.createBuffer({ size: DUMMY_SLOT * 32, usage: GPUBufferUsage.STORAGE });
  }
  async source(file, seen = new Set()) {
    if (seen.has(file)) return '';
    seen.add(file);
    if (!this.files.has(file)) {
      const r = await fetch(new URL(`wgsl/${file}`, this.baseUrl), { cache: 'no-store' });
      if (!r.ok) throw new Error(`${file}: ${r.status}`);
      this.files.set(file, await r.text());
    }
    const text = this.files.get(file);
    const parts = [];
    for (const line of text.split('\n')) {
      const m = line.match(/^#include\s+"(.+)"\s*$/);
      parts.push(m ? await this.source(m[1], seen) : line);
    }
    return parts.join('\n');
  }
  async get(name) {
    if (this.compiled.has(name)) return this.compiled.get(name);
    const kernel = this.kernels[name];
    if (!kernel) throw new Error(`no WebGPU kernel ${name}`);
    kernel.name = name;
    const code = declarations(kernel) + await this.source('common.wgsl') + '\n' + await this.source(kernel.file, new Set(['common.wgsl']));
    const module = this.device.createShaderModule({ code, label: name });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(m => m.type === 'error');
    if (errors.length) {
      const lines = code.split('\n');
      throw new Error(`${name}: ` + errors.map(m => `${m.message} (line ${m.lineNum}: ${lines[m.lineNum - 1]?.trim()})`).join('\n'));
    }
    const entries = [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }];
    kernel.args.forEach(([, type], i) => {
      if (type === 'ptr') entries.push({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });
    });
    (kernel.extra || []).forEach((_, j) => entries.push({ binding: 100 + j, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }));
    (kernel.embedded || []).forEach((_, k) => entries.push({ binding: 200 + k, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }));
    const bindGroupLayout = this.device.createBindGroupLayout({ entries, label: name });
    const pipeline = await this.device.createComputePipelineAsync({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      compute: { module, entryPoint: 'main' }, label: name,
    });
    const compiled = { kernel, pipeline, bindGroupLayout, code };
    this.compiled.set(name, compiled);
    return compiled;
  }
  // Records one launch into a compute pass: pointers[i] is { buffer, offset } or null for each pointer argument
  // (by argument index), extras[j] the extra buffers, embedded[k] ({ buffer, offset } or null) the pointers in
  // value arguments, params the uniform's bytes.
  launch(pass, compiled, grid, pointers, extras, params, embedded = []) {
    const { kernel } = compiled;
    const uniform = this.device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(uniform, 0, params);
    const entries = [{ binding: 0, resource: { buffer: uniform } }];
    let nulls = 0;
    const nullSlice = () => dummySlot(this.dummy, nulls++ % 32);
    kernel.args.forEach(([, type], i) => {
      if (type !== 'ptr') return;
      const p = pointers[i];
      entries.push({ binding: i + 1, resource: p ? { buffer: p.buffer, offset: p.offset || 0 } : nullSlice() });
    });
    (kernel.extra || []).forEach((_, j) => entries.push({ binding: 100 + j, resource: { buffer: extras[j] } }));
    (kernel.embedded || []).forEach((_, k) => {
      const p = embedded[k];
      entries.push({ binding: 200 + k, resource: p ? { buffer: p.buffer, offset: p.offset || 0 } : nullSlice() });
    });
    const bindGroup = this.device.createBindGroup({ layout: compiled.bindGroupLayout, entries });
    pass.setPipeline(compiled.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(grid[0], grid[1] || 1, grid[2] || 1);
    return uniform;
  }
}

export function pointerMask(kernel, isNull) {
  let mask = 0;
  kernel.args.forEach(([, type], i) => { if (type === 'ptr' && !isNull(i)) mask |= 1 << i; });
  return mask >>> 0;
}
