// MMP_SolverSetup2CUDA.cu: determinismKeysKernel - DeterminismSortCub's keys: (childA, childB) as unsigned, or the
// bodies' keys; values, the contacts' indices (in the order of an earlier sort, order, if given). Past the count:
// keys of all ones (they sort last) and values i. A 64-bit key (unsigned long long) is a vec2<u32>: x the low word,
// y the high word.

// A body field's key, mapped from its unsigned order into [0, 2 numBodies): a dynamic body's index i to i, a static
// body's -i (above every index as unsigned, larger for smaller i) to 2 numBodies - i.
fn determinismBodyKey(field: i32, numBodies: i32) -> u32 {
  if (field >= 0) {
    return u32(field);
  }
  return u32(2 * numBodies + field);
}

// (unsigned long long)v << s, for s in [0, 64), as (low, high)
fn shiftLeft64(v: u32, s: u32) -> vec2<u32> {
  if (s == 0u) {
    return vec2<u32>(v, 0u);
  }
  if (s < 32u) {
    return vec2<u32>(v << s, v >> (32u - s));
  }
  return vec2<u32>(0u, v << (s - 32u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.n) {
    return;
  }
  var count = P.n;
  if (notNull(8u)) {
    count = gCount[0];
  }
  if (i >= count) {
    keys[i] = vec2<u32>(0xffffffffu, 0xffffffffu);   // ~0ull
    values[i] = i;
    return;
  }
  var index = i;
  if (notNull(3u)) {
    index = order[i];
  }
  // ((unsigned long long)(unsigned)childA << 32) | (unsigned)childB, or
  // ((unsigned long long)bodyKey(bodyA) << bodyBits) | bodyKey(bodyB)
  if (P.children != 0) {
    keys[i] = vec2<u32>(u32(contacts[index].childIndexB), u32(contacts[index].childIndexA));
  } else {
    let a = shiftLeft64(determinismBodyKey(contacts[index].bodyAPtrAndSignBit, P.numBodies), u32(P.bodyBits));
    keys[i] = vec2<u32>(a.x | determinismBodyKey(contacts[index].bodyBPtrAndSignBit, P.numBodies), a.y);
  }
  values[i] = index;
}
