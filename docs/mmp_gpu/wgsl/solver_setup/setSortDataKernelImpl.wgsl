// MMP_SolverSetup2CUDA.cu: setSortDataKernelImpl - each contact's key, the solver cell (USE_SPATIAL_BATCHING) of
// its dynamic body (bodyA's, or bodyB's when bodyA is static), or with bodyGroups its independent group; the value,
// the contact's index. Past the count (the grid covers the sort's size), the key 0xffffffff (the value stays).

// MMP_IndependentGroupsCUDA.cuh: MMP_independentConstraintGroup (the groups are bodyGroups; its __assertfail on a
// constraint that crosses groups has no WGSL counterpart)
fn independentConstraintGroup(a: i32, b: i32, staticA: bool, staticB: bool, count: i32) -> i32 {
  var ga = -1;
  if (!staticA) {
    ga = bodyGroups[a];
  }
  var gb = -1;
  if (!staticB) {
    gb = bodyGroups[b];
  }
  if (staticA) {
    if (staticB) {
      return 0;
    }
    return gb;
  }
  return ga;
}

// shared/MMP_SolverGrid.h: MMP_cuSolverGridCoordinates, MMP_cuSolverGridCell
fn solverGridCell(p: vec4<f32>, scale: f32, split: vec4<i32>) -> vec4<i32> {
  var cell = vec4<i32>(i32(floor(p.x * scale)), i32(floor(p.y * scale)), i32(floor(p.z * scale)), 0);
  cell.x &= split.x - 1;
  cell.y &= split.y - 1;
  cell.z &= split.z - 1;
  cell.w = cell.x + cell.y * split.x + cell.z * split.x * split.y;
  return cell;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Launch grids are sized from a reserved capacity so they stay fixed across steps, and the real count is read
  // from device memory here.
  var nContacts = P.nContacts;
  if (notNull(7u)) {
    nContacts = gCount[0];
  }
  let gIdx = i32(gid.x);
  if (gIdx < nContacts) {
    let aPtrAndSignBit = gContact[gIdx].bodyAPtrAndSignBit;
    let bPtrAndSignBit = gContact[gIdx].bodyBPtrAndSignBit;

    let aIdx = abs(aPtrAndSignBit);
    let bIdx = abs(bPtrAndSignBit);

    let aStatic = (aPtrAndSignBit < 0) || (aPtrAndSignBit == P.staticIdx);
    let bStatic = (bPtrAndSignBit < 0) || (bPtrAndSignBit == P.staticIdx);
    if (notNull(8u)) {
      gSortDataOut[gIdx] = vec2<i32>(independentConstraintGroup(aIdx, bIdx, aStatic, bStatic, P.numGroups), gIdx);
      return;
    }

    // USE_SPATIAL_BATCHING
    var idx = aIdx;
    if (aStatic) {
      idx = bIdx;
    }
    let p = gBodies[idx].pos;
    let newIndex = solverGridCell(p, P.scale, P.nSplit).w;

    gSortDataOut[gIdx].x = newIndex;
    gSortDataOut[gIdx].y = gIdx;
  } else {
    gSortDataOut[gIdx].x = -1;   // 0xffffffff
  }
}
