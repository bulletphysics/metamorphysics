// MMP_BatchingKernelsFastCUDA.cu: createBatchesFastImpl - the parallel batching of a solver cell's constraints, one
// block (of 256 threads) per cell: greedy colouring into batches in which a non-static body appears at most once,
// each batch a maximal independent set (sub-rounds of claim/accept until nothing more joins), winners chosen by the
// highest constraint index (atomicMax) and the output compacted by an ordered block scan, so the result does not
// depend on thread scheduling. The cell's constraints end in batch order, each batch in ascending index, with
// m_batchIdx set; batchSizes[cell] = the number of batches.
//
// (WGSL: the counts the block's loops with barriers depend on - the cell's count, and each sub-round's number of
// accepted constraints - are read for the whole group with workgroupUniformLoad, of a copy for the atomic one.)

const kBlockSize: i32 = 256;   // MMP_BATCHING_FAST_BLOCK_SIZE

// Occupancy table, one slot per hashed body index. A collision between two distinct bodies costs an extra batch but
// never produces a wrong batching, so the table only has to be big enough to keep collisions rare.
const kTableBits: u32 = 13u;
const kTableSize: i32 = 8192;   // 1 << kTableBits: 8192 slots, 32 KiB
const kUsedWords: i32 = 256;    // kTableSize / 32: one bit per slot

// Contention slots hold (generation << kIndexBits) | constraintIndex rather than a bare index, so the table does not
// have to be cleared between sub-rounds: a token from an older generation is numerically smaller, loses the
// atomicMax, and never compares equal to the current sub-round's token.
const kIndexBits: u32 = 24u;
const kMaxGeneration: i32 = 120;

var<workgroup> sTable: array<atomic<i32>, 8192>;   // per sub-round contention
var<workgroup> sUsed: array<atomic<i32>, 256>;     // bodies already taken by this batch
var<workgroup> sScan: array<i32, 256>;
var<workgroup> sOutCursor: i32;
var<workgroup> sAccepted: atomic<i32>;
var<workgroup> sAcceptedCopy: i32;      // (sAccepted for workgroupUniformLoad, which takes no atomic)
var<workgroup> sNumConstraints: i32;    // (gN[cell] for workgroupUniformLoad)

fn hashBody(body: i32) -> i32 {
  // Fibonacci hashing: cheap, and spreads the near-consecutive body indices the broadphase produces much better than
  // a plain modulo.
  let h = u32(body) * 2654435761u;
  return i32((h >> (32u - kTableBits)) & u32(kTableSize - 1));
}

// Exclusive prefix sum of `value` across the block: (this thread's sum, the block total). (On sScan by name: WGSL
// has no pointer arguments into workgroup memory.)
fn blockExclusiveScan(value: i32, tid: i32) -> vec2<i32> {
  sScan[tid] = value;
  workgroupBarrier();

  for (var offset = 1; offset < kBlockSize; offset <<= 1u) {
    var add = 0;
    if (tid >= offset) {
      add = sScan[tid - offset];
    }
    workgroupBarrier();
    sScan[tid] += add;
    workgroupBarrier();
  }

  let outTotal = sScan[kBlockSize - 1];
  let outPrefix = sScan[tid] - value;   // inclusive -> exclusive
  workgroupBarrier();
  return vec2<i32>(outPrefix, outTotal);
}

// Up to four hashed body slots of a packed work entry: x, y, and with extra bodies the two 16-bit halves of w
// (stored + 1, so 0 means "none").
fn slotsOf(w: vec4<i32>, slot: ptr<function, array<i32, 4>>) -> i32 {
  var n = 0;
  if (w.x >= 0) {
    (*slot)[n] = w.x;
    n++;
  }
  if (w.y >= 0) {
    (*slot)[n] = w.y;
    n++;
  }
  if ((w.w & 0xffff) != 0) {
    (*slot)[n] = (w.w & 0xffff) - 1;
    n++;
  }
  if ((w.w >> 16u) != 0) {
    (*slot)[n] = (w.w >> 16u) - 1;
    n++;
  }
  return n;
}

fn slotUsed(slot: i32) -> bool {
  return (atomicLoad(&sUsed[slot >> 5u]) & (1 << u32(slot & 31))) != 0;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
  let cell = i32(wid.x);
  let tid = i32(lid3.x);

  if (tid == 0) {
    sNumConstraints = i32(gN[cell]);
  }
  let numConstraints = workgroupUniformLoad(&sNumConstraints);
  // Constraint indices share an int with the generation counter.
  if (numConstraints == 0 || numConstraints >= (1 << kIndexBits)) {
    if (tid == 0) {
      batchSizes[cell] = 0;
    }
    return;
  }

  // (cs, out and work: gConstraints, gScratch and gWork from start)
  let start = i32(gStart[cell]);

  // Pull the two body slots out of the contact struct once. The round loop below touches every constraint several
  // times, and reading 16 packed bytes instead of fields scattered across the contacts' stride is what keeps it off
  // the memory system.
  //   work[i] = (slotA, slotB, batch, unused), slot == -1 meaning "static".
  for (var i = tid; i < numConstraints; i += kBlockSize) {
    let bodyAS = gConstraints[start + i].bodyAPtrAndSignBit;
    let bodyBS = gConstraints[start + i].bodyBPtrAndSignBit;
    let aStatic = (bodyAS < 0) || (bodyAS == P.staticIdx);
    let bStatic = (bodyBS < 0) || (bodyBS == P.staticIdx);

    var w: vec4<i32>;
    w.x = -1;
    if (!aStatic) {
      w.x = hashBody(select(bodyAS, -bodyAS, bodyAS < 0));
    }
    w.y = -1;
    if (!bStatic) {
      w.y = hashBody(select(bodyBS, -bodyBS, bodyBS < 0));
    }
    w.z = -1;   // unassigned
    w.w = 0;
    // Records of constraints between more than two bodies (cloth.py's sphere-triangle contacts) carry two more
    // non-negative body indices in m_unused1/m_unused2; negative means static or none. Ordinary contacts leave these
    // fields undefined, so they are read only when the caller asks for it.
    if (P.extraBodies != 0) {
      let c = gConstraints[start + i].unused1;
      let d = gConstraints[start + i].unused2;
      if (c >= 0 && c != P.staticIdx) {
        w.w |= hashBody(c) + 1;
      }
      if (d >= 0 && d != P.staticIdx) {
        w.w |= (hashBody(d) + 1) << 16u;
      }
    }
    gWork[start + i] = w;
  }
  for (var i = tid; i < kTableSize; i += kBlockSize) {
    atomicStore(&sTable[i], 0);
  }

  if (tid == 0) {
    sOutCursor = 0;
  }
  workgroupBarrier();

  var batchIdx = 0;
  var numAssigned = 0;
  var generation = 0;
  while (numAssigned < numConstraints) {
    for (var i = tid; i < kUsedWords; i += kBlockSize) {
      atomicStore(&sUsed[i], 0);
    }
    workgroupBarrier();

    // Fill the batch until nothing more can be added, so it is a maximal independent set. A single claim/accept pass
    // only accepts constraints that are a local maximum among their neighbours - for a chain of contacts, about a
    // third of them - which produced two to three times more batches than necessary.
    var acceptedInBatch = 0;
    loop {
      // --- claim ---------------------------------------------------------------------------------------------------
      generation++;
      if (generation > kMaxGeneration) {
        for (var i = tid; i < kTableSize; i += kBlockSize) {
          atomicStore(&sTable[i], 0);
        }
        generation = 1;
        workgroupBarrier();
      }
      let token = generation << kIndexBits;

      for (var i = tid; i < numConstraints; i += kBlockSize) {
        let w = gWork[start + i];
        if (w.z != -1) {
          continue;
        }
        var slot: array<i32, 4>;
        let ns = slotsOf(w, &slot);
        // Already taken by this batch: wait for the next one.
        var taken = false;
        for (var s = 0; s < ns; s++) {
          taken = taken | slotUsed(slot[s]);
        }
        if (taken) {
          continue;
        }

        // Highest constraint index wins, so the winner does not depend on the order the threads happen to run in.
        // The highest still eligible index wins every slot it contends for, so a sub-round either accepts something
        // or ends the batch.
        for (var s = 0; s < ns; s++) {
          atomicMax(&sTable[slot[s]], token | i);
        }
      }
      workgroupBarrier();

      if (tid == 0) {
        atomicStore(&sAccepted, 0);
      }
      workgroupBarrier();

      // --- accept --------------------------------------------------------------------------------------------------
      // A constraint joins the batch only if it holds both of its bodies' slots. Losing a slot to a hash collision is
      // harmless: it waits.
      for (var i = tid; i < numConstraints; i += kBlockSize) {
        var w = gWork[start + i];
        if (w.z != -1) {
          continue;
        }
        var slot: array<i32, 4>;
        let ns = slotsOf(w, &slot);
        var taken = false;
        var won = true;
        for (var s = 0; s < ns; s++) {
          taken = taken | slotUsed(slot[s]);
          won = won & (atomicLoad(&sTable[slot[s]]) == (token | i));
        }
        if (taken || !won) {
          continue;
        }

        w.z = batchIdx;
        gWork[start + i] = w;
        for (var s = 0; s < ns; s++) {
          atomicOr(&sUsed[slot[s] >> 5u], 1 << u32(slot[s] & 31));
        }
        atomicAdd(&sAccepted, 1);
      }
      workgroupBarrier();

      if (tid == 0) {
        sAcceptedCopy = atomicLoad(&sAccepted);
      }
      let accepted = workgroupUniformLoad(&sAcceptedCopy);
      if (accepted == 0) {
        break;
      }
      acceptedInBatch += accepted;
      workgroupBarrier();
    }

    // --- compact -------------------------------------------------------------------------------------------------
    // Append this batch's constraints to the output in ascending index order, so the layout is a deterministic
    // function of the input.
    for (var tileStart = 0; tileStart < numConstraints; tileStart += kBlockSize) {
      let i = tileStart + tid;
      var take = 0;
      if (i < numConstraints) {
        if (gWork[start + i].z == batchIdx) {
          take = 1;
        }
      }

      let scanned = blockExclusiveScan(take, tid);
      let prefix = scanned.x;
      let total = scanned.y;

      if (take != 0) {
        var c = gConstraints[start + i];
        c.batchIdx = batchIdx;
        gScratch[start + sOutCursor + prefix] = c;
      }
      workgroupBarrier();

      if (tid == 0) {
        sOutCursor += total;
      }
      workgroupBarrier();
    }

    numAssigned += acceptedInBatch;
    batchIdx++;
  }

  // Copy the reordered cell back over the input.
  for (var i = tid; i < numConstraints; i += kBlockSize) {
    gConstraints[start + i] = gScratch[start + i];
  }

  if (tid == 0) {
    batchSizes[cell] = batchIdx;
  }
}
