// Runs Metamorphysics' CPU engine (WebAssembly, ../wasm/mmp_boxes.js) off the page's thread: the page draws while a
// step runs. Messages in: {type: 'init', nx, ny, nz}, {type: 'step', frames, drag} (drag: null, or {id, v}, the
// velocity body id gets before the step). Out: {type: 'ready', count, ground}, {type: 'poses', poses (Float32Array,
// 8 floats a body), ms, contacts}, {type: 'error', message}.
let mod = null;

function fail(message) {
  postMessage({ type: 'error', message });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      if (!mod) {
        const { default: createMmpBoxes } = await import('../wasm/mmp_boxes.js');
        mod = await createMmpBoxes({ printErr: (t) => console.error('[mmp]', t) });
      }
      const t0 = performance.now();
      const count = mod._mmp_boxes_create(m.nx, m.ny, m.nz);
      if (count < 0) return fail('mmp_boxes_create failed (see the console)');
      postMessage({ type: 'ready', count, ground: mod._mmp_boxes_ground(), ms: performance.now() - t0 });
    } else if (m.type === 'step') {
      const t0 = performance.now();
      if (m.drag) mod._mmp_boxes_set_velocity(m.drag.id, ...m.drag.v, 0, 0, 0);
      if (mod._mmp_boxes_step(m.frames) !== 0) return fail('mmp_boxes_step failed (see the console)');
      const ms = performance.now() - t0;
      const count = mod._mmp_boxes_count();
      const ptr = mod._mmp_boxes_poses() >> 2;
      const poses = mod.HEAPF32.slice(ptr, ptr + count * 8);
      postMessage({ type: 'poses', poses, ms, contacts: mod._mmp_boxes_contacts() }, [poses.buffer]);
    }
  } catch (err) {
    fail(String(err?.message || err));
  }
};
