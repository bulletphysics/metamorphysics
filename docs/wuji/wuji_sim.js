// The Wuji Hand 2 cube reorientation (one hand, the trained policy) in WebAssembly: wuji_core.wasm (built by
// mmp_online/wuji/build.sh: hand_task.cu's device code and tds_bake's kernels, verbatim, on the CPU) and its data
// (wuji_data.bin / .json: mmp_online/wuji/export.py). No imports, no allocator: every array lives in the module's
// memory, which never grows, so the typed-array views below stay valid.
//
//   import { WujiSim } from "./wuji/wuji_sim.js";
//   const sim = await WujiSim.create();          // fetches wuji_core.wasm, wuji_data.bin, wuji_data.json next to this file
//   sim.reset(2027);                             // a new episode (eval.py's: the world reset with salt 12345)
//   setInterval(() => { sim.step(); draw(sim.poses(), sim.counters()); }, 20);   // one policy step = 20 ms
//
// poses(): Float32Array of numBodies x 7 (position x y z, quaternion x y z w; world frame, z up, metres): bodies
// 0..32 are the hand's links in meta.links order (bodyNames; bodies[i].mesh: the URDF's visual mesh of link i, or null;
// every visual origin is the link frame), 33 the cube (a cube of half extent cubeHalf(), centred), 34 the goal (the
// cube's target orientation, drawn 0.105 m above the cube at 0.6 x its size, as render.py does).

const FLAGS = { STEP: 1, DONE: 2, TIME_OUT: 4, DROPPED: 8, GOAL: 16 };

async function bytesOf(src) {
  if (src instanceof ArrayBuffer) return new Uint8Array(src);
  if (ArrayBuffer.isView(src)) return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  const r = await fetch(src);
  if (!r.ok) throw new Error(`wuji: ${src}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

export class WujiSim {
  // options: wasm, data (URLs or bytes), meta (a URL, or the parsed wuji_data.json; optional)
  static async create(options = {}) {
    const base = options.base ?? new URL(".", import.meta.url);
    const wasmBytes = await bytesOf(options.wasm ?? new URL("wuji_core.wasm", base));
    const dataBytes = await bytesOf(options.data ?? new URL("wuji_data.bin", base));
    let meta = options.meta ?? null;
    if (meta === null && options.fetchMeta !== false) {
      try {
        meta = await (await fetch(new URL("wuji_data.json", base))).json();
      } catch (e) {
        meta = null;  // (optional: names and rendering hints)
      }
    } else if (typeof meta === "string" || meta instanceof URL) {
      meta = await (await fetch(meta)).json();
    }
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new WujiSim(instance, dataBytes, meta);
  }

  constructor(instance, dataBytes, meta) {
    this.x = instance.exports;
    this.memory = this.x.memory;
    this.meta = meta;
    const cap = this.x.wuji_data_capacity();
    if (dataBytes.length > cap) throw new Error(`wuji: data of ${dataBytes.length} bytes (capacity ${cap})`);
    new Uint8Array(this.memory.buffer, this.x.wuji_data_buffer(), dataBytes.length).set(dataBytes);
    const r = this.x.wuji_load(dataBytes.length);
    if (r !== 1) throw new Error(`wuji_load failed: ${r}`);
    this.numBodies = this.x.wuji_num_bodies();
    this.numLinks = this.x.wuji_num_links();
    this.bodyNames = meta ? meta.render.bodies.map((b) => b.name) : null;
    this.FLAGS = FLAGS;
    this.ready = false;
  }

  _f32(ptr, n) { return new Float32Array(this.memory.buffer, ptr, n); }
  _str(ptr) {
    const m = new Uint8Array(this.memory.buffer);
    let e = ptr;
    while (m[e]) ++e;
    return new TextDecoder().decode(m.subarray(ptr, e));
  }
  _putStr(s) {
    const p = this.x.wuji_scratch();
    const b = new TextEncoder().encode(s);
    const m = new Uint8Array(this.memory.buffer, p, 256);
    m.set(b.subarray(0, 255));
    m[Math.min(b.length, 255)] = 0;
    return p;
  }

  // A new episode with the given seed (the Philox key: hand_env's seed). evalReset (default true): as eval.py, the
  // world is reset once more with salt 12345 after the startup (eval.py's score() -> hand_task_reset_mask); false: as
  // render.py / view.py (the startup's state). Both use the play config (no randomization, noise or pushes).
  reset(seed = 2027, { evalReset = true } = {}) {
    if (!this.x.wuji_reset(seed >>> 0, evalReset ? 12345 : -1)) throw new Error("wuji_reset failed");
    this.ready = true;
  }

  // One policy step (20 ms of simulated time: the actor, 2 world steps of 2 soft sub-steps, the task's terminations,
  // goal command and observations; a world that ends its episode is reset by the task itself, as on the GPU).
  // Returns the flags: FLAGS.DONE (with TIME_OUT or DROPPED) when the episode ended at this step, FLAGS.GOAL when the
  // cube reached its goal (held 13 steps within 0.2 rad).
  step() { return this.x.wuji_step(); }
  steps(n) { return this.x.wuji_steps(n); }

  poses() { return this._f32(this.x.wuji_poses(), this.numBodies * 7); }
  cubeHalf() { return this.x.wuji_cube_half(); }

  counters() {
    const x = this.x;
    return {
      goals: x.wuji_goals(),                     // goals reached in this episode
      goalsTotal: x.wuji_goals_total(),          // over every episode since reset()
      lastEpisodeGoals: x.wuji_last_episode_goals(),
      episodeSteps: x.wuji_episode_steps(),      // policy steps of this episode (3000 = 60 s, the time out)
      episodeTime: x.wuji_episode_time(),        // seconds
      episodeLength: x.wuji_episode_length(),    // the time out, in policy steps
      episodes: x.wuji_episodes(),               // episodes ended since reset()
      drops: x.wuji_drops(),                     // ... by a drop (the cube left the hand's cage)
      timeouts: x.wuji_timeouts(),               // ... by the time out
      steps: x.wuji_steps_total(),
      oriError: x.wuji_ori_error(),              // the cube's angle to its goal (rad)
      pitch: x.wuji_pitch(),                     // the hand's tilt about the world y axis (rad), drawn into poses()
    };
  }

  // views of the core's arrays (read-mostly; params is writable: hand_task.cu's parameters by name)
  observations() { return this._f32(this.x.wuji_obs(), 620); }   // the actor's 207, then the critic's 413
  actions() { return this._f32(this.x.wuji_actions(), 20); }     // the policy's last actions (joint offsets, [-1, 1])
  state() { return this._f32(this.x.wuji_state(), 53); }         // tds_bake's state: q (20), cube q (7), qd, cube qd
  params() { return this._f32(this.x.wuji_params(), this.x.wuji_num_params()); }
  paramNames() { return Array.from({ length: this.x.wuji_num_params() }, (_, k) => this._str(this.x.wuji_param_name(k))); }
  setParam(name, value) {
    const k = this.x.wuji_param_index(this._putStr(name));
    if (k < 0) throw new Error(`wuji: no parameter ${name}`);
    this.params()[k] = value;
  }
  useTrainParams(train = true) { this.x.wuji_use_params(train ? 1 : 0); }  // eval.py's TRAIN config (takes effect at reset)
  array(name) {
    const p = this._putStr(name);
    const cp = this.x.wuji_scratch() + 128, dp = cp + 4;   // (two int32 outputs after the name)
    const ptr = this.x.wuji_array(p, cp, dp);
    if (!ptr) return null;
    const i32 = new Int32Array(this.memory.buffer, cp, 2);
    const count = i32[0], dtype = i32[1];
    const T = [Float32Array, Int32Array, Uint8Array, Float64Array, BigUint64Array][dtype];
    return new T(this.memory.buffer, ptr, count);
  }
}

export { FLAGS };
