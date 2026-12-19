// Microduck walking (microduck_rl's fast CUDA task and its trained flat-walking policy) in WebAssembly:
// microduck_core.wasm (built by mmp_online/microduck/build.sh: task.cu's device code and tds_bake's kernels, verbatim,
// on the CPU) and its data (microduck_data.bin / .json: mmp_online/microduck/export.py). No imports, no allocator:
// every array lives in the module's memory, which never grows, so the typed-array views below stay valid.
//
//   import { MicroduckSim } from "./microduck/microduck_sim.js";
//   const sim = await MicroduckSim.create();   // fetches microduck_core.wasm, microduck_data.bin, .json next to this file
//   sim.reset(1);                              // the robot standing at the origin, facing +x
//   sim.setCommand(0.2, 0, 0);                 // walk forward at 0.2 m/s
//   setInterval(() => { sim.step(); draw(sim.poses(), sim.counters()); }, 20);   // one policy step = 20 ms
//
// poses(): Float32Array of numBodies (16) x 7: position x y z, quaternion x y z w (world frame, z up, metres) of the
// MJCF bodies (robot_walk.xml) in bodyNames order; assets/meshes.json's meshes carry their body index (`link`) and are
// already in their body's frame: draw each at poses()[7 * link ...].

const FLAGS = { STEP: 1, DONE: 2, TIME_OUT: 4, FELL: 8, NONFINITE: 16 };
const CMD = { TWIST: 1, HEAD: 2, BODY: 4, MOUTH: 8 };
// microduck_counters' layout (src/microduck_core.h: MD_C_*)
const C = {
  STEPS: 0, EPISODES: 1, FALLS: 2, TIMEOUTS: 3, NONFINITE: 4, EPISODE_STEPS: 5, EPISODE_TIME: 6, CMD_VX: 7,
  CMD_VY: 8, CMD_WZ: 9, VX: 10, VY: 11, WZ: 12, ERR_XY: 13, ERR_YAW: 14, EP_ERR_XY: 15, EP_ERR_YAW: 16, EP_ERR_N: 17,
  ERR_XY_SUM: 18, ERR_YAW_SUM: 19, ERR_N: 20, LAST_EPISODE_STEPS: 21, LAST_FLAGS: 22, X: 23, Y: 24, Z: 25, YAW: 26,
  TILT: 27, WORLD_VX: 28, WORLD_VY: 29,
};
const MOUTH_CLOSED = -0.0872664626;

async function bytesOf(src) {
  if (src instanceof ArrayBuffer) return new Uint8Array(src);
  if (ArrayBuffer.isView(src)) return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  const r = await fetch(src);
  if (!r.ok) throw new Error(`microduck: ${src}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

export class MicroduckSim {
  // options: wasm, data (URLs or bytes), meta (a URL, or the parsed microduck_data.json; optional), base (a URL)
  static async create(options = {}) {
    const base = options.base ?? new URL(".", import.meta.url);
    const wasmBytes = await bytesOf(options.wasm ?? new URL("microduck_core.wasm", base));
    const dataBytes = await bytesOf(options.data ?? new URL("microduck_data.bin", base));
    let meta = options.meta ?? null;
    if (meta === null && options.fetchMeta !== false) {
      try {
        meta = await (await fetch(new URL("microduck_data.json", base))).json();
      } catch (e) {
        meta = null;  // (optional: names, ranges, provenance)
      }
    } else if (typeof meta === "string" || meta instanceof URL) {
      meta = await (await fetch(meta)).json();
    }
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new MicroduckSim(instance, dataBytes, meta);
  }

  constructor(instance, dataBytes, meta) {
    this.x = instance.exports;
    this.memory = this.x.memory;
    this.meta = meta;
    const cap = this.x.microduck_data_capacity();
    if (dataBytes.length > cap) throw new Error(`microduck: data of ${dataBytes.length} bytes (capacity ${cap})`);
    new Uint8Array(this.memory.buffer, this.x.microduck_data_buffer(), dataBytes.length).set(dataBytes);
    const r = this.x.microduck_load(dataBytes.length);
    if (r !== 1) throw new Error(`microduck_load failed: ${r} (-3: the data and the module are from different exports)`);
    this.numBodies = this.x.microduck_num_bodies();
    this.bodyNames = meta ? meta.render.bodies.map((b) => b.name) : null;
    this.FLAGS = FLAGS;
    this.ready = false;
  }

  get stepDt() { return this.x.microduck_step_dt(); }   // seconds of simulated time a step (0.02)

  _f32(ptr, n) { return new Float32Array(this.memory.buffer, ptr, n); }
  _str(ptr) {
    const m = new Uint8Array(this.memory.buffer);
    let e = ptr;
    while (m[e]) ++e;
    return new TextDecoder().decode(m.subarray(ptr, e));
  }
  _putStr(s) {
    const p = this.x.microduck_scratch();
    const b = new TextEncoder().encode(s);
    const m = new Uint8Array(this.memory.buffer, p, 256);
    m.set(b.subarray(0, 127));
    m[Math.min(b.length, 127)] = 0;
    return p;
  }
  _cmd() { return this._f32(this.x.microduck_command(), 14); }
  _hold(bit, on) {
    const m = this.x.microduck_overridden();
    this.x.microduck_override(on ? m | bit : m & ~bit);
  }

  // A new episode: DuckEnv's start for one world with this seed (random4's Philox key: the command delays, the
  // spawn height and, in the train configuration, the randomization), then the play start (the robot at the origin
  // facing +x, the episode clock at 0). The held commands (setCommand, setHeadPose, ...) carry over.
  reset(seed = 1) {
    if (!this.x.microduck_reset(seed >>> 0, 1)) throw new Error("microduck_reset failed");
    this.ready = true;
  }

  // The velocity command the policy follows, held until changed: forward vx and lateral vy (m/s, the trunk's frame),
  // yaw rate (rad/s). It replaces the task's own resampling (every 3-8 s from the training distribution), which
  // setCommand(null) brings back. The policy was trained on vx in [-0.4, 0.4], vy in [-0.3, 0.3], yaw rate in
  // [-1, 1] (commandRanges()); it walks best forward (trained with 20% of the commands at vx >= 0.3).
  setCommand(vx, vy = 0, yawRate = 0) {
    if (vx === null || vx === undefined) {
      this._hold(CMD.TWIST, false);
      return;
    }
    const c = this._cmd();
    c[0] = vx;
    c[1] = vy;
    c[2] = yawRate;
    this._hold(CMD.TWIST, true);
  }
  // The head's pose command (neck_pitch, head_pitch, head_yaw, head_roll: offsets from home, rad; trained within
  // +-1.1, +-1.1, +-2.96, +-0.31), held; setHeadPose(null): the task's resampling. Play default: 0.
  setHeadPose(neckPitch, headPitch = 0, headYaw = 0, headRoll = 0) {
    if (neckPitch === null || neckPitch === undefined) return this._hold(CMD.HEAD, false);
    const c = this._cmd();
    c.set([neckPitch, headPitch, headYaw, headRoll], 3);
    this._hold(CMD.HEAD, true);
  }
  // The body pose command (x, y, z m; roll, pitch, yaw rad; trained within +-0.005 m, +-0.05 rad). Play default: 0.
  setBodyPose(x, y = 0, z = 0, roll = 0, pitch = 0, yaw = 0) {
    if (x === null || x === undefined) return this._hold(CMD.BODY, false);
    this._cmd().set([x, y, z, roll, pitch, yaw], 7);
    this._hold(CMD.BODY, true);
  }
  // The mouth (beak) command, rad: closed -0.0873 (the play default), open 0.5236.
  setMouth(angle = MOUTH_CLOSED) {
    if (angle === null) return this._hold(CMD.MOUTH, false);
    this._cmd()[13] = angle;
    this._hold(CMD.MOUTH, true);
  }
  // The current command (the one in force: held or the task's own).
  command() {
    const d = new Float64Array(this.memory.buffer, this.x.microduck_counters(0), C.WORLD_VY + 1);
    return { vx: d[C.CMD_VX], vy: d[C.CMD_VY], yawRate: d[C.CMD_WZ] };
  }
  commandRanges() {
    return this.meta ? this.meta.commands : null;
  }

  // A push: the trunk's velocity changed by (vx, vy) m/s, world frame, before the next step (the train
  // configuration's pushes are +-0.3 m/s every 3-6 s).
  push(vx, vy = 0) { this.x.microduck_push(vx, vy); }

  // One policy step (20 ms of simulated time: the actor on the last observations, then 4 substeps of 5 ms: the BAM
  // servo model with the 3-6 substep command delay, contacts, PGS, integration; then the task's rewards,
  // terminations, resets, commands and observations). A world that falls over (trunk tilted past 70 degrees) is
  // reset by the task itself, as on the GPU: the robot standing at the origin again. Returns the flags: FLAGS.DONE
  // (with FELL, TIME_OUT or NONFINITE) when an episode ended at this step.
  step() { return this.x.microduck_step(); }
  steps(n) { return this.x.microduck_steps(n); }

  poses() { return this._f32(this.x.microduck_poses(0), this.numBodies * 7); }

  counters() {
    const d = new Float64Array(this.memory.buffer, this.x.microduck_counters(0), C.WORLD_VY + 1);
    const n = d[C.EP_ERR_N], all = d[C.ERR_N];
    return {
      steps: d[C.STEPS],                      // policy steps since reset()
      episodes: d[C.EPISODES],                // episodes ended (resets by the task) since reset()
      falls: d[C.FALLS],                      // ... by falling over
      timeouts: d[C.TIMEOUTS],                // ... by the time out (play: an hour)
      nonfinite: d[C.NONFINITE],              // ... by a non-finite state
      episodeSteps: d[C.EPISODE_STEPS],
      episodeTime: d[C.EPISODE_TIME],         // seconds
      lastEpisodeSteps: d[C.LAST_EPISODE_STEPS],
      command: { vx: d[C.CMD_VX], vy: d[C.CMD_VY], yawRate: d[C.CMD_WZ] },
      velocity: { vx: d[C.VX], vy: d[C.VY], yawRate: d[C.WZ] },   // the trunk's, its frame (what the policy tracks)
      trackingError: { xy: d[C.ERR_XY], yaw: d[C.ERR_YAW] },      // the last step's |v_xy - cmd_xy| m/s, |wz - cmd| rad/s
      episodeTrackingError: { xy: n ? d[C.EP_ERR_XY] / n : 0, yaw: n ? d[C.EP_ERR_YAW] / n : 0 },   // means
      meanTrackingError: { xy: all ? d[C.ERR_XY_SUM] / all : 0, yaw: all ? d[C.ERR_YAW_SUM] / all : 0 },
      position: { x: d[C.X], y: d[C.Y], z: d[C.Z] },              // the trunk's origin (world)
      heading: d[C.YAW],                                          // rad
      tilt: d[C.TILT],                                            // rad from upright (falls past 70 degrees)
      worldVelocity: { vx: d[C.WORLD_VX], vy: d[C.WORLD_VY] },
      lastFlags: d[C.LAST_FLAGS],
    };
  }

  // The train configuration (as the policy was trained: randomized mass, battery, friction, servo friction and
  // inertia, encoder bias, IMU tilt; observation noise; pushes; 20 s episodes; the task's own commands) or back to
  // play; takes effect at the next reset() and resets the held commands to that configuration's defaults.
  useTrainConfig(train = true) { this.x.microduck_use_config(train ? 1 : 0); }
  config() { return this.x.microduck_config() ? "train" : "play"; }

  // views of the core's arrays (world 0 first; read-mostly)
  observations() { return this._f32(this.x.microduck_obs(), 148); }  // the actor's 65 (meta.obs_layout), the critic's 80
  actions() { return this._f32(this.x.microduck_actions(), 15); }    // joint target offsets from home (rad)
  state() { return this._f32(this.x.microduck_state(), 43); }        // tds_bake's: quat xyzw, pos, q (15), w, v, qd (15)
  array(name) {
    const p = this._putStr(name);
    const cp = this.x.microduck_scratch() + 128, dp = cp + 4;   // (two int32 outputs after the name)
    const ptr = this.x.microduck_array(p, cp, dp);
    if (!ptr) return null;
    const i32 = new Int32Array(this.memory.buffer, cp, 2);
    const count = i32[0], dtype = i32[1];
    const T = [Float32Array, Int32Array, Uint8Array][dtype];
    return new T(this.memory.buffer, ptr, count);
  }
}

export { FLAGS, CMD, MOUTH_CLOSED };
