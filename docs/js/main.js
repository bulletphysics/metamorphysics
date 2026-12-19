// Metamorphysics: the MMP box stack in the browser. Physics: the CUDA engine's kernels ported to WebGPU (mmp_gpu/),
// or its CPU engine compiled to WebAssembly (in a worker). Rendering: TinyRenderer (pytinyopengl3's API), drawn by
// its rasterizer on WebGL2 or by tinypathtracer on WebGPU. Both are chosen on the page (physics first) and can be
// switched while it runs; switching the physics starts the stack again.
//
// URL parameters: ?n=10 (an n x n x n stack, the default; ?n=20: 8,000 boxes, for WebGPU) or ?x=20&y=20&z=20,
// ?physics=webgpu|wasm, ?render=pathtracer|webgl2,
// ?scale=0.5 (the path tracer's traced fraction of the pixels), ?paused.
import { TinyRenderer } from '../tinyrenderer/tiny_renderer.js';
import { buildBoxesScene, initialPoses } from './boxes_scene.js';
import { WasmPhysics } from './physics_wasm.js';
import { WebGpuPhysics } from './physics_webgpu.js';
import { pickBox, toLocal } from './picking.js';
import { setupHud, loadingScreen } from './hud.js';

const params = new URLSearchParams(location.search);
const n = Math.max(1, Math.min(64, parseInt(params.get('n') || '10', 10)));   // (1,000 boxes: real time on the CPU too)
const nx = parseInt(params.get('x') || n, 10), ny = parseInt(params.get('y') || n, 10), nz = parseInt(params.get('z') || n, 10);
const $ = (id) => document.getElementById(id);

function showError(message) {
  $('error-text').textContent = message;
  $('error').classList.add('visible');
  console.error(message);
}
function status(text) { $('status').textContent = text; }

const PHYSICS = {
  gpu: { name: 'WebGPU', make: () => new WebGpuPhysics(), available: async () => !!navigator.gpu,
    why: 'This browser has no WebGPU.' },
  wasm: { name: 'CPU (WebAssembly)', make: () => new WasmPhysics(),
    available: async () => (await fetch('wasm/mmp_boxes.wasm', { method: 'HEAD' }).catch(() => null))?.ok === true,
    why: 'The WebAssembly build of the engine is not built yet (it needs Emscripten: see README.md).' },
};

async function main() {
  const view = $('viewport');
  setupHud({ viewport: view });
  const loading = loadingScreen(`MMP box stack: ${nx * ny * nz} boxes`);
  loading.set('Starting the renderer...', 0.05);
  // the renderer: tinypathtracer where there is WebGPU, else pytinyopengl3's rasterizer
  const wantRender = params.get('render') || (navigator.gpu ? 'pathtracer' : 'webgl2');
  status('Starting the renderer...');
  let r;
  try {
    r = await TinyRenderer.create(view, { backend: wantRender, upAxis: 1, camera: { fov: 40 },
      onProgress: loading.fromPathTracer(0.05, 0.5) });
  } catch (e) {
    if (wantRender === 'webgl2') { showError(e.message || String(e)); return; }
    r = await TinyRenderer.create(view, { backend: 'webgl2', upAxis: 1, camera: { fov: 40 } });
  }
  r.pathTracerSettings.renderScale = Math.max(0.25, Math.min(1, parseFloat(params.get('scale')) || 0.5));
  r.pathTracerSettings.tonemap = 1;

  // the scene: the floor and the boxes as instances 0..n (instance i is body i)
  let poses = initialPoses(nx, ny, nz);
  const desc = buildBoxesScene(nx, ny, nz, poses);
  for (const t of desc.textures) r.register_texture(t.rgba, t.width, t.height);
  for (const s of desc.shapes) {
    const id = r.register_shape(s.vertices, s.indices, s.texture, false);
    r.set_shape_material(id, s.material, s.param);
  }
  const ids = desc.instances.map((i) => r.register_graphics_instance(i.shape, i.pos, i.orn, i.color, i.scale || [1, 1, 1]));
  r.set_lights(desc.lights, [desc.lights.sunDir[0] * 100, desc.lights.sunDir[1] * 100, desc.lights.sunDir[2] * 100]);
  r.set_shadow_map_world_size(Math.max(nx, ny, nz) * 2.2);
  r.set_background_color(0.62, 0.74, 0.9);
  const oc = desc.orbitCamera;
  Object.assign(r.camera, { target: [...oc.target], distance: oc.distance, yaw: oc.yaw, pitch: oc.pitch });
  r.camera.home = { target: [...oc.target], distance: oc.distance, yaw: oc.yaw, pitch: oc.pitch };
  // right-drag (or one finger on a box) drags it; elsewhere the camera moves
  r.camera.attach(view, () => {}, (e, x, y) => {
    if (!physics || !physics.setDrag) return null;
    const ray = r.camera.ray(x, y, view.clientWidth, view.clientHeight);
    const hit = pickBox(poses, poses.length / 8, ray);
    if (!hit) return null;
    const drag = { id: hit.id, local: toLocal(poses, hit.id, hit.point), target: hit.point, t: hit.t };
    physics.setDrag(drag);
    return {
      move(mx, my) {
        const rr = r.camera.ray(mx, my, view.clientWidth, view.clientHeight);
        drag.target = [0, 1, 2].map((k) => rr.origin[k] + rr.dir[k] * drag.t);
      },
      end() { physics.setDrag(null); },
    };
  });
  window.addEventListener('resize', () => r.resize());
  $('scene').textContent = `${nx * ny * nz} boxes (${nx}x${ny}x${nz})`;

  // the physics: one backend at a time; a switch starts the stack again
  let physics = null, physicsName = null, fresh = null, steps = 0, running = !params.has('paused');
  for (const [key, p] of Object.entries(PHYSICS)) {
    p.ok = await p.available();
    const b = $(key === 'gpu' ? 'p-gpu' : 'p-wasm');
    b.disabled = !p.ok;
    b.title = p.ok ? '' : p.why;
    b.onclick = () => startPhysics(key);
  }
  async function startPhysics(key) {
    while (physics && physics.inFlight) await new Promise((res) => setTimeout(res, 5));
    physicsName = key;
    physics = PHYSICS[key].make();
    physics.onPoses = (p) => { fresh = p; steps++; };
    physics.onError = (e) => { running = false; showError(`Physics: ${e.message}`); };
    status(key === 'gpu' ? 'Compiling the physics kernels (WebGPU)...' : 'Loading the physics (WebAssembly)...');
    try {
      const res = await physics.init(nx, ny, nz);
      $('physics').textContent = `${PHYSICS[key].name}: ready in ${res.ms.toFixed(0)} ms`;
    } catch (e) {
      $('physics').textContent = `${PHYSICS[key].name}: did not load (${e.message})`;
      physics = null;
    }
    fresh = initialPoses(nx, ny, nz);
    steps = 0;
    status('');
    updateButtons();
  }
  function updateButtons() {
    $('p-gpu').setAttribute('aria-pressed', String(physicsName === 'gpu'));
    $('p-wasm').setAttribute('aria-pressed', String(physicsName === 'wasm'));
    $('r-gl').setAttribute('aria-pressed', String(r.backend === 'webgl2'));
    $('r-pt').setAttribute('aria-pressed', String(r.backend === 'pathtracer'));
  }
  $('r-gl').onclick = async () => { await r.set_backend('webgl2'); updateButtons(); };
  $('r-pt').onclick = async () => {
    try { await r.set_backend('pathtracer'); } catch (e) { showError(e.message || String(e)); }
    updateButtons();
  };
  if (!navigator.gpu) { $('r-pt').disabled = true; $('r-pt').title = 'This browser has no WebGPU.'; }
  const want = params.get('physics') === 'wasm' ? 'wasm' : params.get('physics') === 'webgpu' ? 'gpu' : null;
  const first = [want, 'gpu', 'wasm'].find((k) => k && PHYSICS[k].ok);
  loading.set(first === 'gpu' ? 'Compiling the physics kernels (WebGPU)...' : 'Loading the physics (WebAssembly)...', 0.6);
  if (first) await startPhysics(first);
  else $('physics').textContent = 'No physics backend is available in this browser.';
  loading.done();
  updateButtons();

  $('btn-run').addEventListener('click', () => { running = !running; $('btn-run').textContent = running ? 'Pause' : 'Run'; });
  $('btn-run').textContent = running ? 'Pause' : 'Run';
  $('btn-reset').addEventListener('click', () => { if (physicsName) startPhysics(physicsName); });
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') { e.preventDefault(); $('btn-run').click(); }
    else if (e.code === 'KeyR') $('btn-reset').click();
    else if (e.code === 'KeyC') r.camera.reset();
  });

  // (for tests: the state the page is in)
  window.__mmp = { get physics() { return physics; }, get poses() { return poses; }, renderer: r, view };

  // 1/60 s a step, at most in real time: a step is asked for when the simulated time is behind the wall clock
  let simAhead = 0, last = performance.now(), fpsT = 0, fpsN = 0;
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (fresh) {
      poses = fresh;
      fresh = null;
      for (let i = 1; i < ids.length; i++) {
        const o = i * 8;
        r.write_single_instance_transform_to_cpu([poses[o], poses[o + 1], poses[o + 2]],
          [poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 7]], ids[i]);
      }
    }
    if (running && physics) {
      simAhead -= dt;
      if (simAhead < 0 && physics.step(1)) simAhead = Math.max(simAhead, -0.05) + 1 / 60;
    }
    r.render();
    fpsT += dt;
    fpsN++;
    if (fpsT > 0.5) {
      $('fps').textContent = `${(fpsN / fpsT).toFixed(1)} FPS`;
      $('step').textContent = physics ? `${physics.stepMs.toFixed(1)} ms a step, ${physics.contacts} contacts, ${steps} steps (${(steps / 60).toFixed(1)} s)` : '--';
      fpsT = 0;
      fpsN = 0;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((e) => showError(e.stack || String(e)));
