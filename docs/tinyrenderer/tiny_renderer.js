// TinyRenderer: pytinyopengl3's API in the browser, drawn either by its rasterizer ported to WebGL2
// (tiny_gl_renderer.js: instancing, a shadow map, Blinn-Phong) or by tinypathtracer on WebGPU
// (https://erwincoumans.github.io/tinypathtracer/), switchable at any time: the scene - textures, shapes, materials,
// instances, the lights, the camera - is kept here and given to whichever backend draws.
//
//   const r = await TinyRenderer.create(container, { backend: 'pathtracer' | 'webgl2', shaders: '.../pathtracer/shaders' });
//   const tex = r.register_texture(rgba, w, h);
//   const shape = r.register_shape(vertices, indices, tex);          // 9 floats a vertex: x y z 1 nx ny nz u v
//   r.set_shape_material(shape, MATERIAL_METAL, 0.3);                  // (the path tracer's; WebGL2: specular)
//   const id = r.register_graphics_instance(shape, pos, orn, colour, scale);   // colour in sRGB
//   r.write_single_instance_transform_to_cpu(pos, orn, id);  r.render();
//   await r.set_backend('webgl2');
// The camera is pytinyopengl3's TinyCamera (r.camera: yaw, pitch, distance, target, up axis).
import { TinyGLInstancingRenderer } from './tiny_gl_renderer.js';
import { TinyCamera } from './tiny_camera.js';

export const MATERIAL_LAMBERTIAN = 0, MATERIAL_METAL = 1, MATERIAL_DIELECTRIC = 2, MATERIAL_EMISSIVE = 3;

export const linearToSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

export class TinyRenderer {
  static async create(container, opts = {}) {
    const r = new TinyRenderer(container, opts);
    await r.set_backend(opts.backend || (navigator.gpu ? 'pathtracer' : 'webgl2'));
    return r;
  }

  constructor(container, { shaders = new URL('../pathtracer/shaders', import.meta.url).href, onProgress = null,
    camera = {}, upAxis = 1 } = {}) {
    this.container = container;
    this.shaderBase = shaders;
    this.onProgress = onProgress;
    this.camera = new TinyCamera({ upAxis, ...camera });
    this.textures = [];
    this.shapes = [];
    this.instances = [];
    this.lights = { up: upAxis === 2 ? [0, 0, 1] : [0, 1, 0] };   // the path tracer's (lightsFor...)
    this.lightPos = upAxis === 2 ? [-50, 30, 100] : [-50, 100, 30];   // the rasterizer's (TinyCamera's comments)
    this.shadowMapWorldSize = 25;
    this.backgroundColor = [0.7, 0.7, 0.8];
    this.pathTracerSettings = {};
    this.backends = {};
    this.backend = null;
    this.dirty = new Set();
    this.loaded = {};
  }

  // ---- the scene (pytinyopengl3's names) ----------------------------------------------------------------------------
  register_texture(texels, width, height, flip = false) {
    let rgba = texels;
    if (texels.length === width * height * 3) {
      rgba = new Uint8Array(width * height * 4);
      for (let i = 0; i < width * height; i++) rgba.set([texels[3 * i], texels[3 * i + 1], texels[3 * i + 2], 255], 4 * i);
    }
    if (flip) {
      const f = new Uint8Array(rgba.length), row = width * 4;
      for (let y = 0; y < height; y++) f.set(rgba.subarray(y * row, (y + 1) * row), (height - 1 - y) * row);
      rgba = f;
    }
    this.textures.push({ rgba, width, height });
    this._invalidate();
    return this.textures.length - 1;
  }
  register_shape(vertices, indices, texture = -1, doubleSided = false) {
    this.shapes.push({ vertices, indices, texture, doubleSided, material: MATERIAL_LAMBERTIAN, param: 0 });
    this._invalidate();
    return this.shapes.length - 1;
  }
  set_shape_material(shape, material, param = 0) {
    Object.assign(this.shapes[shape], { material, param });
    this._invalidate();
  }
  register_graphics_instance(shape, pos, orn, color = [1, 1, 1, 1], scale = [1, 1, 1]) {
    this.instances.push({ shape, pos: [...pos], orn: [...orn], color: color.length === 3 ? [...color, 1] : [...color],
      scale: [...scale] });
    this._invalidate();
    return this.instances.length - 1;
  }
  write_single_instance_transform_to_cpu(pos, orn, id) {
    const ins = this.instances[id];
    ins.pos[0] = pos[0]; ins.pos[1] = pos[1]; ins.pos[2] = pos[2];
    ins.orn[0] = orn[0]; ins.orn[1] = orn[1]; ins.orn[2] = orn[2]; ins.orn[3] = orn[3];
    this.dirty.add(id);
  }
  // the path tracer's lights (sky, sun, lamp, background: pathtracer.js _normalizeLights) and the rasterizer's light
  set_lights(lights, rasterLightPos = null) {
    this.lights = { ...this.lights, ...lights };
    if (rasterLightPos) this.lightPos = [...rasterLightPos];
    this._invalidate();
  }
  set_shadow_map_world_size(s) { this.shadowMapWorldSize = s; this._invalidate(); }
  set_background_color(r, g, b) { this.backgroundColor = [r, g, b]; this._invalidate(); }

  _invalidate() { this.loaded = {}; }

  // ---- backends -----------------------------------------------------------------------------------------------------
  _canvas(name) {
    const c = document.createElement('canvas');
    c.className = 'tiny-renderer-canvas';
    c.dataset.backend = name;
    Object.assign(c.style, { position: 'absolute', inset: '0', width: '100%', height: '100%', display: 'none' });
    this.container.appendChild(c);
    return c;
  }

  async set_backend(name) {
    if (!this.backends[name]) {
      const canvas = this._canvas(name);
      if (name === 'webgl2') {
        this.backends[name] = { canvas, r: null };   // (made by _load, with the scene)
      } else if (name === 'pathtracer') {
        const { WebGPUPathTracer } = await import('../pathtracer/pathtracer.js');
        const pt = await WebGPUPathTracer.create(canvas, this.shaderBase, this.onProgress || (() => {}));
        Object.assign(pt.settings, this.pathTracerSettings);
        this.backends[name] = { canvas, r: pt };
      } else throw new Error(`no renderer backend ${name}`);
    }
    for (const [n, b] of Object.entries(this.backends)) b.canvas.style.display = n === name ? 'block' : 'none';
    this.backend = name;
    this.resize();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(64, Math.round(this.container.clientWidth * dpr));
    const h = Math.max(64, Math.round(this.container.clientHeight * dpr));
    const b = this.backends[this.backend];
    if (!b) return;
    if (b.r) b.r.resize(w, h);
    else { b.canvas.width = w; b.canvas.height = h; }
    this.camera.aspect = w / h;
  }

  // the scene into a backend, once after every change of its structure
  _load(name) {
    const b = this.backends[name];
    if (this.loaded[name]) return;
    if (name === 'webgl2') {
      const gl = new TinyGLInstancingRenderer(b.canvas);
      gl.camera = this.camera;
      gl.lightPos = this.lightPos;
      gl.shadowMapWorldSize = this.shadowMapWorldSize;
      gl.backgroundColor = this.backgroundColor;
      for (const t of this.textures) gl.register_texture(t.rgba, t.width, t.height);
      for (const s of this.shapes) {
        const id = gl.register_shape(s.vertices, s.indices, s.texture, s.doubleSided);
        // (metals shine: a tighter, brighter highlight)
        if (s.material === MATERIAL_METAL) { gl.shapes[id].shininess = 80 * (1 - 0.8 * s.param); gl.shapes[id].specular = [0.9, 0.9, 0.9]; }
      }
      this.glIds = this.instances.map((i) => gl.register_graphics_instance(i.shape, i.pos, i.orn, i.color, i.scale));
      b.r = gl;
    } else {
      Object.assign(b.r.settings, this.pathTracerSettings);
      b.r.loadScene({
        textures: this.textures.map((t) => ({ width: t.width, height: t.height, rgba: t.rgba, filter: 1 })),
        shapes: this.shapes.map((s) => ({ kind: 'mesh', vertices: s.vertices, indices: s.indices, texture: s.texture,
          material: s.material, param: s.param })),
        instances: this.instances.map((i) => ({ shape: i.shape, pos: i.pos, orn: i.orn, scale: i.scale, color: i.color })),
        lights: this.lights,
      });
    }
    this.loaded[name] = true;
    this.dirty.clear();
  }

  render() {
    const name = this.backend;
    const b = this.backends[name];
    const reload = !this.loaded[name];
    this._load(name);
    const cam = this.camera;
    cam.update();
    if (name === 'webgl2') {
      for (const id of this.dirty) {
        const i = this.instances[id];
        b.r.write_single_instance_transform_to_cpu(i.pos, i.orn, this.glIds[id]);
      }
      this.dirty.clear();
      b.r.render_scene();
      return;
    }
    let moved = reload;
    if (this.dirty.size) {
      const ids = [...this.dirty];
      b.r.updateInstances((insts) => {
        for (const id of ids) {
          const i = this.instances[id];
          insts[id].pos[0] = i.pos[0]; insts[id].pos[1] = i.pos[1]; insts[id].pos[2] = i.pos[2];
          insts[id].orn[0] = i.orn[0]; insts[id].orn[1] = i.orn[1]; insts[id].orn[2] = i.orn[2]; insts[id].orn[3] = i.orn[3];
        }
      });
      this.dirty.clear();
      moved = true;
    }
    b.r.render({ eye: cam.position, target: cam.target, up: cam.up, fovY: cam.fovY() }, moved);
  }
}
