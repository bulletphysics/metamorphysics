// A WebGL2 port of pytinyopengl3's renderer, TinyGLInstancingRenderer (Tiny Differentiable Simulator,
// src/visualizer/opengl/tiny_gl_instancing_renderer.cpp and Shaders/): shapes of vertices (x, y, z, w, nx, ny, nz,
// u, v: GfxVertexFormat0, 9 floats) and indices, each drawn instanced (an instance: position, quaternion x y z w,
// colour, scale), lit by one directional light with its shadow map (createShadowMapInstancing then
// useShadowMapInstancing: 3 x 3 percentage-closer filtering), Blinn-Phong specular with the shape's shininess.
//
// What WebGL2 changes: GLSL ES 3.00 (no interface blocks, no implicit int-to-float), no CLAMP_TO_BORDER (a point
// outside the shadow map is lit), and a smaller default shadow map (8192 x 8192 depth is 256 MB).
import { TinyCamera, lookAt, ortho, mul, add, norm, planeSpace } from './tiny_camera.js';

const QUAT = `
vec4 quatMul(in vec4 q1, in vec4 q2) {
  vec3 im = q1.w * q2.xyz + q1.xyz * q2.w + cross(q1.xyz, q2.xyz);
  vec4 dt = q1 * q2;
  float re = dot(dt, vec4(-1.0, -1.0, -1.0, 1.0));
  return vec4(im, re);
}
vec4 quatRotate3(in vec3 p, in vec4 q) {
  vec4 temp = quatMul(q, vec4(p, 0.0));
  return quatMul(temp, vec4(-q.x, -q.y, -q.z, q.w));
}`;

const ATTRIBUTES = `
layout(location = 0) in vec4 position;
layout(location = 1) in vec4 instance_position;
layout(location = 2) in vec4 instance_quaternion;
layout(location = 3) in vec2 uvcoords;
layout(location = 4) in vec3 vertexnormal;
layout(location = 5) in vec4 instance_color;
layout(location = 6) in vec4 instance_scale_obUid;`;

// Shaders/useShadowMapInstancingVS.glsl
const USE_SHADOW_VS = `#version 300 es
precision highp float;
${ATTRIBUTES}
uniform mat4 DepthBiasModelViewProjectionMatrix;
uniform mat4 MVP;
uniform vec3 lightPosIn;
uniform vec3 cameraPositionIn;
uniform float materialShininessIn;
uniform vec3 lightSpecularIntensityIn;
uniform vec3 materialSpecularColorIn;
out vec4 ShadowCoord;
out vec4 fragmentColor;
out vec2 texcoord;
out vec3 lightPos, normal, ambient;
out vec4 vertexPos;
out vec3 cameraPosition;
out float materialShininess;
out vec3 lightSpecularIntensity;
out vec3 materialSpecularColor;
${QUAT}
void main(void) {
  vec4 q = instance_quaternion;
  ambient = vec3(0.5, 0.5, 0.5);
  normal = quatRotate3(vertexnormal, q).xyz;
  lightPos = lightPosIn;
  cameraPosition = cameraPositionIn;
  materialShininess = materialShininessIn;
  lightSpecularIntensity = lightSpecularIntensityIn;
  materialSpecularColor = materialSpecularColorIn;
  vec4 localcoord = quatRotate3(position.xyz * instance_scale_obUid.xyz, q);
  vertexPos = vec4((instance_position + localcoord).xyz, 1.0);
  gl_Position = MVP * vertexPos;
  ShadowCoord = DepthBiasModelViewProjectionMatrix * vertexPos;
  fragmentColor = instance_color;
  texcoord = uvcoords;
}`;

// Shaders/useShadowMapInstancingPS.glsl
const USE_SHADOW_PS = `#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec4 fragmentColor;
in vec2 texcoord;
uniform sampler2D Diffuse;
uniform sampler2DShadow shadowMap;
uniform int useShadow;
in vec3 lightPos, cameraPosition, normal, ambient;
in vec4 ShadowCoord;
in vec4 vertexPos;
in float materialShininess;
in vec3 lightSpecularIntensity;
in vec3 materialSpecularColor;
out vec4 color;
void main(void) {
  vec4 texel = fragmentColor * texture(Diffuse, texcoord);
  vec3 ct, cf;
  float intensity, at, af;
  if (fragmentColor.w == 0.0) discard;
  vec3 lightDir = normalize(lightPos);
  vec3 normalDir = normalize(normal);
  intensity = 0.5 + 0.5 * clamp(dot(normalDir, lightDir), -1.0, 1.0);
  af = 1.0;
  ct = texel.rgb;
  at = texel.a;
  vec3 specularReflection;
  if (dot(normalDir, lightDir) < 0.0) {
    specularReflection = vec3(0.0, 0.0, 0.0);
  } else {
    vec3 surfaceToLight = normalize(lightPos - vertexPos.xyz);
    vec3 surfaceToCamera = normalize(cameraPosition - vertexPos.xyz);
    float specularCoefficient = pow(max(0.0, dot(surfaceToCamera, reflect(-surfaceToLight, normalDir))), materialShininess);
    specularReflection = specularCoefficient * materialSpecularColor * lightSpecularIntensity;
  }
  // percentage-closer filtering: 3x3 comparisons (each bilinear) soften the shadow map's texel steps
  float visibility = 1.0;
  vec3 sc = ShadowCoord.xyz / ShadowCoord.w;
  if (useShadow != 0 && sc.x > 0.0 && sc.x < 1.0 && sc.y > 0.0 && sc.y < 1.0 && sc.z < 1.0) {
    vec2 shadowStep = 1.0 / vec2(textureSize(shadowMap, 0));
    visibility = 0.0;
    for (int x = -1; x <= 1; ++x)
      for (int y = -1; y <= 1; ++y)
        visibility += texture(shadowMap, vec3(sc.xy + vec2(float(x), float(y)) * shadowStep, sc.z));
    visibility /= 9.0;
  }
  if (intensity < 0.5) visibility = 0.0;
  intensity = 0.7 * intensity + 0.3 * intensity * visibility;
  cf = intensity * (vec3(1.0, 1.0, 1.0) - ambient) + ambient + specularReflection * visibility;
  color = vec4(ct * cf, fragmentColor.w);
}`;

// Shaders/createShadowMapInstancingVS.glsl (the fragment shader writes depth only)
const CREATE_SHADOW_VS = `#version 300 es
precision highp float;
${ATTRIBUTES}
uniform mat4 depthMVP;
${QUAT}
void main(void) {
  vec4 q = instance_quaternion;
  vec4 localcoord = quatRotate3(position.xyz * instance_scale_obUid.xyz, q);
  gl_Position = depthMVP * vec4((instance_position + localcoord).xyz, 1.0);
}`;
const CREATE_SHADOW_PS = `#version 300 es
precision highp float;
void main(void) {}`;

const VERTEX_FLOATS = 9;   // GfxVertexFormat0
const INSTANCE_FLOATS = 16; // position, quaternion, colour, scale

function compile(gl, vs, fs, name) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`${name}: ${gl.getShaderInfoLog(s)}`);
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${name}: ${gl.getProgramInfoLog(p)}`);
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    u[info.name] = gl.getUniformLocation(p, info.name);
  }
  return { program: p, u };
}

export class TinyGLInstancingRenderer {
  constructor(canvas, { shadowMapResolution = 4096 } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) throw new Error('This browser has no WebGL2.');
    this.gl = gl;
    this.canvas = canvas;
    this.camera = new TinyCamera();
    this.shapes = [];
    this.textures = [];
    this.instances = [];            // public instance id -> { shape, index }
    this.lightPos = [-50, 30, 40];  // m_lightPos
    this.lightSpecularIntensity = [1, 1, 1];
    this.shadowMapWorldSize = 25;
    this.shadowMapResolution = shadowMapResolution;
    this.shadows = true;
    this.backgroundColor = [0.7, 0.7, 0.8];
    this.useShadow = compile(gl, USE_SHADOW_VS, USE_SHADOW_PS, 'useShadowMapInstancing');
    this.createShadow = compile(gl, CREATE_SHADOW_VS, CREATE_SHADOW_PS, 'createShadowMapInstancing');
    // (a shape without a texture samples white)
    this.white = this._texture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    this._initShadowMap();
  }

  _texture(rgba, width, height, flip = false) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, flip);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    return t;
  }

  _initShadowMap() {
    const gl = this.gl;
    const size = Math.min(this.shadowMapResolution, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    if (this.shadowTexture) gl.deleteTexture(this.shadowTexture);
    if (this.shadowFbo) gl.deleteFramebuffer(this.shadowFbo);
    const t = this.shadowTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.shadowSize = size;
  }

  // ---- pytinyopengl3's API ------------------------------------------------------------------------------------------
  // register_texture(texels, width, height, flip): RGB or RGBA bytes
  register_texture(texels, width, height, flip = false) {
    let rgba = texels;
    if (texels.length === width * height * 3) {
      rgba = new Uint8Array(width * height * 4);
      for (let i = 0; i < width * height; i++) {
        rgba[4 * i] = texels[3 * i]; rgba[4 * i + 1] = texels[3 * i + 1]; rgba[4 * i + 2] = texels[3 * i + 2]; rgba[4 * i + 3] = 255;
      }
    }
    this.textures.push({ gl: this._texture(rgba, width, height, flip), rgba, width, height });
    return this.textures.length - 1;
  }

  // register_shape(vertices (9 floats each), indices, textureIndex, doubleSided)
  register_shape(vertices, indices, textureIndex = -1, doubleSided = false) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    const stride = VERTEX_FLOATS * 4;
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 3, gl.FLOAT, false, stride, 16);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 28);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(indices), gl.STATIC_DRAW);
    const ivbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ivbo);
    const istride = INSTANCE_FLOATS * 4;
    for (const [loc, off] of [[1, 0], [2, 16], [5, 32], [6, 48]]) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, istride, off);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    this.shapes.push({ vao, vbo, ibo, ivbo, indexCount: indices.length, texture: textureIndex, doubleSided,
      vertices, indices, instanceData: new Float32Array(0), count: 0, dirty: true,
      shininess: 41, specular: [0.5, 0.5, 0.5], material: { kind: 0, param: 0 } });
    return this.shapes.length - 1;
  }

  // register_graphics_instance(shape, position, quaternion x y z w, colour rgba, scale): the instance's id
  register_graphics_instance(shape, pos, orn, color = [1, 1, 1, 1], scaling = [1, 1, 1]) {
    const s = this.shapes[shape];
    const index = s.count++;
    if (s.instanceData.length < s.count * INSTANCE_FLOATS) {
      const grown = new Float32Array(Math.max(16, s.count * 2) * INSTANCE_FLOATS);
      grown.set(s.instanceData);
      s.instanceData = grown;
    }
    const c = color.length === 3 ? [...color, 1] : color;
    s.instanceData.set([pos[0], pos[1], pos[2], 1, orn[0], orn[1], orn[2], orn[3], c[0], c[1], c[2], c[3],
      scaling[0], scaling[1], scaling[2], this.instances.length], index * INSTANCE_FLOATS);
    s.dirty = true;
    this.instances.push({ shape, index });
    return this.instances.length - 1;
  }

  write_single_instance_transform_to_cpu(pos, orn, id) {
    const { shape, index } = this.instances[id];
    const s = this.shapes[shape];
    s.instanceData.set([pos[0], pos[1], pos[2], 1, orn[0], orn[1], orn[2], orn[3]], index * INSTANCE_FLOATS);
    s.dirty = true;
  }
  write_single_instance_color_to_cpu(color, id) {
    const { shape, index } = this.instances[id];
    const s = this.shapes[shape];
    s.instanceData.set(color.length === 3 ? [...color, 1] : color, index * INSTANCE_FLOATS + 8);
    s.dirty = true;
  }
  write_single_instance_scale_to_cpu(scaling, id) {
    const { shape, index } = this.instances[id];
    const s = this.shapes[shape];
    s.instanceData.set(scaling, index * INSTANCE_FLOATS + 12);
    s.dirty = true;
  }
  // write_transforms: the instances' changes up to the GPU (render_scene does it too)
  write_transforms() {
    const gl = this.gl;
    for (const s of this.shapes) {
      if (!s.dirty) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, s.ivbo);
      gl.bufferData(gl.ARRAY_BUFFER, s.instanceData.subarray(0, s.count * INSTANCE_FLOATS), gl.DYNAMIC_DRAW);
      s.dirty = false;
    }
  }
  set_shape_material(shape, kind, param = 0) { this.shapes[shape].material = { kind, param }; }
  set_light_position(p) { this.lightPos = [...p]; }
  set_light_specular_intensity(s) { this.lightSpecularIntensity = [...s]; }
  set_shadow_map_world_size(s) { this.shadowMapWorldSize = s; }
  set_shadow_map_resolution(r) { this.shadowMapResolution = r; this._initShadowMap(); }
  set_shadows(on) { this.shadows = on; }
  set_background_color(r, g, b) { this.backgroundColor = [r, g, b]; }

  resize(width, height) {
    this.canvas.width = width;
    this.canvas.height = height;
  }

  // render_scene: the shadow map from the light (centred on the camera's target), then the scene with it
  render_scene() {
    const gl = this.gl;
    const cam = this.camera;
    cam.aspect = this.canvas.width / this.canvas.height;
    cam.update();
    this.write_transforms();
    const center = cam.target;
    const lightDir = norm(this.lightPos);
    const [up] = planeSpace(lightDir);
    const ws = this.shadowMapWorldSize;
    const depthView = lookAt(add(this.lightPos, center), center, up);
    const depthMVP = mul(ortho(-ws, ws, -ws, ws, 1, 300), depthView);
    const bias = new Float32Array([0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0.5, 0.5, 0.5, 1]);
    const depthBiasMVP = mul(bias, depthMVP);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    if (this.shadows) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
      gl.viewport(0, 0, this.shadowSize, this.shadowSize);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.cullFace(gl.FRONT);
      gl.useProgram(this.createShadow.program);
      gl.uniformMatrix4fv(this.createShadow.u.depthMVP, false, depthMVP);
      for (const s of this.shapes) {
        if (!s.count) continue;
        gl.bindVertexArray(s.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, s.indexCount, gl.UNSIGNED_INT, 0, s.count);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const bg = this.backgroundColor;
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const P = this.useShadow;
    gl.useProgram(P.program);
    gl.uniformMatrix4fv(P.u.MVP, false, mul(cam.projection(), cam.view()));
    gl.uniformMatrix4fv(P.u.DepthBiasModelViewProjectionMatrix, false, depthBiasMVP);
    gl.uniform3fv(P.u.lightPosIn, this.lightPos);
    gl.uniform3fv(P.u.cameraPositionIn, cam.position);
    gl.uniform3fv(P.u.lightSpecularIntensityIn, this.lightSpecularIntensity);
    gl.uniform1i(P.u.useShadow, this.shadows ? 1 : 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTexture);
    gl.uniform1i(P.u.shadowMap, 1);
    gl.uniform1i(P.u.Diffuse, 0);
    // opaque shapes, then those with a translucent instance (blended, not sorted)
    const translucent = (s) => { for (let i = 0; i < s.count; i++) if (s.instanceData[i * INSTANCE_FLOATS + 11] < 1) return true; return false; };
    for (const pass of [0, 1]) {
      for (const s of this.shapes) {
        if (!s.count || translucent(s) !== (pass === 1)) continue;
        if (pass) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); }
        if (s.doubleSided) gl.disable(gl.CULL_FACE); else { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }
        gl.uniform1f(P.u.materialShininessIn, s.shininess);
        gl.uniform3fv(P.u.materialSpecularColorIn, s.specular);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, s.texture >= 0 ? this.textures[s.texture].gl : this.white);
        gl.bindVertexArray(s.vao);
        gl.drawElementsInstanced(gl.TRIANGLES, s.indexCount, gl.UNSIGNED_INT, 0, s.count);
        if (pass) { gl.disable(gl.BLEND); gl.depthMask(true); }
      }
    }
    gl.bindVertexArray(null);
  }
}
