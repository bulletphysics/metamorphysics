"""--viewer newton: draw a pytinyopengl3 demo with Newton's OpenGL viewer (newton.viewer.ViewerGL) instead.

The demos describe their scene with pytinyopengl3's calls - shapes, instances of them, a TinyCamera - and every
frame a CUDA kernel writes the body transforms into the renderer's mapped instance buffer:

    vbo = app.cuda_map_vbo(False)
    world.sync_transforms_to_vbo(vbo.positions, vbo.orientations)
    app.cuda_unmap_vbo()

App stands in for TinyOpenGL3App and takes the same calls, so a demo's scene setup and its GPU sync run unchanged.
There is no Newton model:

- each registered shape becomes a hidden log_mesh() prototype, and its instances one log_instances() batch;
- instances keep pytinyopengl3's buffer layout (by shape, in shape order, each shape's in registration order), so a
  sync kernel that writes "body i to instance first_instance + i" lands on the same instance as before;
- cuda_map_vbo() hands out device pointers to float4 position and orientation arrays in that layout (and to the
  instances' colors, and to a vertex buffer for demos that deform their meshes, cloth.py's);
- render_scene() packs them into transforms on the GPU, and log_instances() turns those into instance matrices and
  copies them into the viewer's OpenGL buffers by CUDA-OpenGL interop. A frame never leaves the GPU;
- swap_buffer() draws the scene and Newton's panels and presents (ViewerGL.end_frame()).

Camera stands in for TinyCamera, whose settings pytinyopengl3 cannot read back. Newton's camera turns about the
same up axis but sees 45 degrees vertically, not TinyCamera's 90, so it stands back from the same target to frame the
same view. Newton's camera controls stay (middle-drag orbits, left-drag looks around, the wheel zooms, WASD moves);
picking.MousePicker still pulls bodies with the right button, on rays from Newton's camera. Screenshots, --capture
and --video record the 3D view without the panels. draw_grid() and draw_text_3d() draw nothing.

Newton's renderer is tuned for metre-sized scenes; these are up to hundreds of units across. So the sun's shadow
map is sized to the view, its fog scaled with it (_scale_fog_with_scene()), and its camera spotlight is off.
"""

import math
import warnings

import numpy as np


CAMERA_HELP = ("Newton's camera: middle-drag orbits (Shift: pans, Ctrl: zooms), left-drag looks around, the wheel "
               "zooms, WASD moves")


#   Newton's viewer starts this many times a demo's default window size: its panels follow the display's DPI, which
#   pytinyopengl3's window does not, and on a high-DPI screen a window of pytinyopengl3's size leaves the scene little.
DEFAULT_SIZE_FACTOR = 3


def window_size(width, height):
    """A demo's default window size for Newton's viewer: DEFAULT_SIZE_FACTOR times it, made smaller where that would
    not fit 90 percent of the screen (window decorations and desktop panels take the rest)."""
    import pyglet
    screen = pyglet.display.get_display().get_default_screen()
    scale = min(DEFAULT_SIZE_FACTOR, .9 * screen.width / width, .9 * screen.height / height)
    return round(width * scale), round(height * scale)


def add_arguments(parser):
    parser.add_argument("--viewer", choices=("tiny", "newton", "pathtracer"), default="tiny",
                        help="tiny: a pytinyopengl3 window (default); newton: Newton's OpenGL viewer "
                             "(newton.viewer.ViewerGL), the transforms copied GPU to GPU by CUDA-OpenGL interop; "
                             "pathtracer: the pytinyopengl3 window, path-traced with CUDA by pytinyopengl3's "
                             "TinyPathTracer instead of rasterized")
    parser.add_argument("--pathtracer-scale", type=float, default=1.0, metavar="SCALE",
                        help="with --viewer pathtracer, trace at SCALE times the window's resolution (default 1)")


def enabled(args):
    return getattr(args, "viewer", "tiny") == "newton"


def create_app(args, p, *app_args, **app_kwargs):
    """TinyOpenGL3App, or App for --viewer newton (App needs no renderer.init(); it ignores it). For --viewer
    pathtracer, a TinyOpenGL3App whose renderer path-traces render_scene() (pytinyopengl3's TinyPathTracer, in
    C++ and CUDA; tiny-differentiable-simulator's src/visualizer/opengl/tiny_path_tracer.h).

    With MMP_VIEWER_EGL_DEVICE=N in the environment, pytinyopengl3's window is a headless EGL one on GPU N (in
    EGL's order): screenshots and videos without a display, or off the display's GPU. The path tracer runs on
    CUDA device MMP_PATHTRACER_CUDA_DEVICE (default 0), which must be the window's GPU."""
    if enabled(args):
        return App(*app_args, **app_kwargs)
    import os
    egl_device = os.environ.get("MMP_VIEWER_EGL_DEVICE")
    if egl_device is not None and len(app_args) <= 4:
        app_kwargs.update(windowType=2, renderDevice=int(egl_device))
    if getattr(args, "viewer", "tiny") == "pathtracer":
        if not hasattr(p.TinyGLInstancingRenderer, "enable_path_tracer"):
            raise SystemExit("--viewer pathtracer: this pytinyopengl3 has no TinyPathTracer; build "
                             "tiny-differentiable-simulator's pytinyopengl3 from its branch tiled")
        app_args = list(app_args)
        if app_args:
            app_args[0] = f"{app_args[0]} | path tracer"
        elif "title" in app_kwargs:
            app_kwargs["title"] = f"{app_kwargs['title']} | path tracer"
        app = p.TinyOpenGL3App(*app_args, **app_kwargs)
        enable_path_tracer(app, args, p)
        return app
    return p.TinyOpenGL3App(*app_args, **app_kwargs)


def enable_path_tracer(app, args, p):
    """--viewer pathtracer: app's renderer path-traces render_scene(), and render_scene_tiled() (the tiles of
    mechanical_clock --world-times and yam_tiles: each its camera, rectangle and instances) instead of rasterizing,
    on CUDA device MMP_PATHTRACER_CUDA_DEVICE (default 0: the window's GPU). Does nothing for the other viewers."""
    import os
    if getattr(args, "viewer", "tiny") != "pathtracer":
        return False
    if not hasattr(p.TinyGLInstancingRenderer, "enable_path_tracer"):
        raise SystemExit("--viewer pathtracer: this pytinyopengl3 has no TinyPathTracer; build "
                         "tiny-differentiable-simulator's pytinyopengl3 from its branch tiled")
    app.renderer.enable_path_tracer(True, int(os.environ.get("MMP_PATHTRACER_CUDA_DEVICE", "0")))
    app.renderer.path_tracer.scale = float(getattr(args, "pathtracer_scale", 1.0))
    return True


def create_camera(app, p):
    return Camera() if isinstance(app, App) else p.TinyCamera()


class Camera:
    """TinyCamera's setters, for App. Defaults as TinyCamera's."""

    def __init__(self):
        self.up_axis, self.distance, self.yaw, self.pitch = 1, 20.0, 20.0, 0.0
        self.target = (0.0, 0.0, 0.0)

    def set_camera_up_axis(self, axis):
        self.up_axis = int(axis)

    def set_camera_distance(self, distance):
        self.distance = float(distance)

    def set_camera_yaw(self, degrees):
        self.yaw = float(degrees)

    def set_camera_pitch(self, degrees):
        self.pitch = float(degrees)

    def set_camera_target_position(self, x, y, z):
        self.target = (float(x), float(y), float(z))

    def update(self):
        pass

    def backward(self):
        """Unit vector from the target to the eye, as TinyCamera::update() places the eye."""
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        if self.up_axis == 2:
            return np.array([math.cos(pitch)*math.sin(yaw), -math.cos(pitch)*math.cos(yaw), -math.sin(pitch)])
        return np.array([-math.cos(pitch)*math.sin(yaw), -math.sin(pitch), -math.cos(pitch)*math.cos(yaw)])


#   pytinyopengl3's key codes for the keys that are not plain ASCII.
_TINY_KEYS = {"ESCAPE": 27, "LEFT": 143, "RIGHT": 144, "UP": 145, "DOWN": 146, "PAGEUP": 147, "PAGEDOWN": 148,
              "END": 149, "HOME": 150, "INSERT": 151, "DELETE": 152, "BACKSPACE": 153, "LSHIFT": 154, "RSHIFT": 154,
              "LCTRL": 155, "RCTRL": 155, "LALT": 156, "RALT": 156, "RETURN": 157, "ENTER": 157, "TAB": 158}


class _Window:
    """TinyWindowInterface's calls the demos make, on Newton's pyglet window."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.keyboard_callback = None

    def requested_exit(self):
        return not self.viewer.is_running()

    def set_request_exit(self):
        self.viewer.renderer.close()

    def set_window_title(self, title):
        self.viewer.renderer.set_title(title)

    def get_width(self):
        return self.viewer.renderer.window.get_framebuffer_size()[0]

    def get_height(self):
        return self.viewer.renderer.window.get_framebuffer_size()[1]

    def get_retina_scale(self):
        return self.viewer.ui.dpi_scale if self.viewer.ui else 1.0

    def is_modifier_key_pressed(self, key):
        from pyglet.window import key as keys
        held = {154: (keys.LSHIFT, keys.RSHIFT), 155: (keys.LCTRL, keys.RCTRL), 156: (keys.LALT, keys.RALT)}
        return any(self.viewer.is_key_down(k) for k in held.get(key, ()))

    def get_keyboard_callback(self):
        return self.keyboard_callback

    def set_keyboard_callback(self, callback):
        """callback(key, state): pytinyopengl3's key codes, state 1 pressed and 0 released. Newton's own keys
        (space pauses its viewer, WASD and QE move the camera) keep working."""
        if self.keyboard_callback is None:
            from pyglet.window import key as keys
            names = {getattr(keys, name): code for name, code in _TINY_KEYS.items()}

            def forward(state):
                def handler(symbol, modifiers):
                    code = names.get(symbol, symbol if 32 <= symbol < 127 else None)
                    if self.keyboard_callback is not None and code is not None:
                        self.keyboard_callback(code, state)
                return handler

            self.viewer.renderer.register_key_press(forward(1))
            self.viewer.renderer.register_key_release(forward(0))
        self.keyboard_callback = callback


class _Vbo:
    """What cuda_map_vbo() returns: device addresses of the float4 instance arrays. Reading `colors` or `vertices`
    means the caller writes them, so the next render_scene() passes them on to Newton's buffers: the instances'
    colors, or renderer.register_shape()'s meshes."""

    def __init__(self, app):
        self.app = app
        self.positions = app.positions.ptr
        self.orientations = app.orientations.ptr
        self.num_instances = len(app.positions)

    @property
    def colors(self):
        self.app.colors_written = True
        return self.app.colors.ptr

    @property
    def vertices(self):
        self.app.vertices_written = True
        return self.app.vertex_buffer().ptr


class _Renderer:
    """TinyGLInstancingRenderer's calls, as App's `renderer`."""

    def __init__(self, app):
        self.app = app

    def init(self):
        pass

    def set_camera(self, camera):
        self.app.set_camera(camera)

    def get_active_camera(self):
        return self.app.camera

    def update_camera(self, up_axis=None):
        """Like TinyGLInstancingRenderer.update_camera(), which sets the camera's up axis and resets the projection
        every frame: back to the default depth range, which demos then widen through projection_matrix."""
        if up_axis is not None:
            self.app.set_up_axis(up_axis)
        self.app.reset_depth_range()

    @property
    def projection_matrix(self):
        return [float(v) for v in np.asarray(self.app.viewer.camera.get_projection_matrix()).ravel()]

    @projection_matrix.setter
    def projection_matrix(self, matrix):
        """Only the depth range is taken: near and far of an OpenGL perspective matrix (column-major)."""
        m10, m14 = float(matrix[10]), float(matrix[14])
        camera = self.app.viewer.camera
        camera.near, camera.far = m14 / (m10 - 1), m14 / (m10 + 1)

    @property
    def view_matrix(self):
        return [float(v) for v in np.asarray(self.app.viewer.camera.get_view_matrix()).ravel()]

    def get_screen_width(self):
        return self.app.window.get_width()

    def get_screen_height(self):
        return self.app.window.get_height()

    def register_texture(self, texels, width, height, flip=True):
        return self.app.register_texture(texels, width, height, flip)

    def register_shape(self, vertices, indices, textureIndex=-1, double_sided=True):
        v = np.asarray(vertices, np.float32).reshape(-1, 9)    # x y z w, normal, uv
        return self.app.add_shape(v[:, :3], indices, v[:, 4:7], v[:, 7:9], textureIndex, double_sided, deformable=True)

    def get_shape_vertex_offsets(self):
        return self.app.get_shape_vertex_offsets()

    def register_graphics_instances(self, shape, positions, orientations, colors, scalings, opacity=1.0, rebuild=True):
        return self.app.add_instances(shape, positions, orientations, colors, scalings, opacity)

    def register_graphics_instance(self, shape, position, orientation, color, scaling, opacity=1.0, rebuild=True):
        return self.app.add_instances(shape, [position], [orientation], [color], [scaling], opacity)[0]

    def get_total_num_instances(self):
        return len(self.app.instance_shape)

    def write_single_instance_transform_to_cpu(self, position, orientation, instance):
        self.app.build()
        self.app.host_positions[instance] = _row(position, 3)
        self.app.host_orientations[instance] = _row(orientation, 4)

    def write_instance_transforms_to_cpu(self, instances, positions, orientations):
        """Many instances' transforms at once: (n,) ids, (n, 3) positions, (n, 4) orientations."""
        self.app.build()
        instances = np.asarray(instances, np.int64)
        self.app.host_positions[instances] = np.asarray(positions, np.float32).reshape(-1, 3)
        self.app.host_orientations[instances] = np.asarray(orientations, np.float32).reshape(-1, 4)

    def get_internal_instance_indices(self, instances):
        """Each instance's slot in the buffer cuda_map_vbo() hands out (pytinyopengl3's order, by shape)."""
        self.app.build()
        return self.app.slot[np.asarray(instances, np.int64)].astype(np.int32)

    def write_transforms(self):
        self.app.write_transforms()

    def draw_line(self, start, end, color, width=1.0):
        self.app.lines.append((_row(start, 3), _row(end, 3), _row(color, 3)))

    def render_scene(self):
        self.app.render_scene()


def _row(value, n):
    """A pytinyopengl3 vector or quaternion (x, y, z[, w] attributes), or a plain sequence, as n floats."""
    if hasattr(value, "x"):
        return (value.x, value.y, value.z, value.w)[:n] if n == 4 else (value.x, value.y, value.z)[:n]
    return tuple(float(v) for v in value)[:n]


def _rows(values, n):
    #   The demos often pass one vector object many times ([v] * count): convert each object once.
    seen, rows = {}, np.empty((len(values), n), np.float32)
    for i, value in enumerate(values):
        row = seen.get(id(value))
        if row is None:
            row = seen[id(value)] = _row(value, n)
        rows[i] = row
    return rows


def _texture_tile(image, uvs):
    """The part of a texture that a mesh's UVs cover, and the UVs remapped to it. log_mesh() gives every mesh a
    texture of its own: a tile each keeps a texture that many meshes share (piper_pick.py's material atlas) at about
    one copy's worth of GPU memory. A margin of padding stays around the UVs, for filtering and mipmaps."""
    h, w = image.shape[:2]
    size = np.array([w, h])
    pad = max(2, round(.01 * size.max()))
    lo = np.maximum(np.floor(uvs.min(axis=0) * size).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(uvs.max(axis=0) * size).astype(int) + pad, size)
    #   v counts up from the image's bottom row, the rows down from its top.
    tile = np.ascontiguousarray(image[h - hi[1]:h - lo[1], lo[0]:hi[0]])
    return tile, ((uvs * size - lo) / (hi - lo)).astype(np.float32)


def _scale_fog_with_scene():
    """Newton's shape shader fogs from 20 to 200 units from the camera: right for metre-sized robot scenes, but
    these demos are hundreds of units across and would vanish in it. Scale both distances by the shadow map's
    extent, which App sizes to the view; at Newton's default extent, 10, the fog is as before. This changes this
    process's copy of the shader source (Newton compiles it when the viewer opens, and its transparent variant
    later), not the installed file.

    Newton no longer passes the extent to this shader (its shadow_extents uniform went in Newton #4672), so it is
    read back from light_space_matrix, an orthographic projection over -extent..extent times the light's rigid
    view: the matrix's first row, without translation, has length 1 / extent. Before the first shadow pass that
    matrix is the identity; the max() keeps the fog then where Newton puts it, never closer."""
    import re
    from newton._src.viewer.gl import shaders
    source = shaders.shape_fragment_shader
    if "fog_scale" in source:
        return
    if not re.search(r"uniform\s+mat4\s+light_space_matrix\s*;", source):
        warnings.warn("newton_viewer: Newton's shape shader has no light_space_matrix; large scenes may fade into "
                      "its fog")
        return
    source, count = re.subn(r"float\s+fog_start\s*=\s*20\.0;\s*float\s+fog_end\s*=\s*200\.0;",
                            "float fog_scale = max(0.1 / length(vec3(light_space_matrix[0][0], "
                            "light_space_matrix[1][0], light_space_matrix[2][0])), 1.0);\n"
                            "    float fog_start = 20.0 * fog_scale;\n"
                            "    float fog_end = 200.0 * fog_scale;", source)
    if count != 1:
        warnings.warn("newton_viewer: unrecognized fog in Newton's shape shader; large scenes may fade into it")
        return
    shaders.shape_fragment_shader = source


def _kernels():
    import warp as wp

    @wp.kernel
    def pack(positions: wp.array(dtype=wp.vec4), orientations: wp.array(dtype=wp.vec4),
             xforms: wp.array(dtype=wp.transform)):
        i = wp.tid()
        p = positions[i]
        q = orientations[i]
        xforms[i] = wp.transform(wp.vec3(p[0], p[1], p[2]), wp.quat(q[0], q[1], q[2], q[3]))

    @wp.kernel
    def rgb(colors: wp.array(dtype=wp.vec4), out: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        c = colors[i]
        out[i] = wp.vec3(c[0], c[1], c[2])

    @wp.kernel
    def unpack(vertices: wp.array(dtype=float), first: int, points: wp.array(dtype=wp.vec3),
               normals: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        v = 9 * (first + i)     # x y z w, normal, u v
        points[i] = wp.vec3(vertices[v], vertices[v + 1], vertices[v + 2])
        normals[i] = wp.vec3(vertices[v + 4], vertices[v + 5], vertices[v + 6])

    return pack, rgb, unpack


class App:
    """TinyOpenGL3App's calls, drawn by Newton's ViewerGL. See the module docstring."""

    #   Newton's viewer falls back to uploading every frame's transforms from host memory without interop.
    INTEROP_ERROR = ("CUDA-OpenGL interop is unavailable, so Newton's viewer would copy the transforms through host "
                     "memory every frame. Run its OpenGL on the CUDA GPU (on a hybrid laptop: "
                     "__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia), or use --viewer tiny.")

    def __init__(self, title="pytinyopengl3", width=1024, height=768, *unused_args, device="cuda:0", **unused_kwargs):
        import warp as wp
        import newton.viewer
        self.wp = wp
        #   OpenGL renders on GPU 0 in these demos, as with pytinyopengl3: other GPUs' transforms are copied there.
        self.device = wp.get_device(device)
        interop = newton.viewer.ViewerGL.CudaInterop
        _scale_fog_with_scene()
        with wp.ScopedDevice(self.device):
            self.viewer = newton.viewer.ViewerGL(width=width, height=height, vsync=False,
                                                 enable_cuda_interop=interop.INSTANCES | interop.STATIC_MESH)
        self.viewer.renderer.set_title(f"{title} | Newton viewer")
        #   Newton's spotlight lights a cone from 20 units beside the camera, for metre-sized scenes: from where these
        #   demos' cameras stand it would light a disc of the scene. The sun lights all of it, with shadows.
        self.viewer.renderer.spotlight_enabled = False
        #   The demos write the instance arrays on CUDA's legacy default stream, or on a world's (blocking) stream:
        #   on the legacy stream, this app's and Newton's GPU work is ordered after those writes, and later writes
        #   after it, as pytinyopengl3's map and unmap order OpenGL's.
        self.stream = wp.Stream(self.device, cuda_stream=None)
        self.window, self.renderer = _Window(self.viewer), _Renderer(self)
        self.pack_kernel, self.rgb_kernel, self.unpack_kernel = _kernels()
        self.camera, self.standback = None, 1.0
        self.shapes, self.textures = [], []
        self.instance_shape, self.instance_rows = [], []    # per instance, in registration order
        self.built = False
        self.colors_written = False
        self.vertices, self.vertices_written = None, False
        self.lines, self.had_lines = [], False
        self.frames, self.in_frame = 0, False
        self.png, self.recorders = None, []
        import video_capture
        video_capture.set_frame_source(self)

    # -- pytinyopengl3's app calls -----------------------------------------------------------------------------

    def set_vsync(self, enabled):
        self.viewer.vsync = bool(enabled)
        return True

    def set_up_axis(self, axis):
        self.viewer.camera.up_axis = int(axis)
        if self.camera is not None and self.camera.up_axis != int(axis):
            self.camera.up_axis = int(axis)     # as pytinyopengl3 does: the eye moves around the new axis
            self.set_camera(self.camera)

    def set_background_color(self, red, green, blue):
        """Newton's sky stays: its lighting is set up for it."""

    def draw_grid(self, *unused):
        pass

    def draw_text_3d(self, *unused):
        pass

    def register_cube_shape(self, hx=1.0, hy=1.0, hz=1.0, textureIndex=-1, textureScaling=1.0):
        import newton
        box = newton.Mesh.create_box(hx, hy, hz, compute_inertia=False)
        return self.add_shape(box.vertices, box.indices, box.normals, box.uvs * textureScaling, textureIndex)

    def register_graphics_unit_sphere_shape(self, lod=None, textureId=-1):
        """A sphere of diameter 1, as pytinyopengl3's. Without a texture its default one shows the rotation; here
        Newton's checker material does: at this size its squares are the sphere's octants."""
        import newton
        sphere = newton.Mesh.create_sphere(0.5, compute_inertia=False)
        return self.add_shape(sphere.vertices, sphere.indices, sphere.normals, sphere.uvs, textureId,
                              checker=textureId < 0)

    def cuda_map_vbo(self, verbose=False):
        self.build()
        return _Vbo(self)

    def cuda_unmap_vbo(self):
        pass

    def get_shape_vertex_offsets(self):
        """Each shape's first vertex in the vertex buffer _Vbo.vertices points to: pytinyopengl3's layout, nine
        floats a vertex (x y z w, normal, u v), shapes in registration order."""
        counts = [len(shape["points"]) for shape in self.shapes]
        return [int(v) for v in np.concatenate(([0], np.cumsum(counts)))[:-1]]

    def vertex_buffer(self):
        if self.vertices is None:
            self.build()
            rows = [np.column_stack((s["points"], np.ones(len(s["points"])), s["normals"], s["uvs"])) for s in self.shapes]
            self.vertices = self.wp.array(np.concatenate(rows).astype(np.float32).ravel(), dtype=float, device=self.device)
        return self.vertices

    def dump_next_frame_to_png(self, filename="image.png", render_to_texture=True, width=-1, height=-1):
        self.png = filename

    def swap_buffer(self):
        """Draws the frame - the scene, any draw_line() lines, Newton's panels - and presents it."""
        v = self.viewer
        with self.wp.ScopedStream(self.stream):
            if not self.in_frame:
                v.begin_frame(self.frames / 60.0)
            if self.lines or self.had_lines:
                self.log_lines()
            v.end_frame()
            self.in_frame = False
            self.frames += 1
            if not v.is_running() or not (self.png or self.recorders):
                return
            pixels = v.get_frame().numpy()      # the 3D view, without the panels
        if self.png:
            from PIL import Image
            Image.fromarray(pixels).save(self.png)
            self.png = None
        for recorder in self.recorders:
            recorder.write_pixels(pixels, pixels.shape[1], pixels.shape[0], channels=3)
        self.recorders = []

    def capture_after_present(self, recorder):
        """video_capture.VideoRecorder.capture(): this frame is drawn in swap_buffer(), so it is read back there."""
        self.recorders.append(recorder)

    # -- the scene -----------------------------------------------------------------------------------------------

    def register_texture(self, texels, width, height, flip=True):
        image = np.asarray(texels, np.uint8).reshape(height, width, -1)
        #   Newton takes rows top-down; pytinyopengl3's flip=True means the rows were given top-down.
        self.textures.append(np.ascontiguousarray(image if flip else image[::-1]))
        return len(self.textures) - 1

    def add_shape(self, points, indices, normals, uvs, texture=-1, double_sided=True, checker=False, deformable=False):
        """deformable: renderer.register_shape()'s meshes, whose vertices a demo may write (_Vbo.vertices)."""
        if self.built:
            raise RuntimeError("--viewer newton: register every shape before the first frame")
        textured = 0 <= texture < len(self.textures)
        self.shapes.append(dict(points=np.asarray(points, np.float32), indices=np.asarray(indices, np.int32).ravel(),
                                normals=np.asarray(normals, np.float32), uvs=np.asarray(uvs, np.float32),
                                texture=self.textures[texture] if textured else None, double_sided=double_sided,
                                material=(.6, 0.0, 1.0 if checker else 0.0, 1.0 if textured else 0.0),
                                deformable=deformable))
        return len(self.shapes) - 1

    def add_instances(self, shape, positions, orientations, colors, scalings, opacity=1.0):
        if self.built:
            raise RuntimeError("--viewer newton: register every instance before the first frame")
        n = len(positions)
        first = len(self.instance_shape)
        self.instance_shape += [shape] * n
        self.instance_rows.append((_rows(positions, 3), _rows(orientations, 4), _rows(colors, 3), _rows(scalings, 3),
                                   np.full(n, opacity, np.float32)))
        return list(range(first, first + n))

    def build(self):
        """Lay the instances out as pytinyopengl3 does, log the meshes and the first instances (with their colors
        and materials: later frames pass only transforms)."""
        if self.built:
            return
        self.built = True
        wp, v, d = self.wp, self.viewer, self.device
        if not self.instance_rows:
            raise RuntimeError("--viewer newton: the scene has no instances")
        #   Host rows stay in registration order: write_single_instance_transform_to_cpu() takes that index.
        self.host_positions, self.host_orientations, colors, scales, opacities = (
            np.concatenate(column) for column in zip(*self.instance_rows))
        shape_of = np.asarray(self.instance_shape)
        #   pytinyopengl3's buffer: every shape's instances together, shapes in the order they were registered.
        order = np.argsort(shape_of, kind="stable")
        self.slot = np.empty(len(order), np.int64)
        self.slot[order] = np.arange(len(order))
        colors, scales, opacities = colors[order], scales[order], opacities[order]
        n = len(order)
        self.positions = wp.empty(n, dtype=wp.vec4, device=d)
        self.orientations = wp.empty(n, dtype=wp.vec4, device=d)
        self.colors = wp.array(np.column_stack((colors, opacities)), dtype=wp.vec4, device=d)
        self.rgb = wp.empty(n, dtype=wp.vec3, device=d)
        self.xforms = wp.empty(n, dtype=wp.transform, device=d)
        self.scales = wp.array(scales, dtype=wp.vec3, device=d)
        self.write_transforms()
        starts = np.concatenate(([0], np.cumsum(np.bincount(shape_of, minlength=len(self.shapes)))))
        self.batches = [(f"/mmp/instances_{s}", f"/mmp/shapes/{s}", int(starts[s]), int(starts[s + 1]))
                        for s in range(len(self.shapes)) if starts[s + 1] > starts[s]]

        def array(values, dtype, device=d):
            return wp.array(np.ascontiguousarray(values, np.float32), dtype=dtype, device=device)

        drawn = [self.shapes[shape_of[order[a]]] for _, _, a, _ in self.batches]
        users = {}
        for shape in drawn:
            if shape["texture"] is not None:
                users[id(shape["texture"])] = users.get(id(shape["texture"]), 0) + 1
        for shape in drawn:
            #   A shared texture in tiles, unless a mesh's UVs repeat it.
            uvs = shape["uvs"]
            if shape["texture"] is not None and users[id(shape["texture"])] > 1 and len(uvs) \
                    and uvs.min() >= 0 and uvs.max() <= 1:
                shape["texture"], shape["uvs"] = _texture_tile(shape["texture"], uvs)

        with warnings.catch_warnings(), wp.ScopedStream(self.stream):
            warnings.filterwarnings("error", "CUDA-OpenGL interoperability is unavailable")
            try:
                self.pack()
                for (name, mesh, a, b), shape in zip(self.batches, drawn):
                    shape.update(name=mesh, points_gpu=array(shape["points"], wp.vec3), uvs_gpu=array(shape["uvs"], wp.vec2),
                                 normals_gpu=array(shape["normals"], wp.vec3),
                                 indices_gpu=wp.array(shape["indices"], dtype=wp.int32, device=d))
                    self.log_mesh(shape)
                    v.log_instances(name, mesh, self.xforms[a:b], self.scales[a:b], array(colors[a:b], wp.vec3, "cpu"),
                                    array(np.tile(shape["material"], (b - a, 1)), wp.vec4, "cpu"),
                                    opacities=None if (opacities[a:b] >= 1).all() else
                                    array(opacities[a:b], wp.float32, "cpu"))
            except RuntimeWarning as error:
                raise RuntimeError(self.INTEROP_ERROR) from error

    def log_mesh(self, shape):
        #   A prototype only: hidden, or it is also drawn itself, at the origin.
        self.viewer.log_mesh(shape["name"], shape["points_gpu"], shape["indices_gpu"], normals=shape["normals_gpu"],
                             uvs=shape["uvs_gpu"], texture=shape["texture"], hidden=True,
                             backface_culling=not shape["double_sided"])

    def write_transforms(self):
        """The host-side transforms (registration's, or write_single_instance_transform_to_cpu()'s) to the GPU."""
        if not self.built:
            return
        n = len(self.slot)
        positions = np.zeros((n, 4), np.float32)
        orientations = np.empty((n, 4), np.float32)
        positions[self.slot, :3] = self.host_positions
        orientations[self.slot] = self.host_orientations
        self.positions.assign(positions)
        self.orientations.assign(orientations)

    def pack(self):
        """Body poses to instance transforms, on the GPU."""
        wp = self.wp
        wp.launch(self.pack_kernel, dim=len(self.xforms), inputs=[self.positions, self.orientations],
                  outputs=[self.xforms], device=self.device)
        if self.colors_written:
            wp.launch(self.rgb_kernel, dim=len(self.rgb), inputs=[self.colors], outputs=[self.rgb], device=self.device)

    def render_scene(self):
        self.build()
        v, wp = self.viewer, self.wp
        with wp.ScopedStream(self.stream):
            if not self.in_frame:
                v.begin_frame(self.frames / 60.0)
                self.in_frame = True
            self.pack()
            if self.vertices_written:
                #   The written vertices back into the meshes, GPU to GPU.
                for offset, shape in zip(self.get_shape_vertex_offsets(), self.shapes):
                    if shape["deformable"] and "name" in shape:
                        wp.launch(self.unpack_kernel, dim=len(shape["points"]), inputs=[self.vertices, offset],
                                  outputs=[shape["points_gpu"], shape["normals_gpu"]], device=self.device)
                        self.log_mesh(shape)
            for name, mesh, a, b in self.batches:
                v.log_instances(name, mesh, self.xforms[a:b], self.scales[a:b],
                                self.rgb[a:b] if self.colors_written else None, None)
        self.colors_written = self.vertices_written = False

    def log_lines(self):
        wp = self.wp
        if self.lines:
            starts, ends, colors = (wp.array(np.asarray(column, np.float32), dtype=wp.vec3, device=self.device)
                                    for column in zip(*self.lines))
            self.viewer.log_lines("/mmp/lines", starts, ends, colors)
        else:
            self.viewer.log_lines("/mmp/lines", None, None, None)
        self.had_lines, self.lines = bool(self.lines), []

    # -- camera --------------------------------------------------------------------------------------------------

    def set_camera(self, camera):
        """Newton's camera on the same target and view direction, standing back by the ratio of the two cameras'
        view heights. Also sizes the sun's shadow map to the view, the first time."""
        if not isinstance(camera, Camera):
            raise TypeError("--viewer newton needs newton_viewer.Camera (create_camera()): pytinyopengl3's "
                            "TinyCamera cannot be read back")
        newton_camera = self.viewer.camera
        newton_camera.up_axis = camera.up_axis
        self.standback = 1.0 / math.tan(math.radians(newton_camera.fov / 2))    # TinyCamera: 90 degrees
        target = np.asarray(camera.target)
        front = -camera.backward()
        position = target - front * camera.distance * self.standback
        #   As Newton's Camera._set_orientation_from_direction(): pitch up the up axis, yaw in the plane across it.
        sine, cosine = {0: (2, 1), 1: (2, 0), 2: (1, 0)}[camera.up_axis]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, front[camera.up_axis]))))
        yaw = math.degrees(math.atan2(front[sine], front[cosine]))
        self.viewer.set_camera(position, pitch=pitch, yaw=yaw)
        newton_camera.set_pivot(target)
        if self.camera is None:
            #   The shadow map is centred on the camera: reach past the target, by about what the view frames there.
            self.viewer.renderer.shadow_extents = max(10.0, camera.distance * (self.standback + 1))
        self.camera = camera
        self.reset_depth_range()

    def reset_depth_range(self):
        """TinyCamera's depth range (0.01 to 1000), out to where it reaches from where Newton's camera stands."""
        self.viewer.camera.near, self.viewer.camera.far = 0.01, 1000.0 * self.standback

    # -- picking.MousePicker -------------------------------------------------------------------------------------

    def install_picker(self, picker):
        """Right-drag runs the picker; the other buttons keep Newton's camera controls. The picker gets pyglet's
        window coordinates (y up), which world_ray() takes."""
        import pyglet
        right = pyglet.window.mouse.RIGHT
        viewer = self.viewer

        def press(x, y, button, modifiers):
            if button == right and not viewer.gui.should_ignore_mouse_input():    # not on a panel
                picker.mouse = (x, y)
                picker._pick(x, y)

        def drag(x, y, dx, dy, buttons, modifiers):
            picker.mouse = (x, y)

        def release(x, y, button, modifiers):
            if button == right:
                picker.release()

        viewer.renderer.register_mouse_press(press)
        viewer.renderer.register_mouse_drag(drag)
        viewer.renderer.register_mouse_release(release)

    def world_ray(self, x, y, length):
        """(origin, far point) of the ray through pyglet window coordinates x, y."""
        window = self.viewer.renderer.window
        (w, h), (fw, fh) = window.get_size(), window.get_framebuffer_size()
        origin, direction = self.viewer.camera.get_world_ray(x * fw / max(w, 1), y * fh / max(h, 1))
        origin = [float(v) for v in origin]
        return origin, [o + float(d) * length for o, d in zip(origin, direction)]
