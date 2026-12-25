"""Self-contained pytinyopengl3 viewer, camera, picking, and optional ImGui overlay helpers."""

import argparse
import math
import os
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from metamorphysics import robots


def asset(name):
    """Locate an example asset locally or via metamorphysics.robots data paths."""
    local = Path(__file__).resolve().parent / "assets" / name
    if local.exists():
        return local
    try:
        return Path(robots.find_file(name))
    except FileNotFoundError:
        return local


def tiny_viewer():
    if find_spec("metamorphysics.pytinyopengl3") is not None:
        from metamorphysics import pytinyopengl3

        return pytinyopengl3
    if find_spec("pytinyopengl3") is not None:
        import pytinyopengl3

        return pytinyopengl3
    raise SystemExit(
        "No pytinyopengl3 viewer found. Rebuild metamorphysics with -DMMP_BUILD_TDS=ON "
        "or run with --check."
    )


def _positive_pixels(value):
    try:
        pixels = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("screen size must be a positive integer") from exc
    if pixels < 1:
        raise argparse.ArgumentTypeError("screen size must be a positive integer")
    return pixels


def add_window_arguments(parser, width=1120, height=760):
    parser.add_argument(
        "--screen-width",
        "--width",
        dest="screen_width",
        type=_positive_pixels,
        default=width,
        metavar="PIXELS",
        help=f"initial viewer window width (default {width})",
    )
    parser.add_argument(
        "--screen-height",
        "--height",
        dest="screen_height",
        type=_positive_pixels,
        default=height,
        metavar="PIXELS",
        help=f"initial viewer window height (default {height})",
    )


def window_kwargs(args, width=1120, height=760):
    return dict(
        width=getattr(args, "screen_width", width),
        height=getattr(args, "screen_height", height),
    )


def _gl_cuda_device():
    """Return the CUDA device backing the current OpenGL context, or 0."""
    try:
        import ctypes as ct

        driver = ct.CDLL("libcuda.so.1")
        driver.cuInit(0)
        count = ct.c_uint(0)
        devices = (ct.c_int * 8)()
        # CU_GL_DEVICE_LIST_ALL = 1
        if driver.cuGLGetDevices_v2(ct.byref(count), devices, 8, 1) == 0 and count.value > 0:
            return int(devices[0])
    except Exception:
        pass
    return 0


def create_app(args, p, *app_args, **app_kwargs):
    """Create a TinyOpenGL3App with optional headless EGL and TinyPathTracer support."""
    egl_device = os.environ.get("MMP_VIEWER_EGL_DEVICE")
    if egl_device is not None and len(app_args) <= 4:
        app_kwargs.update(windowType=2, renderDevice=int(egl_device))
    if getattr(args, "viewer", "tiny") == "pathtracer":
        if not hasattr(p.TinyGLInstancingRenderer, "enable_path_tracer"):
            raise SystemExit(
                "--viewer pathtracer: this pytinyopengl3 was built without TinyPathTracer"
            )
        app_args = list(app_args)
        if app_args:
            app_args[0] = f"{app_args[0]} | path tracer"
        elif "title" in app_kwargs:
            app_kwargs["title"] = f"{app_kwargs['title']} | path tracer"
        app = p.TinyOpenGL3App(*app_args, **app_kwargs)
        env_dev = os.environ.get("MMP_PATHTRACER_CUDA_DEVICE")
        pt_device = int(env_dev) if env_dev is not None else _gl_cuda_device()
        app.renderer.enable_path_tracer(True, pt_device)
        app.renderer.path_tracer.scale = float(getattr(args, "pathtracer_scale", 1.0))
        args._pathtracer_cuda_device = pt_device
        return app
    return p.TinyOpenGL3App(*app_args, **app_kwargs)


def update_camera(app, up_axis, scale):
    """Scale the clipping planes as well as camera placement (including picking)."""
    app.renderer.update_camera(up_axis)
    if scale == 1:
        return
    projection = list(app.renderer.projection_matrix)
    near = projection[14] / (projection[10] - 1) * scale
    far = projection[14] / (projection[10] + 1) * scale
    projection[10] = -(far + near) / (far - near)
    projection[14] = -2 * far * near / (far - near)
    app.renderer.projection_matrix = projection


# --- Mouse picking & camera navigation --------------------------------------------------------


def _matrix(flat):
    """OpenGL hands back column-major 16-float matrices."""
    return [[flat[col * 4 + row] for col in range(4)] for row in range(4)]


def _inverse(matrix):
    """Invert a 4x4 matrix with partial-pivot Gauss-Jordan elimination."""
    rows = [list(row) + [float(i == j) for j in range(4)] for i, row in enumerate(matrix)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) < 1e-15:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v / scale for v in rows[col]]
        for i in range(4):
            if i != col:
                scale = rows[i][col]
                rows[i] = [a - scale * b for a, b in zip(rows[i], rows[col])]
    return [row[4:] for row in rows]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def _norm(v):
    return math.sqrt(_dot(v, v))


class MousePicker:
    """Right-button picking plus orbit/eye-look, pan, and zoom camera controls."""

    LEFT, MIDDLE, RIGHT = 0, 1, 2
    ORBIT_SPEED = 0.4
    LOOK_SIGN = (-1, -1)
    ZOOM_STEP = 1.1
    ZOOM_DRAG = 0.005
    MIN_DISTANCE = 1.0

    def __init__(self, app, world, p, camera, ray_length=10000.0, scale=1.0):
        self.app = app
        self.world = world
        self.p = p
        self.camera = camera
        self.scale = scale
        self.ray_length = ray_length * scale
        self.mouse = (0, 0)
        self._orbiting = False
        self._panning = False
        self._zooming = False
        self._last = (0, 0)
        self._yaw, self._pitch, self._distance = 0.0, 0.0, 40.0
        self.look_from_eye = False
        app.window.set_mouse_button_callback(self._on_button)
        app.window.set_mouse_move_callback(self._on_move)
        app.window.set_wheel_callback(self._on_wheel)

    def set_camera_state(self, yaw, pitch, distance):
        self._yaw, self._pitch, self._distance = yaw, pitch, distance

    def _ray(self, x, y):
        cam = self.app.renderer.get_active_camera()
        w = float(self.app.renderer.get_screen_width())
        h = float(self.app.renderer.get_screen_height())
        if w <= 0 or h <= 0:
            return None
        projection = _matrix(self.app.renderer.projection_matrix)
        view_columns = list(zip(*_matrix(cam.get_camera_view_matrix())))
        inv = _inverse([[_dot(row, col) for col in view_columns] for row in projection])
        if inv is None:
            return None
        ndc_x = 2.0 * (x / w) - 1.0
        ndc_y = 1.0 - 2.0 * (y / h)

        def unproject(ndc_z):
            v = [_dot(row, [ndc_x, ndc_y, ndc_z, 1.0]) for row in inv]
            return None if abs(v[3]) < 1e-12 else [q / v[3] for q in v[:3]]

        near, far = unproject(-1.0), unproject(1.0)
        if near is None or far is None:
            return None
        d = _subtract(far, near)
        n = _norm(d)
        if n < 1e-9:
            return None
        return near, [a + b / n * self.ray_length for a, b in zip(near, d)]

    def _modifier(self):
        window = self.app.window
        return window.is_modifier_key_pressed(self.p.TINY_KEY_CONTROL) or (
            window.is_modifier_key_pressed(self.p.TINY_KEY_ALT)
        )

    def _on_button(self, button, state, x, y):
        self.mouse = (x, y)
        self._last = (x, y)
        if button == self.RIGHT:
            if state and self._modifier():
                self._zooming = True
            elif state:
                self._pick(x, y)
            else:
                self._zooming = False
                self.release()
        elif button == self.MIDDLE:
            self._panning = bool(state)
        elif button == self.LEFT:
            self._orbiting = bool(state)

    def _on_move(self, x, y):
        dx, dy = x - self._last[0], y - self._last[1]
        if self._orbiting and self.look_from_eye:
            self._look(dx, dy)
        elif self._orbiting:
            self._yaw += dx * self.ORBIT_SPEED
            self._pitch = max(-89.0, min(89.0, self._pitch - dy * self.ORBIT_SPEED))
            self.camera.set_camera_yaw(self._yaw)
            self.camera.set_camera_pitch(self._pitch)
            self.app.renderer.set_camera(self.camera)
        if self._panning:
            self._pan(dx, dy)
        if self._zooming:
            self._set_distance(self._distance * math.exp(-(dx + dy) * self.ZOOM_DRAG))
        self._last = (x, y)
        self.mouse = (x, y)

    def _look(self, dx, dy):
        view = _matrix(self.camera.get_camera_view_matrix())
        eye = [-sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)]
        self._yaw += self.LOOK_SIGN[0] * dx * self.ORBIT_SPEED
        self._pitch = max(-89.0, min(89.0, self._pitch + self.LOOK_SIGN[1] * dy * self.ORBIT_SPEED))
        self.camera.set_camera_yaw(self._yaw)
        self.camera.set_camera_pitch(self._pitch)
        view = _matrix(self.camera.get_camera_view_matrix())
        back = view[2][:3]
        self.camera.set_camera_target_position(*[e - b * self._distance for e, b in zip(eye, back)])
        self.app.renderer.set_camera(self.camera)

    def _on_wheel(self, dx, dy):
        self._set_distance(self._distance * (1.0 / self.ZOOM_STEP if dy > 0 else self.ZOOM_STEP))

    def _set_distance(self, distance):
        self._distance = max(self.MIN_DISTANCE * self.scale, distance)
        self.camera.set_camera_distance(self._distance)
        self.app.renderer.set_camera(self.camera)

    def _pan(self, dx, dy):
        view = _matrix(self.camera.get_camera_view_matrix())
        right, up, back = view[0][:3], view[1][:3], view[2][:3]
        eye = [-sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)]
        target = [e - b * self._distance for e, b in zip(eye, back)]
        height = float(self.app.renderer.get_screen_height())
        focal = _matrix(self.app.renderer.projection_matrix)[1][1]
        if height <= 0 or abs(focal) < 1e-9:
            return
        per_pixel = 2.0 * self._distance / (focal * height)
        target = [t - (a * dx - b * dy) * per_pixel for t, a, b in zip(target, right, up)]
        self.camera.set_camera_target_position(*target)
        self.app.renderer.set_camera(self.camera)

    def _pick(self, x, y):
        pass

    def release(self):
        pass


class FlyCamera:
    """WASD/QE flight for a pytinyopengl3 window."""

    ESCAPE = 27
    FLY_ACCELERATION = 0.8
    FLY_TOP_SPEED = 0.8
    FLY_COAST = 0.15

    def __init__(self, *, app, g, camera, picker, up_axis=2):
        self.up_axis = up_axis
        self.app = app
        self.g = g
        self._camera = camera
        self._picker = picker
        self.keys = set()
        self.escape = False
        self.last_fly = time.perf_counter()
        self.fly_velocity = np.zeros(3)
        self.app.window.set_keyboard_callback(self.on_key)

    def on_key(self, key, state):
        if key == self.ESCAPE and state:
            self.escape = True
        (self.keys.add if state else self.keys.discard)(chr(key).lower() if 0 < key < 128 else key)

    def fly(self):
        now = time.perf_counter()
        dt, self.last_fly = min(now - self.last_fly, 0.1), now
        push = np.array(
            [
                ("d" in self.keys) - ("a" in self.keys),
                ("w" in self.keys) - ("s" in self.keys),
                ("e" in self.keys) - ("q" in self.keys),
            ],
            dtype=float,
        )
        scale = self._picker._distance
        for axis in range(3):
            if push[axis]:
                braking = 2.0 if push[axis] * self.fly_velocity[axis] < 0 else 1.0
                self.fly_velocity[axis] += push[axis] * braking * self.FLY_ACCELERATION * scale * dt
            else:
                self.fly_velocity[axis] *= math.exp(-dt / self.FLY_COAST)
        top = self.FLY_TOP_SPEED * scale * (
            2.5 if self.app.window.is_modifier_key_pressed(self.g.TINY_KEY_SHIFT) else 1.0
        )
        speed = np.linalg.norm(self.fly_velocity)
        if speed > top:
            self.fly_velocity *= top / speed
        if speed < 1e-4 * scale and not push.any():
            self.fly_velocity[:] = 0.0
            return
        view = _matrix(self._camera.get_camera_view_matrix())
        right, back = np.array(view[0][:3]), np.array(view[2][:3])
        eye = -np.array([sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)])
        v = self.fly_velocity
        move = (right * v[0] - back * v[1] + np.eye(3)[self.up_axis] * v[2]) * dt
        target = eye - back * scale + move
        self._camera.set_camera_target_position(*[float(c) for c in target])
        self.app.renderer.set_camera(self._camera)


# --- Optional Dear ImGui overlay --------------------------------------------------------------


def _imgui_key_map(imgui, tiny):
    keys = {
        getattr(tiny, "TINY_KEY_" + name): getattr(imgui.Key, key)
        for name, key in (
            ("TAB", "tab"),
            ("LEFT_ARROW", "left_arrow"),
            ("RIGHT_ARROW", "right_arrow"),
            ("UP_ARROW", "up_arrow"),
            ("DOWN_ARROW", "down_arrow"),
            ("PAGE_UP", "page_up"),
            ("PAGE_DOWN", "page_down"),
            ("HOME", "home"),
            ("END", "end"),
            ("INSERT", "insert"),
            ("DELETE", "delete"),
            ("BACKSPACE", "backspace"),
            ("SPACE", "space"),
            ("ESCAPE", "escape"),
            ("RETURN", "enter"),
        )
    }
    keys.update({ord(c): getattr(imgui.Key, c) for c in "abcdefghijklmnopqrstuvwxyz"})
    keys.update({ord(c): getattr(imgui.Key, "_" + c) for c in "0123456789"})
    return keys


class TinyImGui:
    """Dear ImGui (imgui_bundle) overlay for a pytinyopengl3 window."""

    def __init__(self, app, tiny):
        if sys.platform.startswith("linux"):
            os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
        from imgui_bundle import imgui

        self.imgui = imgui
        self.app, self.window, self.tiny = app, app.window, tiny
        if not hasattr(self.window, "get_keyboard_callback"):
            raise RuntimeError(
                "This pytinyopengl3 cannot chain input callbacks: rebuild it for ImGui support"
            )
        self.context = imgui.create_context()
        imgui.set_current_context(self.context)
        self.io = imgui.get_io()
        self.io.set_ini_filename("")
        if not imgui.backends.opengl3_init("#version 330"):
            raise RuntimeError("ImGui's OpenGL3 backend could not load OpenGL")
        self.scale = 1.0
        self.keys = _imgui_key_map(imgui, tiny)
        self.modifiers = {
            getattr(tiny, "TINY_KEY_" + name): getattr(imgui.Key, key)
            for name, key in (("SHIFT", "mod_shift"), ("CONTROL", "mod_ctrl"), ("ALT", "mod_alt"))
        }
        self.forwarded_buttons, self.forwarded_keys = set(), set()
        self.last_time = None
        self.closed = False
        self.previous = {}
        for name in ("keyboard", "mouse_move", "mouse_button", "wheel"):
            self.previous[name] = getattr(self.window, f"get_{name}_callback")()
            getattr(self.window, f"set_{name}_callback")(getattr(self, "_" + name))

    def _forward(self, name, *args):
        callback = self.previous[name]
        if callback:
            callback(*args)

    def _mouse_move(self, x, y):
        self.io.add_mouse_pos_event(x, y)
        if self.forwarded_buttons or not self.io.want_capture_mouse:
            self._forward("mouse_move", x, y)

    def _mouse_button(self, button, state, x, y):
        self.io.add_mouse_pos_event(x, y)
        if 0 <= button < 3:
            self.io.add_mouse_button_event({1: 2, 2: 1}.get(button, button), bool(state))
        if state and not self.io.want_capture_mouse:
            self.forwarded_buttons.add(button)
            self._forward("mouse_button", button, state, x, y)
        elif not state and button in self.forwarded_buttons:
            self.forwarded_buttons.discard(button)
            self._forward("mouse_button", button, state, x, y)

    def _wheel(self, dx, dy):
        self.io.add_mouse_wheel_event(dx, dy)
        if not self.io.want_capture_mouse:
            self._forward("wheel", dx, dy)

    def _keyboard(self, key, state):
        down = bool(state)
        if key in self.modifiers:
            self.io.add_key_event(self.modifiers[key], down)
        elif key in self.keys:
            self.io.add_key_event(self.keys[key], down)
        if down and 32 <= key <= 126 and not (self.io.key_ctrl or self.io.key_alt):
            char = chr(key)
            if self.io.key_shift:
                char = dict(zip("`1234567890-=[]\\;',./", '~!@#$%^&*()_+{}|:"<>?')).get(
                    char, char.upper()
                )
            self.io.add_input_character(ord(char))
        if down and not self.io.want_capture_keyboard:
            self.forwarded_keys.add(key)
            self._forward("keyboard", key, state)
        elif not down and key in self.forwarded_keys:
            self.forwarded_keys.discard(key)
            self._forward("keyboard", key, state)

    def px(self, pixels):
        return pixels * self.scale

    def set_scale(self, scale):
        imgui = self.imgui
        imgui.set_current_context(self.context)
        self.scale = scale = min(4.0, max(0.5, float(scale)))
        style = imgui.get_style()
        base = imgui.Style()
        base.scale_all_sizes(scale)
        keep = {
            "colors",
            "font_scale_main",
            "font_scale_dpi",
            "font_size_base",
            "alpha",
            "disabled_alpha",
        }
        for name in dir(base):
            if name.startswith("_") or name in keep or callable(getattr(base, name)):
                continue
            try:
                setattr(style, name, getattr(base, name))
            except (AttributeError, TypeError):
                pass
        style.font_scale_main = scale

    def new_frame(self):
        imgui = self.imgui
        imgui.set_current_context(self.context)
        now = time.perf_counter()
        self.io.delta_time = max(now - self.last_time, 1e-6) if self.last_time else 1 / 60
        self.last_time = now
        scale = self.window.get_retina_scale() or 1.0
        self.io.display_size = imgui.ImVec2(
            max(1, self.window.get_width()), max(1, self.window.get_height())
        )
        self.io.display_framebuffer_scale = imgui.ImVec2(scale, scale)
        imgui.backends.opengl3_new_frame()
        imgui.new_frame()

    def render(self):
        imgui = self.imgui
        imgui.set_current_context(self.context)
        imgui.render()
        imgui.backends.opengl3_render_draw_data(imgui.get_draw_data())

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        imgui = self.imgui
        x, y = self.io.mouse_pos.x, self.io.mouse_pos.y
        for button in self.forwarded_buttons:
            self._forward("mouse_button", button, 0, x, y)
        for name, callback in self.previous.items():
            getattr(self.window, f"set_{name}_callback")(callback)
        imgui.set_current_context(self.context)
        imgui.backends.opengl3_shutdown()
        imgui.destroy_context(self.context)


def exit_now(status=0):
    """Leave the process without running pytinyopengl3 static callback destructors after Py_Finalize."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
