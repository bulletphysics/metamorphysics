"""Shared viewer navigation: eye-centred look, close zoom and WASD/QE flight (FlyCamera, for any pytinyopengl3 window)."""
import math
import time

import numpy as np
import picking


class EyeLook:
    MIN_DISTANCE = 0.03

    def _on_move(self, x, y):
        """Dragging left turns the view about the eye, which looks around in place: the look-at point swings."""
        if not self._orbiting:
            return super()._on_move(x, y)
        dx, dy = x - self._last[0], y - self._last[1]
        eye = self._eye()
        self._yaw -= dx * self.ORBIT_SPEED
        self._pitch = max(-89.0, min(89.0, self._pitch - dy * self.ORBIT_SPEED))
        self.camera.set_camera_yaw(self._yaw)
        self.camera.set_camera_pitch(self._pitch)
        back = picking._matrix(self.camera.get_camera_view_matrix())[2][:3]
        self.camera.set_camera_target_position(*[e - b * self._distance for e, b in zip(eye, back)])
        self.app.renderer.set_camera(self.camera)
        self._last = self.mouse = (x, y)

    def _eye(self):
        view = picking._matrix(self.camera.get_camera_view_matrix())
        return [-sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)]

    def shift(self, delta):
        pass


class CameraPicker(EyeLook, picking.MousePicker):
    """Navigation for a measured-pose viewer, with no physics grab."""
    def _pick(self, x, y):
        pass


class FlyCamera:
    """WASD/QE flight for any pytinyopengl3 window: FlyCamera(view) for a tds_robots.Scene, or
    FlyCamera(app=app, g=pytinyopengl3, camera=camera, picker=picker) for a window of one's own, with the picker
    (picking.MousePicker or a subclass) that keeps the camera's distance. Make it before TinyImGui, which passes on the
    keys its panel does not use, and call fly() once a frame."""

    def __init__(self, view=None, *, app=None, g=None, camera=None, picker=None, up_axis=2):
        self.init_camera_controls(view, app=app, g=g, camera=camera, picker=picker, up_axis=up_axis)

    def init_camera_controls(self, view=None, *, app=None, g=None, camera=None, picker=None, up_axis=2):
        self.up_axis = up_axis    # the world axis E and Q move along
        self.view = view
        self.app = app if app is not None else view.app
        self.g = g if g is not None else view.g
        self._camera = camera if camera is not None else view._camera
        self._picker = picker
        self.keys = set()
        self.escape = False
        self.last_fly = time.perf_counter()
        self.fly_velocity = np.zeros(3)
        self.app.window.set_keyboard_callback(self.on_key)

    ESCAPE = 27

    def on_key(self, key, state):
        """Keyboard events the panel does not use (TinyImGui passes them on); Esc closes the window."""
        if key == self.ESCAPE and state:
            self.escape = True
        (self.keys.add if state else self.keys.discard)(chr(key).lower() if 0 < key < 128 else key)

    FLY_ACCELERATION = 0.8    # per second squared, times the camera's distance to the look-at point
    FLY_TOP_SPEED = 0.8       # per second, times that distance (Shift: 2.5 times)
    FLY_COAST = 0.15          # s, the time constant with which the camera comes to rest

    def fly(self):
        """W, S, A, D move the camera's look-at point forward and back along the view direction, and left and right
        across it, E and Q straight up and down, with inertia: a key accelerates the point, so that a touch moves it
        a little and a held key more and more, up to a top speed, and it coasts to rest after the key is released.
        Speeds follow the zoom, so close to the peg the point moves slowly. The camera keeps its distance and angles."""
        now = time.perf_counter()
        dt, self.last_fly = min(now - self.last_fly, 0.1), now
        push = np.array([('d' in self.keys) - ('a' in self.keys), ('w' in self.keys) - ('s' in self.keys),
                         ('e' in self.keys) - ('q' in self.keys)], dtype=float)
        camera, picker = self._camera, self._picker if self._picker is not None else self.view.picker
        scale = picker._distance
        for axis in range(3):
            if push[axis]:
                braking = 2.0 if push[axis] * self.fly_velocity[axis] < 0 else 1.0
                self.fly_velocity[axis] += push[axis] * braking * self.FLY_ACCELERATION * scale * dt
            else:
                self.fly_velocity[axis] *= math.exp(-dt / self.FLY_COAST)
        top = self.FLY_TOP_SPEED * scale * (2.5 if self.app.window.is_modifier_key_pressed(self.g.TINY_KEY_SHIFT) else 1.)
        speed = np.linalg.norm(self.fly_velocity)
        if speed > top:
            self.fly_velocity *= top / speed
        if speed < 1e-4 * scale and not push.any():
            self.fly_velocity[:] = 0.
            return
        view = [[v[c * 4 + r] for c in range(4)] for v in [camera.get_camera_view_matrix()] for r in range(4)]
        right, back = np.array(view[0][:3]), np.array(view[2][:3])
        eye = -np.array([sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)])
        v = self.fly_velocity
        move = (right * v[0] - back * v[1] + np.eye(3)[self.up_axis] * v[2]) * dt
        target = eye - back * scale + move
        if hasattr(picker, 'shift'):     # (a picker holding something moves its hold with the eye)
            picker.shift(move)
        camera.set_camera_target_position(*[float(c) for c in target])
        self.app.renderer.set_camera(camera)

    def state(self):
        picker = self._picker if self._picker is not None else self.view.picker
        view = np.asarray(picking._matrix(picker.camera.get_camera_view_matrix()))
        eye = -view[:3,:3].T @ view[:3,3]
        target = eye-view[2,:3]*picker._distance
        return [picker._distance,picker._yaw,picker._pitch,target.tolist()]

    def restore(self, state):
        self.keys.clear()
        self.fly_velocity[:] = 0
        self.last_fly = time.perf_counter()
        self.view.set_camera(*state)
