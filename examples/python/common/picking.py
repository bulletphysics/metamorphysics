"""Mouse picking for the pytinyopengl3 examples, on top of world.raycast().

**Right**-drag grabs whatever is under the cursor and pulls it around. The camera
keeps the window's own controls - installing a mouse callback replaces the
window's handling, so they are re-implemented here rather than inherited:
left-drag (or Ctrl/Alt + left-drag) orbits, middle-drag (or Ctrl/Alt +
middle-drag) pans, Ctrl/Alt + right-drag zooms smoothly and the wheel zooms in
steps. Panning moves the point under the cursor with it, at any scene scale.

The grab is a real point-to-point constraint between the picked body and the
static ground body, solved along with everything else, so a held box cannot be
shoved through a pile. Bullet's own GpuRigidBodyDemo does the same thing but has
no way to move a constraint, so it destroys and recreates one on every mouse-move
event - which calls recomputeBatches() and re-uploads every constraint each time.
Here the constraint is created once on mouse-down and then moved with
world.set_constraint_pivot_b(), which rewrites the single constraint in place.
Only mouse-down raycasts against scene geometry. Drag updates unproject the
cursor at the original hit distance and move the existing constraint's target.

With --viewer newton (newton_viewer.App) the right button still picks, on rays
from Newton's camera, and the other buttons keep Newton's camera controls.
"""

import math


def _matrix(flat):
    """OpenGL hands back column-major 16-float matrices."""
    return [[flat[col * 4 + row] for col in range(4)] for row in range(4)]


def _inverse(matrix):
    """Invert a 4x4 matrix with partial-pivot Gauss-Jordan elimination."""
    rows = [list(row) + [float(i == j) for j in range(4)]
            for i, row in enumerate(matrix)]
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
                rows[i] = [a - scale*b for a, b in zip(rows[i], rows[col])]
    return [row[4:] for row in rows]


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _subtract(a, b):
    return [x-y for x, y in zip(a, b)]


def _norm(v):
    return math.sqrt(_dot(v, v))


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _quat_conjugate_rotate(q, v):
    """Rotate v by the inverse of quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    #   inverse of a unit quaternion is its conjugate
    x, y, z = -x, -y, -z
    u = [x, y, z]
    uv = _cross(u, v)
    correction = _cross(u, [a + w*b for a, b in zip(uv, v)])
    return [a + 2.0*b for a, b in zip(v, correction)]


class MousePicker:
    """Right-button ray-cast picking, plus orbit, pan and zoom camera controls."""

    LEFT, MIDDLE, RIGHT = 0, 1, 2

    ORBIT_SPEED = 0.4
    LOOK_SIGN = (-1, -1)    # (yaw, pitch) per pixel right / down in look_from_eye mode
    ZOOM_STEP = 1.1
    ZOOM_DRAG = 0.005       # Ctrl/Alt + right-drag: distance factor exp(-ZOOM_DRAG) per pixel
    MIN_DISTANCE = 1.0      # closest camera distance, in scene units before --scale

    def __init__(self, app, world, p, camera, ray_length=10000.0, scale=1.0):
        self.app = app
        self.world = world
        self.p = p
        #   renderer.get_active_camera() hands back a *copy* - mutating it does
        #   nothing - so the camera object the app was given has to be kept and
        #   re-applied with set_camera() after every change.
        self.camera = camera
        self.scale = scale
        self.ray_length = ray_length * scale

        self.picked_body = -1
        self.constraint_uid = -1
        self.pick_distance = 0.0
        self.pivot_in_a = (0.0, 0.0, 0.0)
        self.mouse = (0, 0)

        self._orbiting = False
        self._panning = False
        self._zooming = False
        self._last = (0, 0)
        self._yaw, self._pitch, self._distance = 0.0, 0.0, 40.0
        self.look_from_eye = False    # left-drag turns the view about the eye, as in a shooter, instead of orbiting

        if hasattr(app, "install_picker"):     # newton_viewer.App
            app.install_picker(self)
            return
        app.window.set_mouse_button_callback(self._on_button)
        app.window.set_mouse_move_callback(self._on_move)
        app.window.set_wheel_callback(self._on_wheel)

    def set_camera_state(self, yaw, pitch, distance):
        """Seed the orbit state so the first drag continues from the current view."""
        self._yaw, self._pitch, self._distance = yaw, pitch, distance

    # -- ray from the cursor ------------------------------------------------

    def _ray(self, x, y):
        """Unproject a pixel into a world-space ray (origin, far point)."""
        if hasattr(self.app, "world_ray"):
            return self.app.world_ray(x, y, self.ray_length)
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
        return near, [a + b/n*self.ray_length for a, b in zip(near, d)]

    # -- callbacks ----------------------------------------------------------

    def _modifier(self):
        """Ctrl or Alt held: the window's own camera chord."""
        window = self.app.window
        return (window.is_modifier_key_pressed(self.p.TINY_KEY_CONTROL)
                or window.is_modifier_key_pressed(self.p.TINY_KEY_ALT))

    def _on_button(self, button, state, x, y):
        self.mouse = (x, y)
        self._last = (x, y)
        if button == self.RIGHT:
            #   Ctrl/Alt + right is the window's smooth zoom; plain right picks.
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
        """Turn the view about the eye: the camera orbits its target, so the target is moved to keep the eye still."""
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
        """Slide the camera target in the view plane so the scene follows the cursor.

        The camera has no getter for its target, so it is recovered from the view
        matrix: the eye position plus the distance along the viewing direction."""
        view = _matrix(self.camera.get_camera_view_matrix())
        right, up, back = view[0][:3], view[1][:3], view[2][:3]
        eye = [-sum(view[r][c] * view[r][3] for r in range(3)) for c in range(3)]
        target = [e - b*self._distance for e, b in zip(eye, back)]
        #   World units per pixel at the target's depth: 2 d tan(fov/2) / height.
        height = float(self.app.renderer.get_screen_height())
        focal = _matrix(self.app.renderer.projection_matrix)[1][1]
        if height <= 0 or abs(focal) < 1e-9:
            return
        per_pixel = 2.0 * self._distance / (focal * height)
        target = [t - (a*dx - b*dy) * per_pixel for t, a, b in zip(target, right, up)]
        self.camera.set_camera_target_position(*target)
        self.app.renderer.set_camera(self.camera)

    # -- picking ------------------------------------------------------------

    def _pick(self, x, y):
        ray = self._ray(x, y)
        if ray is None:
            return
        origin, target = ray
        hit = self._resolve_hit(self._raycast(origin, target))
        #   Body 0 is the static ground in these scenes: it has no inverse mass, so
        #   there is nothing to drag.
        if hit is None or hit["body"] <= 0:
            return

        body = hit["body"]
        point = hit["point"]

        #   The constraint anchors at a fixed point on the body, so the hit point
        #   has to be expressed in that body's local frame.
        if hasattr(self.world, 'body_point_to_local'):
            pivot_in_a = self.world.body_point_to_local(body, list(point))
        else:
            pos = self.world.get_positions()[body * 3:body * 3 + 3]
            orn = self.world.get_orientations()[body * 4:body * 4 + 4]
            pivot_in_a = _quat_conjugate_rotate(orn, _subtract(point, pos))

        self.picked_body = body
        self.pivot_in_a = tuple(float(v) for v in pivot_in_a)
        self.pick_distance = _norm(_subtract(point, origin))

        #   The anchor body is the static ground, and a constraint pivot is in its
        #   *local* frame - passing a world point drags the body off by the
        #   ground's offset, which in these scenes is 400 units downwards.
        if not hasattr(self.world, 'body_point_to_local'):
            self._anchor_pos = self.world.get_positions()[0:3]
            self._anchor_orn = self.world.get_orientations()[0:4]

        self.constraint_uid = self.world.create_point2point_constraint(
            body, 0, self.pivot_in_a, self._to_anchor_local(point))
        self._configure_constraint(self.constraint_uid)
        self.world.write_all_instances_to_gpu()

    def _raycast(self, origin, target):
        """Hook for scenes with shapes world.raycast() cannot hit (it skips compound shapes)."""
        return self.world.raycast([float(v) for v in origin], [float(v) for v in target])

    def _configure_constraint(self, uid):
        """Let a scene select the grab solver and softness before the first step."""

    def _resolve_hit(self, hit):
        """Hook for scenes where the first body hit is not the one to drag (cloth.py's triangle hulls)."""
        return hit

    def _to_anchor_local(self, world_point):
        """World point -> the anchor body's local frame."""
        if hasattr(self.world, 'body_point_to_local'):
            return self.world.body_point_to_local(0, list(world_point))
        local = _quat_conjugate_rotate(self._anchor_orn, _subtract(world_point, self._anchor_pos))
        return [float(v) for v in local]

    def release(self):
        if self.constraint_uid >= 0:
            self.world.remove_constraint(self.constraint_uid)
            self.constraint_uid = -1
        self.picked_body = -1

    # -- per-frame ----------------------------------------------------------

    def update(self):
        """Move the constraint anchor to follow the cursor. Call once per frame."""
        if self.constraint_uid < 0:
            return
        ray = self._ray(*self.mouse)
        if ray is None:
            return
        origin, far = ray
        direction = _subtract(far, origin)
        distance = _norm(direction)
        target = [a + b/distance*self.pick_distance for a, b in zip(origin, direction)]
        self.world.set_constraint_pivot_b(self.constraint_uid, self._to_anchor_local(target))


def exit_now(status=0):
    """Leave the process without running static destructors.

    pytinyopengl3 keeps the mouse callbacks in a std::function with static
    storage duration. Its destructor runs from the C runtime's exit handlers,
    *after* Py_Finalize, and takes the GIL - which segfaults. It is not specific
    to this example or to any scene size; five lines reproduce it:

        app = p.TinyOpenGL3App("repro", 320, 240)
        app.renderer.init()
        app.window.set_mouse_move_callback(lambda x, y: None)

    There is no binding to unregister a callback, so the only thing the Python
    side can do is not reach those destructors. Everything above has already run
    and printed by this point; only the streams need flushing.
    """
    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


class RobotPicker(MousePicker):
    """Right-drag picking for articulated robots using World.set_robot_pick."""

    MAX_WEIGHTS = 20.0

    def __init__(self, app, world, g, camera, coupling):
        super().__init__(app, world, g, camera)
        self.bind(world, coupling)
        self.robot = None

    def bind(self, world, coupling):
        import numpy as np

        self.world = world
        self.links = {}
        self.others = set()
        for group in coupling.groups:
            if hasattr(group, "articulation"):
                for copy, row in enumerate(np.asarray(group.link_bodies())):
                    for link, body in enumerate(row):
                        if body >= 0:
                            self.links[int(body)] = (group, copy, link)
            else:
                for rows in getattr(group, "body_links", {}).values():
                    self.others.update(int(b) for row in rows for b in row if b >= 0)

    def _pick(self, x, y):
        import numpy as np

        ray = self._ray(x, y)
        if ray is None:
            return
        origin, far = ray
        hit = self._raycast(origin, far)
        if hit is None or hit["body"] in self.others:
            return
        if hit["body"] not in self.links:
            super()._pick(x, y)
            return
        from metamorphysics import robots

        group, copy, link = self.links[hit["body"]]
        pose = np.asarray(group.get("links")).reshape(group.num_copies, -1, 7)[copy, link]
        point = np.asarray(hit["point"], dtype=np.float64)
        conj = np.array([-pose[3], -pose[4], -pose[5], pose[6]])
        local = robots.quat_rotate(conj, point - group.origins[copy] - pose[:3])
        weight = 9.81 * float(np.sum(group.articulation.arrays["mass"]))
        self.robot = (group, copy, link, [float(v) for v in local], self.MAX_WEIGHTS * weight)
        self.pick_distance = float(np.linalg.norm(point - np.asarray(origin)))
        self._hold(point)

    def _hold(self, target):
        group, copy, link, local, force = self.robot
        self.world.set_robot_pick(group.index, copy, link, local, [float(v) for v in target], force)

    def release(self):
        if self.robot is not None:
            self.world.clear_robot_pick()
            self.robot = None
        super().release()

    def update(self):
        import numpy as np

        if self.robot is None:
            super().update()
            return
        ray = self._ray(*self.mouse)
        if ray is None:
            return
        origin, far = np.asarray(ray[0]), np.asarray(ray[1])
        direction = far - origin
        self._hold(origin + direction / np.linalg.norm(direction) * self.pick_distance)
