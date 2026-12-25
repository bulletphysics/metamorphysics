"""Wuji Hand 2 in-hand cube reorientation with a pre-trained RL policy (pure CUDA).

    python wuji_hand.py 4096 --headless --steps 500 --check
    python wuji_hand.py 32768 --headless --steps 500
    python wuji_hand.py 4096 --closeup --render-hands 256 --seconds 6 --orbit 10

Runs the exact same pre-trained Wuji Hand 2 policy and baked TDS / convex-hull SAT
simulation as the WebGPU browser demo (`docs/wuji/`), natively on CUDA via
`libwuji_eval.so` (`libmmp_ppo` CUTLASS TF32/BF16 actor + `hand_task.cu` + Kernel
Factory SAT narrowphase + baked TDS kernels captured into a single CUDA graph).
Zero PyTorch dependency at runtime; transforms are computed by GPU forward kinematics
and written directly into the renderer's mapped CUDA-OpenGL VBO.
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import time

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import numpy as np

from example_viewer import tiny_viewer
import viewer_options
import viewer_sync
import video_capture

REPO = Path(__file__).resolve().parents[2]
WUJI_DOCS = REPO / "docs" / "wuji"
WUJI_ASSETS = WUJI_DOCS / "assets"
SPACING_X = 0.30  # metres between hands along X (matches docs/wuji/preview.html)
SPACING_Y = 0.24  # metres between hands along Y
POLICY_HZ = 50.0  # 20 ms per policy step (2 decimation x 2 substeps)

_SECTION_KEYS = (
    "model", "hulls", "params_play", "obs_mean", "obs_std",
    "W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3",
)


def find_eval_lib(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("B4_WUJI_LIB"):
        candidates.append(Path(os.environ["B4_WUJI_LIB"]))
    bullet4 = Path(os.environ.get("B4_DIR") or REPO.parent / "bullet4")
    candidates.extend([
        bullet4 / "build-cpp-rl" / "libwuji_eval.so",
        bullet4 / "build-cuda" / "examples" / "cpp_rl" / "libwuji_eval.so",
        REPO / "build-cpp-rl" / "libwuji_eval.so",
        REPO / "dashboard" / "build" / "libwuji_eval.so",
    ])
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Could not find libwuji_eval.so. Pass --lib or follow bullet4/examples/cpp_rl/README.md.\n"
        "From the Bullet 4 root, after configuring the Wuji bundle:\n"
        "  cmake --build build-cpp-rl --target wuji_eval -j"
    )


def load_eval_lib(path):
    lib = ctypes.CDLL(str(path))
    lib.wuji_eval_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_int,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_longlong),
    ]
    lib.wuji_eval_create.restype = ctypes.c_void_p
    lib.wuji_eval_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.wuji_eval_step.restype = ctypes.c_int
    lib.wuji_eval_sync.argtypes = [ctypes.c_void_p]
    lib.wuji_eval_sync.restype = ctypes.c_int
    lib.wuji_eval_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.wuji_eval_stats.restype = ctypes.c_int
    lib.wuji_eval_write_vbo.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.wuji_eval_write_vbo.restype = ctypes.c_int
    lib.wuji_eval_read_transforms.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.wuji_eval_read_transforms.restype = ctypes.c_int
    lib.wuji_eval_destroy.argtypes = [ctypes.c_void_p]
    lib.wuji_eval_destroy.restype = None
    return lib


def linear_to_srgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


class WujiSim:
    def __init__(self, args, device=0):
        self.args = args
        self.device = device
        self.lib = load_eval_lib(find_eval_lib(args.lib))
        meta = json.loads((WUJI_DOCS / "wuji_data.json").read_text())
        sec = meta["sections"]
        params_key = "params_train" if args.train_config else "params_play"
        keys = ("model", "hulls", params_key) + _SECTION_KEYS[3:]
        offsets = (ctypes.c_longlong * (2 * len(keys)))()
        for idx, key in enumerate(keys):
            offsets[2 * idx] = int(sec[key]["offset"])
            offsets[2 * idx + 1] = int(sec[key]["bytes"])
        data_bin = str((WUJI_DOCS / "wuji_data.bin").resolve()).encode()
        self.handle = self.lib.wuji_eval_create(
            device, args.num_envs, args.seed, 1 if args.bf16 else 0, data_bin, offsets
        )
        if not self.handle:
            raise RuntimeError("wuji_eval_create failed")

    def step(self, num_steps=1):
        if not self.lib.wuji_eval_step(self.handle, num_steps):
            raise RuntimeError("wuji_eval_step failed")

    def sync(self):
        if not self.lib.wuji_eval_sync(self.handle):
            raise RuntimeError("wuji_eval_sync failed")

    def stats(self):
        out = (ctypes.c_double * 6)()
        if not self.lib.wuji_eval_stats(self.handle, out):
            raise RuntimeError("wuji_eval_stats failed")
        return dict(
            goals_per_min=float(out[0]),
            drop_rate=float(out[1]),
            ori_err_mean=float(out[2]),
            goals_total_mean=float(out[3]),
            mean_steps_alive=float(out[4]),
            cube_half=float(out[5]),
        )

    def write_vbo(self, render_n, grid_cols, grid_rows, link_ids_c, num_links, first_slot, pos_ptr, orn_ptr):
        ok = self.lib.wuji_eval_write_vbo(
            self.handle, render_n, grid_cols, grid_rows,
            SPACING_X, SPACING_Y, link_ids_c, num_links, first_slot, pos_ptr, orn_ptr,
        )
        if not ok:
            raise RuntimeError("wuji_eval_write_vbo failed")

    def read_transforms(self, render_n, grid_cols, grid_rows, link_ids_c, num_links, pos_buf, orn_buf):
        ok = self.lib.wuji_eval_read_transforms(
            self.handle, render_n, grid_cols, grid_rows,
            SPACING_X, SPACING_Y, link_ids_c, num_links,
            pos_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            orn_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if not ok:
            raise RuntimeError("wuji_eval_read_transforms failed")

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wuji_eval_destroy(self.handle)
            self.handle = None


class Viewer:
    def __init__(self, sim, args, video=None):
        from PIL import Image
        from scene_shadows import create_app

        self.sim = sim
        self.args = args
        self.video = video
        self.p = p = tiny_viewer()

        meta = json.loads((WUJI_ASSETS / "meshes.json").read_text())
        raw = (WUJI_ASSETS / "meshes.bin").read_bytes()
        rows = np.frombuffer(raw, dtype=np.float32, count=meta["numVertices"] * 9).reshape(-1, 9)
        indices = np.frombuffer(raw, dtype=np.uint32, count=meta["numIndices"], offset=meta["indexByteOffset"])

        render_n = min(args.num_envs, args.render_hands)
        self.render_n = render_n
        self.grid_cols = math.ceil(math.sqrt(render_n))
        self.grid_rows = math.ceil(render_n / self.grid_cols)

        link_meshes = [m for m in meta["meshes"] if m["name"] != "die"]
        die_mesh = next(m for m in meta["meshes"] if m["name"] == "die")
        self.link_ids = [int(m["link"]) for m in link_meshes]
        self.link_ids_c = (ctypes.c_int * len(self.link_ids))(*self.link_ids)

        capacity = 1 + (len(link_meshes) + 2) * render_n + 32
        mount = meta["mountPos"]
        single = render_n == 1
        closeup = single or args.closeup
        focus_gx = self.grid_cols // 2
        focus_gy = self.grid_rows // 2
        focus_x = (focus_gx - 0.5 * (self.grid_cols - 1)) * SPACING_X if closeup else 0.0
        focus_y = (focus_gy - 0.5 * (self.grid_rows - 1)) * SPACING_Y if closeup else 0.0

        window = viewer_options.window_kwargs(args, width=1280, height=800)
        shadow_center = (focus_x + mount[0] - 0.05, focus_y + mount[1], mount[2] + 0.05)
        shadow_extent = 0.65 if closeup else max(0.65, math.hypot(self.grid_cols * SPACING_X, self.grid_rows * SPACING_Y) * 0.6)
        self.app = app = create_app(
            p, "Metamorphysics | Wuji Hand 2 in-hand manipulation",
            maxNumObjectCapacity=capacity, shadow_center=shadow_center, shadow_extent=shadow_extent, **window,
        )
        app.set_background_color(0.94, 0.94, 0.945)
        app.set_up_axis(2)
        app.set_vsync(bool(args.vsync))

        cam = self.camera = p.TinyCamera()
        cam.set_camera_up_axis(2)
        if closeup:
            self.distance = 0.21
            self.pitch = -22.0
            self.yaw = 215.0
            target = (mount[0] - 0.07 + focus_x, mount[1] + focus_y, mount[2] + 0.06)
        else:
            g = max(self.grid_cols, self.grid_rows)
            self.distance = 0.21 * (1.0 + 1.1 * (g - 1))
            self.pitch = -38.0
            self.yaw = 215.0
            target = (mount[0] - 0.03, mount[1], mount[2] + 0.01)
        cam.set_camera_distance(self.distance)
        cam.set_camera_pitch(self.pitch)
        cam.set_camera_yaw(self.yaw)
        cam.set_camera_target_position(*target)
        app.renderer.set_camera(cam)

        def reg_texture(path):
            im = Image.open(path).convert("RGB")
            return app.renderer.register_texture(list(im.tobytes()), im.width, im.height, True)

        red_tex = reg_texture(WUJI_ASSETS / "die_red.png")
        blue_tex = reg_texture(WUJI_ASSETS / "die_blue.png")

        # Slot 0: bright studio floor (matches docs/wuji/wuji_scene.js)
        floor_half_x = max(2.0, self.grid_cols * SPACING_X * 0.5 + 1.5)
        floor_half_y = max(2.0, self.grid_rows * SPACING_Y * 0.5 + 1.5)
        floor_shape = app.register_cube_shape(1.0, 1.0, 1.0, -1, 1.0)
        app.renderer.register_graphics_instances(
            floor_shape,
            [p.TinyVector3f(-0.05, 0.0, 0.405)],
            [p.TinyQuaternionf(0, 0, 0, 1)],
            [p.TinyVector3f(0.95, 0.95, 0.95)],
            [p.TinyVector3f(floor_half_x, floor_half_y, 0.01)],
            1.0, True,
        )

        zeros = [p.TinyVector3f(0, 0, 0)] * render_n
        ident = [p.TinyQuaternionf(0, 0, 0, 1)] * render_n
        ones = [p.TinyVector3f(1, 1, 1)] * render_n

        def reg_mesh(m, tex=-1):
            v = rows[m["vertexOffset"]: m["vertexOffset"] + m["vertexCount"]]
            i = indices[m["indexOffset"]: m["indexOffset"] + m["indexCount"]]
            return app.renderer.register_shape(v.ravel().tolist(), i.tolist(), tex, False)

        # Slots 1 .. 1 + len(link_meshes) * render_n - 1: hand links (shape-major)
        for m in link_meshes:
            shape = reg_mesh(m)
            col = p.TinyVector3f(*(linear_to_srgb(c) for c in m["color"]))
            app.renderer.register_graphics_instances(shape, zeros, ident, [col] * render_n, ones, 1.0, True)

        # Red cube & blue goal die
        cube_half = float(meta["cubeHalf"])
        goal_half = float(meta["goalScale"]) * cube_half
        white = [p.TinyVector3f(1, 1, 1)] * render_n
        cube_shape = reg_mesh(die_mesh, red_tex)
        app.renderer.register_graphics_instances(
            cube_shape, zeros, ident, white, [p.TinyVector3f(cube_half, cube_half, cube_half)] * render_n, 1.0, True
        )
        goal_shape = reg_mesh(die_mesh, blue_tex)
        app.renderer.register_graphics_instances(
            goal_shape, zeros, ident, white, [p.TinyVector3f(goal_half, goal_half, goal_half)] * render_n, 1.0, True
        )
        app.renderer.write_transforms()
        assert app.renderer.get_total_num_instances() == 1 + (len(link_meshes) + 2) * render_n
        self.frames = 0

    def draw(self):
        app = self.app
        if app.window.requested_exit() or (self.video and self.video.finished):
            return False
        self.frames += 1
        if self.args.orbit:
            self.yaw += self.args.orbit / POLICY_HZ
            self.camera.set_camera_yaw(self.yaw)
            app.renderer.set_camera(self.camera)
        if self.args.capture and self.frames % int(self.args.capture[1]) == 0:
            os.makedirs(self.args.capture[0], exist_ok=True)
            app.dump_next_frame_to_png(os.path.join(self.args.capture[0], f"frame_{self.frames:05d}.png"))

        vbo = app.cuda_map_vbo(False)
        try:
            self.sim.write_vbo(
                self.render_n, self.grid_cols, self.grid_rows,
                self.link_ids_c, len(self.link_ids), 1,
                vbo.positions, vbo.orientations,
            )
        finally:
            app.cuda_unmap_vbo()

        app.renderer.update_camera(2)
        proj = list(app.renderer.projection_matrix)
        near, far = 0.01, 200.0
        proj[10] = -(far + near) / (far - near)
        proj[14] = -2.0 * far * near / (far - near)
        app.renderer.projection_matrix = proj
        app.renderer.render_scene()
        if self.video:
            self.video.capture()
        app.swap_buffer()
        return True

    def finish(self, screenshot=None):
        if screenshot:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            self.draw()
            self.app.dump_next_frame_to_png(str(screenshot))
            self.draw()
        from picking import exit_now
        exit_now()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("num_envs", nargs="?", type=int, default=4096,
                    help="parallel Wuji Hand 2 environments simulated on GPU (default 4096)")
    ap.add_argument("--steps", type=int, default=None,
                    help="50 Hz policy steps to run (default 500 headless, or --seconds * 50)")
    ap.add_argument("--seconds", type=float, default=None, help="simulated seconds at 50 Hz policy rate")
    ap.add_argument("--headless", action="store_true", help="no window: run policy + physics and report throughput")
    ap.add_argument("--check", action="store_true", help="verify pre-trained policy solves reorientation (>=20 goals/min)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--device", type=int, default=None, help="CUDA device ordinal (default: GL device or 0)")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="use BF16 Tensor Cores for actor inference (default: on)")
    ap.add_argument("--train-config", action="store_true",
                    help="use noisy/randomized training config instead of play config")
    ap.add_argument("--lib", type=Path, help="explicit path to libwuji_eval.so")
    ap.add_argument("--render-hands", type=int, default=256,
                    help="max hands drawn in the OpenGL viewer while all num_envs simulate on GPU (default 256)")
    ap.add_argument("--closeup", action="store_true",
                    help="keep the single-hand close-up camera on a central hand of the rendered grid")
    ap.add_argument("--orbit", type=float, default=0.0, metavar="DEG_PER_SEC",
                    help="slowly orbit camera around the focused hand (degrees per simulated second)")
    ap.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                    help="write every EVERY-th frame to DIR/frame_N.png")
    ap.add_argument("--screenshot", type=Path)
    vsync = ap.add_mutually_exclusive_group()
    vsync.add_argument("--vsync", dest="vsync", action="store_true", default=False)
    vsync.add_argument("--no-vsync", dest="vsync", action="store_false")
    viewer_options.add_arguments(ap, width=1280, height=800)
    video_capture.add_arguments(ap)
    args = ap.parse_args()
    video_capture.validate(args, ap, viewer=not args.headless)
    if args.num_envs < 1 or args.render_hands < 1:
        ap.error("num_envs and --render-hands must be positive")
    if args.steps is not None and args.seconds is not None:
        ap.error("pass either --steps or --seconds, not both")

    forever = args.steps is None and args.seconds is None and not (args.headless or args.check or args.capture or args.screenshot)
    if args.steps is not None:
        steps = args.steps
    elif args.seconds is not None:
        steps = max(1, int(round(args.seconds * POLICY_HZ)))
    else:
        steps = 500

    device = args.device if args.device is not None else (0 if args.headless else viewer_sync.gl_device())
    sim = WujiSim(args, device=device)
    print(f"Wuji Hand 2: {args.num_envs} envs ({'BF16' if args.bf16 else 'TF32'}, "
          f"{'train' if args.train_config else 'play'} config, 50 Hz policy / 200 Hz physics)", flush=True)

    video = video_capture.recording(args, POLICY_HZ)
    viewer = None if args.headless else Viewer(sim, args, video)

    start = time.perf_counter()
    done = 0
    if viewer is None:
        sim.step(steps)
        sim.sync()
        done = steps
    else:
        with video:
            while forever or done < steps:
                if video.finished:
                    break
                sim.step(1)
                done += 1
                if not viewer.draw():
                    break
        viewer.video = None
        sim.sync()
    wall = time.perf_counter() - start
    st = sim.stats()
    ms_step = 1000.0 * wall / max(done, 1)
    sps = args.num_envs * done / max(wall, 1e-9)
    print(f"{done} steps in {wall:.2f} s ({ms_step:.3f} ms/step) | {sps / 1e6:.2f}M env-steps/s | "
          f"goals/min={st['goals_per_min']:.1f} | drop={st['drop_rate']:.3f} | ori_err={st['ori_err_mean']:.3f} rad",
          flush=True)
    if args.check:
        if st["goals_per_min"] < 20.0 or st["drop_rate"] > 0.05:
            raise AssertionError(
                f"Wuji policy check failed: goals/min={st['goals_per_min']:.1f}, drop={st['drop_rate']:.3f}"
            )
        print("PASS: Wuji Hand 2 pre-trained policy reorients cubes cleanly.", flush=True)
    if viewer:
        viewer.finish(args.screenshot)
    sim.close()


if __name__ == "__main__":
    main()
