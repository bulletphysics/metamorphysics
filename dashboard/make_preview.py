#!/usr/bin/env python3
"""Render the scene to an animated PNG: render_boxes.py --capture frames -> APNG.

    python3 make_preview.py OUT.png "python3 render_boxes.py 40 40 40 --steps 300 --capture {dir} 5 --orbit 15"

Needs the same display/GL as render_boxes.py and the module in dashboard/build/.
"""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image
from run_example import example_command

HERE = Path(__file__).resolve().parent
PYDIR = HERE.parent / "examples/python"


def make_preview(out, cmd, fps=20, width=480):
    """Run `cmd` (from examples/python; {dir} is where it should write frame_*.png) and
    assemble the frames into an animated PNG at `out`."""
    with tempfile.TemporaryDirectory() as tmp:
        build = HERE / "build"
        env = dict(os.environ, PYTHONPATH=str(build) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        from run_benchmarks import display_first_cuda_devices
        order = display_first_cuda_devices()
        if order is not None:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = order
        subprocess.run(example_command(cmd.replace("{dir}", tmp)), cwd=PYDIR, env=env, check=True, stdout=subprocess.DEVNULL)
        files = sorted(Path(tmp).glob("frame_*.png"))
        if not files:
            raise RuntimeError("Preview command produced no frame_*.png files")
        #   One palette for the whole clip: quantizing each frame on its own picks different
        #   colours per frame, which flickers. BOX (area average) avoids Lanczos ringing, which
        #   adds off-palette colours around every box edge.
        frames = []
        for f in files:
            im = Image.open(f).convert("RGB")
            frames.append(im.resize((width, im.height * width // im.width), Image.BOX))
        sample = frames[::max(1, len(frames) // 8)]
        mosaic = Image.new("RGB", (width, sum(im.height for im in sample)))
        y = 0
        for im in sample:
            mosaic.paste(im, (0, y))
            y += im.height
        palette = mosaic.quantize(colors=256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
        frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0, format="PNG")
        return len(frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("cmd", help="command writing frames to {dir}, e.g. 'python3 render_boxes.py 40 40 40 --steps 300 --capture {dir} 5'")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=480)
    a = ap.parse_args()
    n = make_preview(a.out, a.cmd, a.fps, a.width)
    print("wrote %s (%d frames, %.0f KB)" % (a.out, n, os.path.getsize(a.out) / 1024))
