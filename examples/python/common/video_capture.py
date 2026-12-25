"""Optional MP4 recording shared by the viewer demos.

Capture OpenGL just before swapping buffers, or pass top-down RGB/RGBA pixels
from another renderer to write_pixels(). Physics buffers are never downloaded.
With --viewer newton (newton_viewer.App) the frame is only drawn when the buffers
are swapped, so capture() leaves it to the app to read it back then.
"""

import importlib.util
import math
from pathlib import Path
import shutil
import subprocess


#   newton_viewer.App, which draws a frame in swap_buffer() rather than before it.
_frame_source = None


def set_frame_source(source):
    global _frame_source
    _frame_source = source


def add_arguments(parser):
    parser.add_argument("--video", type=Path, metavar="MP4", help="record the viewer to a new MP4 file")
    parser.add_argument("--video-frames", type=int, default=600, metavar="N",
                        help="stop after N recorded frames (default 600); existing run limits also apply")


def validate(args, parser, *, viewer=True, opengl=True):
    if args.video_frames < 1:
        parser.error("--video-frames must be positive")
    if not args.video:
        return
    if not viewer:
        parser.error("--video requires a viewer; enable --viewer gl/--viewer where available "
                     "and remove headless/check/benchmark-only options")
    args.video = args.video.expanduser().resolve()
    if args.video.suffix.lower() != ".mp4":
        parser.error("--video must name an .mp4 file")
    if args.video.exists():
        parser.error(f"video output already exists: {args.video}; choose a new filename")
    if shutil.which("ffmpeg") is None:
        parser.error("--video requires ffmpeg on PATH")
    if opengl and getattr(args, "viewer", None) != "newton" and importlib.util.find_spec("OpenGL") is None:
        parser.error("--video requires PyOpenGL; install it with: pip install PyOpenGL")


def recording(args, fps):
    if args is None:
        return VideoRecorder(None, fps)
    return VideoRecorder(args.video, fps, args.video_frames)


class NewtonVideoViewer:
    """Forward viewer operations and record completed Newton frames."""

    def __init__(self, viewer, video):
        self.viewer = viewer
        self.video = video
        self.time = None
        self.last_time = None

    def __getattr__(self, name):
        return getattr(self.viewer, name)

    def is_running(self):
        return not self.video.finished and self.viewer.is_running()

    def begin_frame(self, time):
        self.time = time
        return self.viewer.begin_frame(time)

    def end_frame(self):
        self.viewer.end_frame()
        # The underlying viewer may destroy its GL context when processing
        # close events. A paused simulation also repeats the same timestamp.
        if not self.viewer.renderer.has_exit() and self.time != self.last_time:
            pixels = self.viewer.get_frame().numpy()
            height, width, channels = pixels.shape
            self.video.write_pixels(pixels, width, height, channels=channels)
            self.last_time = self.time


class VideoRecorder:
    """Context-managed encoder; disabled recorders do no work or GL imports."""

    def __init__(self, path, fps, max_frames=None):
        self.path = Path(path) if path else None
        if self.path and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("video frame rate must be finite and positive")
        self.fps = fps
        self.max_frames = max_frames
        self.process = None
        self.size = None
        self.frames = 0
        self.gl = None

    @property
    def finished(self):
        return bool(self.path and self.max_frames is not None and self.frames >= self.max_frames)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def capture(self):
        if not self.path or self.finished:
            return
        if _frame_source is not None:
            _frame_source.capture_after_present(self)
            return
        if self.gl is None:
            from OpenGL import GL
            self.gl = GL
        gl = self.gl
        x, y, width, height = map(int, gl.glGetIntegerv(gl.GL_VIEWPORT))
        pixels = gl.glReadPixels(x, y, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        self.write_pixels(pixels, width, height, bottom_up=True)

    def write_pixels(self, pixels, width, height, *, channels=4, bottom_up=False):
        if not self.path or self.finished:
            return
        if width < 1 or height < 1 or channels not in (3, 4):
            raise ValueError("video frames must be nonempty RGB or RGBA images")
        size = (width, height, channels, bottom_up)
        if self.process is None:
            self.size = size
            self.path.parent.mkdir(parents=True, exist_ok=True)
            filters = ("vflip," if bottom_up else "") + "pad=ceil(iw/2)*2:ceil(ih/2)*2"
            self.process = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                 "-f", "rawvideo", "-pixel_format", "rgba" if channels == 4 else "rgb24",
                 "-video_size", f"{width}x{height}", "-framerate", str(self.fps), "-i", "pipe:0", "-an",
                 "-vf", filters, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        elif size != self.size:
            raise RuntimeError("Video frame size changed; keep the viewer window size fixed while recording")
        data = memoryview(pixels).cast("B")
        if len(data) != width * height * channels:
            raise ValueError("video pixel buffer does not match its dimensions")
        try:
            self.process.stdin.write(data)
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg stopped recording; see its error output above") from exc
        self.frames += 1

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        status = self.process.wait()
        self.process = None
        if status:
            raise RuntimeError(f"FFmpeg failed with exit code {status}")
        print(f"wrote {self.path} ({self.frames} frames, {self.frames / self.fps:.2f} s)", flush=True)
