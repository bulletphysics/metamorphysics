"""ArUco (DICT_4X4_50, optionally AprilTag 16h5) detection on the GPU: CUDA kernels compiled with NVRTC, no OpenCV, no Warp.

Needs only NVIDIA's CUDA Python (cuda.core / cuda.bindings) and numpy. The whole detector runs on the GPU
(threshold, connected components, corners, sub-pixel sides, bit decoding, dictionary match), captured once into a
CUDA graph and replayed with one launch per frame. The image can stay on the GPU:

    detector = ArucoDetector(1280, 720)
    detector.detect_ptr(device_pointer, 1280, 720, pitch_bytes, channels=4)   # any CUDA pointer
    detector.detect(zed_mat)        # a pyzed sl.Mat retrieved with sl.MEM.GPU: read in place
    detector.detect(tensor)         # anything with __cuda_array_interface__ (torch, Warp, CuPy ...)
    detector.detect(numpy_array)    # uploaded first

Pixels are BGR(A), as the ZED and OpenCV give them (rgb=True for RGB), or grey. The result is a list of
Detection(id, corners): corners (4, 2) in the marker's own order (top-left, top-right, bottom-right,
bottom-left of the black border), pixel centres on integers, like OpenCV. After the image, the only thing copied
to the CPU is that list (a few hundred bytes); with read=False even that stays on the GPU, at
detector.results_pointer (4 ints including the count at index 1, then 10 floats per detection: id, errors, 4 corners).

Install the aruco extra for CUDA Python. A matching CUDA driver and NVRTC are required.
"""
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
try:
    from cuda.bindings import driver
    from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch
except ImportError as exc:
    raise ImportError("CUDA marker detection needs CUDA Python. Install 'metamorphysics[aruco]' "
                      "with CUDA bindings matching your toolkit.") from exc

# DICT_4X4_50: marker id -> its 16 inner cells, row-major, 1 = white (OpenCV's DICT_4X4_50).
DICT_4X4_50 = (
    0xb532, 0x0f9a, 0x332d, 0x9946, 0x549e, 0x79cd, 0x9e2e, 0xc4f2,
    0xfeda, 0xcf56, 0xf991, 0x11a7, 0x0eb7, 0x2a0f, 0x24b1, 0x263e,
    0x4665, 0x6600, 0x6c5e, 0x76af, 0x868b, 0xb02b, 0xccd5, 0xdd82,
    0xfe47, 0x9471, 0xace4, 0xa554, 0x2123, 0x346f, 0x4415, 0x57b2,
    0x9ecf, 0xf0cb, 0x08ae, 0x0929, 0x1875, 0x04ff, 0x0df6, 0x1c5a,
    0x1718, 0x2a28, 0x328c, 0x38b2, 0x24e8, 0x2eeb, 0x2d3f, 0x4b64,
    0x502e, 0x5013,
)

# AprilTag 16h5 (OpenCV's DICT_APRILTAG_16h5): the same 4x4 cells, 30 tags. Its ids are reported as APRILTAG_ID_BASE + tag id (so tag 20 is
# 120), which keeps them apart from the ArUco ids.
APRILTAG_16H5 = (
    0xd8c4, 0xa574, 0x562c, 0x9da2, 0x659e, 0xd6fe, 0x1acd, 0xa2e7, 0x9a7f, 0xb6a8, 0xd01c, 0xd50f, 0x21b0, 0x6ce2, 0x4e31,
    0x08f5, 0x3c90, 0x2dc9, 0xc0a5, 0xf162, 0xec87, 0xa9ea, 0x42fb, 0xb838, 0x3b97, 0xb5ce, 0xfab5, 0x0cab, 0x53e0, 0x74f5,
)
APRILTAG_ID_BASE = 100

Detection = namedtuple('Detection', 'id corners')
KERNELS = ('gray_from_image box_rows threshold init_window ccl_merge ccl_flatten stats pick corners edge_points '
           'fit_quads sample_cells decode_quads finalize').split()
EDGE_SAMPLES, MAX_QUADS, MAX_RESULTS = 16, 512, 64  # the same numbers as in the .cu


def _check(result):
    error = result[0] if isinstance(result, tuple) else result
    if int(error) != 0:raise RuntimeError(f'CUDA driver error {error}')
    return result[1] if isinstance(result, tuple) and len(result) > 1 else None


def homography(quad):
    """3x3 matrix taking the unit square (0,0) (1,0) (1,1) (0,1) to the four corners of quad (for the renderer)."""
    rows, rhs = [], []
    for (x, y), (X, Y) in zip(((0, 0), (1, 0), (1, 1), (0, 1)), quad):
        rows += [[x, y, 1, 0, 0, 0, -x*X, -y*X], [0, 0, 0, x, y, 1, -x*Y, -y*Y]]
        rhs += [X, Y]
    return np.append(np.linalg.solve(np.array(rows, float), rhs), 1.).reshape(3, 3)


class ArucoDetector:
    def __init__(self, width=1280, height=720, windows=(15, 41, 101), constant=7., inverted=False,
                 light_on_dark=False, max_candidates=256, ccl_iterations=8, max_bit_errors=0, max_border_errors=1,
                 device=0, use_graph=True, apriltag_16h5=False):
        """windows: adaptive-threshold box sizes in pixels; a marker is found when its border is thinner than
        about half of one of them, so give a few scales. inverted: also look for inverted markers (a white border
        and black bits inside a black frame, as printed on the NIST board); light_on_dark: and for a white border
        on a dark ground with no frame (more passes, and nothing in the NIST scenes needs it).
        ccl_iterations: union-find rounds per window (raised by itself if a scene needs more).
        max_bit_errors: wrong inner bits tolerated. 0, like OpenCV for this dictionary: with one, a few of the
        hundred or so small quads in a cluttered scene decode as markers by chance.
        max_border_errors: border cells that may not be black.
        apriltag_16h5: also the AprilTag 16h5 tags, reported as APRILTAG_ID_BASE + their id (more chance matches than the ArUco
        dictionary alone: its codes are only 5 bits apart, so give it the default max_bit_errors=0)."""
        self.device = Device(device)
        self.device.set_current()
        self.stream = self.device.create_stream()
        source = Path(__file__).with_suffix('.cu').read_text()
        module = Program(source, 'c++', options=ProgramOptions(arch=f'sm_{self.device.arch}')).compile('cubin')
        self.kernels = {name: module.get_kernel(name) for name in KERNELS}
        self.windows, self.constant, self.polarities = tuple(windows), float(constant), (0,) + ((2,) if inverted else ()) + ((1,) if light_on_dark else ())
        self.max_candidates, self.ccl_iterations, self.use_graph = max_candidates, ccl_iterations, use_graph
        self.max_bit_errors, self.max_border_errors = int(max_bit_errors), int(max_border_errors)
        self.timings, self.size, self.held, self.graphs = {}, None, [], {}
        b = self._buffer
        k = max_candidates
        self.cand_root, self.n_cand, self.scratch = b(4*k), b(4), b(4)
        self.quads, self.refined, self.quad_light = b(32*MAX_QUADS), b(32*MAX_QUADS), b(4*MAX_QUADS)
        self.edge_points, self.edge_ok = b(8*MAX_QUADS*4*EDGE_SAMPLES), b(4*MAX_QUADS*4*EDGE_SAMPLES)
        self.homographies, self.cells = b(36*MAX_QUADS), b(144*MAX_QUADS)
        self.ids, self.shifts, self.errors, self.valid = (b(4*MAX_QUADS) for _ in range(4))
        self.output = b(16+40*MAX_RESULTS)  # 4 ints: quads, detections, unconverged, spare; then the results
        self.table = np.array(DICT_4X4_50+(APRILTAG_16H5 if apriltag_16h5 else ()), np.uint16)
        self.dictionary = b(2*len(self.table))
        self._write(self.dictionary, self.table)
        self.results_pointer = int(self.output.handle)

    # -- device memory: plain cuda.core buffers --------------------------------------------------------------
    def _buffer(self, nbytes):
        buffer = self.device.allocate(max(4, int(nbytes)), stream=self.stream)
        self.held.append(buffer)
        return buffer

    @staticmethod
    def _ptr(buffer, offset=0):
        return np.intp(int(buffer.handle)+offset)

    def _zero(self, buffer, ints, offset=0):
        _check(driver.cuMemsetD32Async(int(buffer.handle)+offset, 0, ints, self.stream.handle))

    def _read(self, buffer, dtype, count):
        host = np.empty(count, dtype)
        _check(driver.cuMemcpyDtoHAsync(host.ctypes.data, int(buffer.handle), host.nbytes, self.stream.handle))
        self.stream.sync()
        return host

    def _write(self, buffer, array):
        array = np.ascontiguousarray(array)
        _check(driver.cuMemcpyHtoDAsync(int(buffer.handle), array.ctypes.data, array.nbytes, self.stream.handle))
        self.stream.sync()

    def _alloc_image(self, width, height):
        if self.size == (width, height):return
        self.size, n = (width, height), width*height
        self.graphs.clear()
        b = self._buffer
        self.gray, self.fg, self.upload = b(n), b(n), b(n*4)
        self.rows, self.parent, self.cand_of_root = b(4*n), b(4*n), b(4*n)
        self.count, self.sx, self.sy, self.minx, self.maxx, self.miny, self.maxy = (b(4*n) for _ in range(7))

    def _launch(self, name, shape, *args):
        """shape: (width, height) for a 2-D launch over the image, or an int count of threads (blocks with
        block=...): see the callers."""
        if isinstance(shape, tuple):
            config = LaunchConfig(grid=((shape[0]+15)//16, (shape[1]+15)//16, 1), block=(16, 16, 1))
        else:
            config = LaunchConfig(grid=((shape+255)//256, 1, 1), block=(256, 1, 1))
        launch(self.stream, config, self.kernels[name], *args)

    @staticmethod
    def _layout(shape, strides=None):
        if len(shape) not in (2, 3) or min(shape[:2]) < 2:
            raise ValueError("Expected an H×W or H×W×C image at least 2×2 pixels")
        channels = shape[2] if len(shape) == 3 else 1
        if channels not in (1, 3, 4):
            raise ValueError("Expected grayscale, BGR(A) or RGB(A) pixels")
        if strides and (strides[1] != channels or (len(shape) == 3 and strides[2] != 1)):
            raise ValueError("Expected interleaved, contiguous pixels in each CUDA image row")
        return channels

    # -- input ------------------------------------------------------------------------------------------------
    def detect(self, image, rgb=False, read=True):
        """image: numpy array, an object with __cuda_array_interface__, or a pyzed sl.Mat in GPU memory."""
        if hasattr(image, 'get_pointer') and hasattr(image, 'get_step_bytes'):  # ZED: no import of pyzed needed
            import pyzed.sl as sl
            return self.detect_ptr(image.get_pointer(sl.MEM.GPU), image.get_width(), image.get_height(),
                                   image.get_step_bytes(sl.MEM.GPU), image.get_channels(), rgb, read)
        interface = getattr(image, '__cuda_array_interface__', None)
        if interface:
            shape, strides = interface['shape'], interface.get('strides')
            if np.dtype(interface['typestr']) != np.uint8:
                raise ValueError("CUDA image pixels must be uint8")
            channels = self._layout(shape, strides)
            pitch = strides[0] if strides else shape[1]*channels
            return self.detect_ptr(interface['data'][0], shape[1], shape[0], pitch, channels, rgb, read)
        image = np.ascontiguousarray(image, np.uint8)
        channels = self._layout(image.shape)
        height, width = image.shape[:2]
        self._alloc_image(width, height)
        _check(driver.cuMemcpyHtoDAsync(int(self.upload.handle), image.ctypes.data, image.nbytes, self.stream.handle))
        return self.detect_ptr(int(self.upload.handle), width, height, image.strides[0],
                               channels, rgb, read)

    def detect_ptr(self, pointer, width, height, pitch, channels=4, rgb=False, read=True):
        """pointer: a CUDA device address of `height` rows `pitch` bytes apart, `channels` bytes per pixel.
        It must hold finished data: synchronise whatever wrote it before this call. read=False leaves the
        detections on the GPU (see results_pointer) and returns None."""
        self._layout((height, width, channels))
        if not pointer or int(pointer) <= 0 or pitch < width * channels:
            raise ValueError("Expected a non-null device pointer and pitch >= width * channels")
        self._alloc_image(width, height)
        t0 = time.perf_counter()
        key = (int(pointer), int(pitch), width, height, channels, rgb, self.ccl_iterations)  # (the rest is fixed)
        enqueue = lambda: self._enqueue(int(pointer), pitch, channels, rgb)
        if self.use_graph:
            if key not in self.graphs:
                self.graphs[key] = self._capture(enqueue)
            _check(driver.cuGraphLaunch(self.graphs[key], self.stream.handle))
        else:
            enqueue()
        t1 = time.perf_counter()
        if not read:
            self.timings = dict(launch_ms=1000*(t1-t0))
            return None
        raw = self._read(self.output, np.uint8, 16+40*MAX_RESULTS)
        counters, results = raw[:16].view(np.int32), raw[16:].view(np.float32).reshape(MAX_RESULTS, 10)
        self.timings = dict(launch_ms=1000*(t1-t0), total_ms=1000*(time.perf_counter()-t0), quads=int(counters[0]))
        if counters[2] and self.ccl_iterations < 64:  # components were still merging: more rounds, and again
            self.ccl_iterations *= 2
            return self.detect_ptr(pointer, width, height, pitch, channels, rgb, read)
        return [Detection(int(r[0]), r[2:10].reshape(4, 2).copy()) for r in results[:min(int(counters[1]), MAX_RESULTS)]]

    def _capture(self, enqueue):
        """Record everything `enqueue` launches as one CUDA graph."""
        _check(driver.cuStreamBeginCapture(self.stream.handle, driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL))
        enqueue()
        graph = _check(driver.cuStreamEndCapture(self.stream.handle))
        return _check(driver.cuGraphInstantiate(graph, 0))

    # -- the pipeline: every kernel launch of one frame, none waits for the CPU ------------------------------
    def _enqueue(self, pointer, pitch, channels, rgb):
        w, h = self.size
        n, p, i32, f32 = w*h, self._ptr, np.int32, np.float32
        self._zero(self.output, 4)
        self._launch('gray_from_image', (w, h), np.intp(pointer), np.int64(pitch), i32(channels), i32(int(rgb)),
                     i32(w), i32(h), p(self.gray))
        stats = [self.count, self.sx, self.sy, self.minx, self.maxx, self.miny, self.maxy]
        for light in self.polarities:
            for window in self.windows:
                self._zero(self.n_cand, 1)
                neighbours = 2 if light == 2 else 4  # the hole of a frame is 4-connected, so glare cannot leak in
                self._launch('box_rows', (w, h), p(self.gray), i32(w), i32(h), i32(window//2), p(self.rows))
                self._launch('threshold', (w, h), p(self.gray), p(self.rows), i32(w), i32(h), i32(window//2),
                             f32(self.constant), i32(light), p(self.fg))
                self._launch('init_window', n, i32(n), p(self.parent), *map(p, stats), p(self.cand_of_root))
                for _ in range(self.ccl_iterations):
                    self._launch('ccl_merge', (w, h), p(self.fg), p(self.parent), i32(w), i32(h), i32(neighbours), p(self.scratch))
                # one more round: if it still joins components, they had not all merged (flag in the output)
                self._launch('ccl_merge', (w, h), p(self.fg), p(self.parent), i32(w), i32(h), i32(neighbours), p(self.output, 8))
                self._launch('ccl_flatten', n, p(self.fg), p(self.parent), i32(n))
                self._launch('stats', (w, h), p(self.fg), p(self.parent), i32(w), i32(h), *map(p, stats))
                self._launch('pick', n, p(self.count), p(self.minx), p(self.maxx), p(self.miny), p(self.maxy), i32(n),
                             i32(64), i32(n//3), i32(10), i32(3*min(w, h)//4), i32(self.max_candidates), p(self.cand_of_root),
                             p(self.cand_root), p(self.n_cand))
                launch(self.stream, LaunchConfig(grid=(self.max_candidates, 1, 1), block=(256, 1, 1)),
                       self.kernels['corners'], p(self.fg), p(self.parent), i32(w), p(self.cand_root), p(self.n_cand),
                       p(self.minx), p(self.maxx), p(self.miny), p(self.maxy), p(self.sx), p(self.sy), p(self.count),
                       i32(int(light != 0)), p(self.output, 0), p(self.quads), p(self.quad_light))
        quads = p(self.output, 0)
        self._launch('edge_points', MAX_QUADS*4*EDGE_SAMPLES, p(self.gray), i32(w), i32(h), p(self.quads), quads,
                     p(self.edge_points), p(self.edge_ok))
        self._launch('fit_quads', MAX_QUADS, p(self.quads), quads, p(self.edge_points), p(self.edge_ok),
                     p(self.refined), p(self.homographies), p(self.valid))
        self._launch('sample_cells', MAX_QUADS*36, p(self.gray), i32(w), i32(h), p(self.homographies), quads,
                     p(self.cells))
        self._launch('decode_quads', MAX_QUADS, p(self.cells), p(self.quad_light), quads, p(self.dictionary),
                     i32(len(self.table)), i32(len(DICT_4X4_50)), i32(APRILTAG_ID_BASE), i32(self.max_bit_errors), i32(self.max_border_errors), p(self.valid), p(self.ids), p(self.shifts),
                     p(self.errors))
        self._launch('finalize', MAX_QUADS, p(self.refined), quads, p(self.ids), p(self.shifts), p(self.errors),
                     p(self.output, 4), p(self.output, 16))


def marker_pattern(marker, pixels=16):
    """The marker with a one-cell white margin as a grey image: 8 x 8 cells."""
    if not (0 <= marker < len(DICT_4X4_50) or APRILTAG_ID_BASE <= marker < APRILTAG_ID_BASE + len(APRILTAG_16H5)):
        raise ValueError("Expected an ArUco ID 0–49 or AprilTag 16h5 ID 100–129")
    cells = np.ones((8, 8))
    cells[1:7, 1:7] = 0
    code = DICT_4X4_50[marker] if marker < APRILTAG_ID_BASE else APRILTAG_16H5[marker-APRILTAG_ID_BASE]
    cells[2:6, 2:6] = [[(code >> (15-4*r-c)) & 1 for c in range(4)] for r in range(4)]
    return np.kron(cells, np.ones((pixels, pixels))).astype(np.uint8) * 255
