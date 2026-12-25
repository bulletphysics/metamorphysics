"""--profile for the examples: per-zone timings, the total, and the time no zone
accounted for.

The zones are Bullet's own MMP_PROFILE zones, collected by the metamorphysics module
(mmp.profile_start / profile_report) - the same table render_boxes.py and the C++
examples print. Like render_boxes.py it skips the first frame, so one-off setup
(kernel loading, first allocations, shader creation) is not counted:

    profiler = profiling.Profiler(args.profile, "dominoes.py")
    while running:
        world.step(dt)
        ...render...
        profiler.frame()          # after each frame (or step, headless)
    profiler.report()

Time your own code by name, instead of leaving it in 'Uninstrumented':

    with profiler.zone("navigate"):
        wp.launch(...)

Zones nest inside and around Bullet's own; with profiling off zone() is a no-op.

The report starts with the scene's size per simulation step, averaged over the profiled steps (and per
frame, when a frame has several): bodies, joints, contact manifolds (a body pair's contact, up to 4
points), contact points and the solver's contact constraint rows. World.step and
World.solve_and_integrate record it themselves (the points are summed on the GPU, only while profiling);
a pipeline of another engine records each step with

    profiler.count_step(bodies, joints, manifolds, points)      # -1 for what it does not know

Then comes the zone hierarchy: `All`, then the main thread and each GPU's worker thread (a scene
split across GPUs steps one thread per GPU, e.g. render_boxes.py --gpus all), with the zones each ran
nested beneath it, as inclusive and self time and calls. Zones may be recorded from any thread.
All minus the main thread's total is time no zone accounted for: rendering, Python, launch overhead
or GPU waits not wrapped in a zone.

--profile-tables adds two flat, additive tables before the hierarchy (an example registers the flag
with add_tables_argument(parser)). The first partitions measured wall time into top-level stages and
"Uninstrumented" time; its rows sum to TOTAL. The second expands those stages into non-overlapping
intervals and sums to PROFILED TIME.
Zones are GPU-synchronised while profiling (profile_start(sync=True)), so the
totals are inflated; read the breakdown rather than the absolute numbers.

--profile-gpu (registered with --profile-tables) times the zones on the GPU instead
(profile_start(gpu=True)): every zone boundary is a CUDA event on the world's stream, an
event node when the step is captured into a CUDA graph, and a zone's time is the GPU time
between its two events. Nothing waits, and World.step keeps its CUDA graph, so the frame
time is as unprofiled. A zone around host work (rendering, Python) shows the time the GPU
spent waiting for it, if any. The contacts of the scene line are counted every 16th step.
"""

import argparse
import contextlib
import time

PROFILE_HELP = ("print the zone hierarchy: inclusive and self time of every measured stage and kernel. "
                "Adds a GPU sync around every zone, so the "
                "totals go up while it is on")
TABLES_HELP = "--profile, plus the flat end-to-end and per-zone tables, which add up to the total"
GPU_HELP = ("--profile, with the zones timed on the GPU by CUDA events (nodes of the captured step): nothing "
            "waits and the step keeps its CUDA graph, so the timings are those of an unprofiled run")

#   Set by --profile-tables; the report prints the flat tables only then.
TABLES = False
#   Set by --profile-gpu: the zones are timed on the GPU.
GPU = False


class _ShowTables(argparse.Action):
    """--profile-tables: implies --profile."""
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        global TABLES
        TABLES = True
        setattr(namespace, self.dest, True)
        setattr(namespace, "profile", True)


class _TimeOnGpu(argparse.Action):
    """--profile-gpu: implies --profile."""
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        global GPU
        GPU = True
        setattr(namespace, self.dest, True)
        setattr(namespace, "profile", True)


def add_tables_argument(parser):
    """Register --profile-tables and --profile-gpu next to an example's own --profile."""
    parser.add_argument("--profile-tables", action=_ShowTables, help=TABLES_HELP)
    parser.add_argument("--profile-gpu", action=_TimeOnGpu, help=GPU_HELP)


def native_report(mmp, label, frames, seconds, unit="step"):
    """mmp.profile_report with the --profile-tables choice. A module built before profile_report took
    tables= rejects it; it always prints the tables, so it is called without."""
    try:
        mmp.profile_report(label, frames, seconds, unit, tables=TABLES)
    except TypeError:
        mmp.profile_report(label, frames, seconds, unit)


def start(mmp):
    """mmp.profile_start as the flags ask: the zones timed on the GPU by CUDA events with --profile-gpu,
    GPU-synchronised otherwise. For examples that drive the collector themselves instead of a Profiler."""
    if GPU:
        try:
            mmp.profile_start(gpu=True)
            return
        except TypeError:   # (a collector of its own, or a module from before gpu=)
            print("--profile-gpu: not supported here, profiling synchronized instead")
    mmp.profile_start()


class Profiler:
    def __init__(self, enabled, label, backend=None, unit="step"):
        self.enabled = bool(enabled)
        self.label = label
        self.unit = unit
        self.frames = 0
        self.started = None
        self.finished = False
        if self.enabled:
            # Resolve after --module-dir has selected the extension. Non-Bullet
            # examples can also import this helper without installing Bullet.
            if backend is None:
                import metamorphysics
                backend = metamorphysics
            self.mmp = backend
            if GPU:
                print("profiling on the GPU: CUDA events at the zone boundaries, nothing waits.")
            else:
                print("profiling on: stage synchronization can inflate timings; "
                      "read the breakdown, not the absolute numbers.")

    def zone(self, name):
        """A context manager timing its body as zone `name` in the table."""
        if not self.enabled or self.finished:
            return _NO_ZONE
        return _Zone(self.mmp, name)

    def count_step(self, bodies, joints, manifolds, points=-1, rows=-1, row_rule="", world=0):
        """Record one simulation step's scene size (World does this itself); -1 for what is unknown.
        `world` tells several apart."""
        if self.enabled and self.started is not None and not self.finished:
            self.mmp.profile_count_step(world, int(bodies), int(joints), int(manifolds), int(points), int(rows), row_rule)

    def frame(self):
        """Call once per frame, after it. The first call starts collecting."""
        if not self.enabled or self.finished:
            return
        if self.started is None:
            start(self.mmp)
            self.mmp.profile_reset()
            self.started = time.perf_counter()
        else:
            self.frames += 1
            self.ended = time.perf_counter()  # wall time ends with the last frame, not at report()

    def report(self):
        if not self.enabled or self.finished:
            return
        self.finished = True
        if self.started is not None:
            self.mmp.profile_stop()
        if self.started is None or not self.frames:
            print("No frames profiled; run at least 2 frames to get past warmup.")
            return
        seconds = self.ended - self.started
        native_report(self.mmp, self.label, self.frames, seconds, self.unit)


_NO_ZONE = contextlib.nullcontext()


class _Zone:
    __slots__ = ("mmp", "name")

    def __init__(self, mmp, name):
        self.mmp = mmp
        self.name = name

    def __enter__(self):
        self.mmp.profile_enter(self.name)

    def __exit__(self, *exc):
        self.mmp.profile_leave()


STAGE_PROFILE_HELP = ("print the synchronized stage hierarchy on exit, skipping the first frame; "
                      "All is the wall time, so time outside measured stages shows as the difference")


class StageProfiler(Profiler):
    """Explicit stage timing for examples without Bullet's native zone collector.

    Supply a GPU drain (Warp synchronize or OpenGL glFinish) for GPU work.
    CPU-only stages need no synchronization callback. Zones may be nested.
    """
    def __init__(self, enabled, label, synchronize=lambda: None, unit="step"):
        super().__init__(enabled, label, _StageCollector(synchronize), unit)


class _StageCollector:
    def __init__(self, synchronize):
        self.synchronize = synchronize
        self.active = False
        self.profile_reset()

    def profile_reset(self):
        self.stack = []
        self.totals = {}
        self.roots = {}
        self.parents = set()
        self.tree = {}      # path of zone names -> [inclusive, self, calls]
        self.scene = {}
        self.serial = 0

    def profile_count_step(self, world, bodies, joints, manifolds, points=-1, rows=-1, row_rule=""):
        if self.active:
            s = self.scene.setdefault(world, dict(steps=0, values=[0.0] * 5, known=[0] * 5, first=self.serial,
                                                  last=self.serial, rule=""))
            s["steps"] += 1
            s["last"] = self.serial
            self.serial += 1
            for k, v in enumerate((bodies, joints, manifolds, points, rows)):
                if v >= 0:
                    s["values"][k] += v
                    s["known"][k] += 1
            s["rule"] = row_rule or s["rule"]

    def profile_start(self):
        self.synchronize()
        self.active = True

    def profile_stop(self):
        self.synchronize()
        self.active = False

    def profile_enter(self, name):
        if self.active:
            self.synchronize()
            if self.stack:
                self.parents.add(self.stack[-1][0])
            self.stack.append([name, time.perf_counter(), 0.0])

    def profile_leave(self):
        if not self.active:
            return
        self.synchronize()
        name, start, children = self.stack.pop()
        elapsed = time.perf_counter() - start
        row = self.totals.setdefault(name, [0.0, 0.0, 0])
        row[0] += elapsed - children
        row[1] += elapsed
        row[2] += 1
        node = self.tree.setdefault(tuple(f[0] for f in self.stack) + (name,), [0.0, 0.0, 0])
        node[0] += elapsed
        node[1] += elapsed - children
        node[2] += 1
        if self.stack:
            self.stack[-1][2] += elapsed
        else:
            self.roots[name] = self.roots.get(name, 0.0) + elapsed

    def profile_report(self, label, frames, seconds, unit="step", tables=False):
        print(f'\n--- {label}: profile over {frames} {unit}s ({seconds:.3f} s wall) ---')
        if self.scene:
            # As ProfileZones.h: interleaved worlds are one scene and add up; successive ones are averaged.
            rows = list(self.scene.values())
            together = any(a["first"] < b["first"] <= a["last"] for a in rows for b in rows)
            steps = sum(r["steps"] for r in rows)
            have = [any(r["known"][k] for r in rows) for k in range(5)]
            total = [sum(r["values"][k] for r in rows) for k in range(5)]
            if together:
                avg = [sum(r["values"][k] / r["steps"] for r in rows) for k in range(5)]
            else:
                avg = [t / steps for t in total]
            number = lambda v: ("%.1f" if v < 100 and v != int(v) else "%.0f") % v   # as ProfileZones.h
            parts = ["%s bodies" % number(avg[0]), "%s joints" % number(avg[1])]
            names = (None, None, "contact manifolds", "contact points", "contact constraint rows")
            parts += ["%s %s" % (number(avg[k]), names[k]) for k in (2, 3, 4) if have[k]]
            line = "Scene, averaged over the profiled simulation steps: " + ", ".join(parts) + " per step"
            rule = next((r["rule"] for r in rows if r["rule"]), "")
            if rule and have[4]:
                line = line.replace(" contact constraint rows", " contact constraint rows (%s)" % rule)
            if len(rows) > 1:
                line += ' (%d worlds %s)' % (len(rows), 'together' if together else 'one after another')
            steps_per_unit = steps / (len(rows) if together else 1) / max(frames, 1)
            if unit != 'step' or abs(steps_per_unit - 1) > 0.05:
                line += '; %.2f simulation steps per %s' % (steps_per_unit, unit)
                line += ''.join(', %s %s' % (number(total[k] / max(frames, 1)), names[k]) for k in (2, 3) if have[k])
                line += ' per %s' % unit
            print(line)
        if tables:
            self._print_tables(frames, seconds, unit)
        self._print_hierarchy(frames, seconds, unit)

    def _print_tables(self, frames, seconds, unit):
        scale = 1000.0 / frames
        accounted = sum(row[0] for row in self.totals.values())
        def header():
            print(f'{"stage":62s} {("ms/"+unit):>11s} {"% of time":>9s}')
        def row(name, elapsed):
            percent = 100.0 * elapsed / seconds if seconds > 0 else 0.0
            print(f'{name:62s} {elapsed*scale:11.3f} {percent:8.1f}%')
        print('\nEnd-to-end time: these rows add up to TOTAL.')
        header()
        for name, elapsed in sorted(self.roots.items(), key=lambda item: -item[1]):
            row(name, elapsed)
        row('Uninstrumented', seconds-accounted)
        row('TOTAL', seconds)
        print('\nInside the profiled stages: an alternative, finer breakdown.')
        print('Each interval appears once below; these rows add up to PROFILED TIME.')
        header()
        for name, (own, total, calls) in sorted(self.totals.items(), key=lambda item: -item[1][0]):
            row('Other work in '+name if name in self.parents else name, own)
        row('PROFILED TIME', accounted)

    def _print_hierarchy(self, frames, seconds, unit):
        """As ProfileZones.h: All (the wall time), the main thread's total, and its zones nested beneath it."""
        if not self.tree:
            return
        scale = 1000.0 / frames
        print('\nZone hierarchy: All is the wall time; the main thread lists its own total and the zones it ran.')
        print(f'{"zone (ms/"+unit+")":62s} {"inclusive":>11s} {"self":>11s} {"calls":>9s}')
        print(f'{"-"*62} {"-"*11} {"-"*11} {"-"*9}')
        print(f'{"All":62s} {seconds*scale:11.3f} {"":11s} {"":9s}')
        busy = sum(row[0] for path, row in self.tree.items() if len(path) == 1)
        print(f'{"  main thread":62s} {busy*scale:11.3f} {"":11s} {"":9s}')
        def children(parent):
            rows = [(path, row) for path, row in self.tree.items()
                    if len(path) == len(parent) + 1 and path[:len(parent)] == parent]
            for path, (inclusive, own, calls) in sorted(rows, key=lambda item: -item[1][0]):
                if inclusive * scale < 1e-3:
                    continue    # under a microsecond per unit
                name = '  ' * (len(path) + 1) + path[-1]
                print(f'{name:62s} {inclusive*scale:11.3f} {own*scale:11.3f} {calls/frames:9.2f}')
                children(path)
        children(())
