#!/usr/bin/env python3
"""Run the scenarios in scenarios.json and write one run file into site/data/runs/,
then regenerate site/data/index.json (the list the web page loads).

    python3 run_benchmarks.py                 # all scenarios
    python3 run_benchmarks.py --only pyramid  # ids containing "pyramid"
    python3 run_benchmarks.py --repeat 3      # best of N (min ms/step)
    python3 run_benchmarks.py --reindex       # only rebuild index.json
    python3 run_benchmarks.py --if-new        # skip if this commit already has a run (used by the git hook)
"""
import argparse, json, os, re, shutil, signal, subprocess, sys, time, datetime
from pathlib import Path
if __package__:
    from .run_example import example_command
else:
    from run_example import example_command

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PYDIR = REPO / "examples/python"
DATA = HERE / "site/data"


def sh(cmd, cwd=REPO):
    try:
        return subprocess.check_output(cmd, shell=True, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def visible_gpus():
    """nvidia-smi lists physical GPUs even when CUDA has a visibility mask."""
    rows = sh("nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader")
    devices = [row.split(", ", 3) for row in rows.splitlines() if row.count(", ") >= 3]
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return devices
    visible = []
    for token in mask.split(","):
        token = token.strip()
        matches = [gpu for gpu in devices if token == gpu[0] or
                   (token.startswith("GPU-") and gpu[1].startswith(token))]
        if len(matches) != 1 or matches[0] in visible:
            break
        visible.append(matches[0])
    return visible


def cuda_version():
    return sh("nvcc --version | sed -n 's/.*release \\([0-9.]*\\).*/\\1/p'")


def environment():
    gpu = visible_gpus()
    name, driver = gpu[0][2:] if gpu else ("unknown", "unknown")
    return {
        "gpu": name, "driver": driver, "gpu_count": len(gpu),
        "cuda": cuda_version(),
        "host": os.uname().nodename,
        "commit": sh("git rev-parse --short HEAD"),
        "commit_date": sh("git log -1 --format=%cI"),
        "subject": sh("git log -1 --format=%s"),
        # (the dashboard's own files do not count: a run's new result files, or a newer scenarios.json copied
        # into an older checkout's worktree to backfill a scenario, would mark a clean commit dirty)
        "dirty": bool(sh("git status --porcelain -- . ':(exclude)dashboard'")),
    }


BUILD = HERE / "build"


def build_module():
    """Build metamorphysics from this checkout into dashboard/build/, so an entry measures the commit it is
    labelled with. It is used through PYTHONPATH, so it never touches the installed environment and
    several checkouts can be benchmarked side by side."""
    configure = ["cmake", "-S", str(REPO), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DPython_EXECUTABLE={sys.executable}",
                 "-DMMP_BUILD_PPO=OFF", "-DMMP_BUILD_BROWSER=OFF", "-DMMP_BUILD_CPU_ENGINE=OFF"]
    if shutil.which("ninja"):
        configure[1:1] = ["-G", "Ninja"]
    for cmd in (configure, ["cmake", "--build", str(BUILD), "-j"]):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def parse_profile(out):
    """The --profile-tables end-to-end table: ms/frame per stage (rows sum to TOTAL)."""
    t = re.search(r"End-to-end time.*?\n-+[ -]*\n(.*?)\n\n", out, re.S)
    stages = {}
    for line in (t.group(1).splitlines() if t else []):
        r = re.match(r"(.+?)\s+([\d.]+)\s+[\d.]+%$", line.strip())
        if r and r.group(1) != "TOTAL":
            stages[r.group(1)] = float(r.group(2))
    return stages


def display_first_cuda_devices():
    """Order GPUs so the active display/OpenGL GPU is CUDA device 0 (zero-copy CUDA-GL interop).
    Respects an explicit CUDA_VISIBLE_DEVICES set by the caller."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return None
    rows = sh("nvidia-smi --query-gpu=index,display_active --format=csv,noheader")
    parsed = [row.split(", ", 1) for row in rows.splitlines() if row.count(", ") >= 1]
    if len(parsed) < 2:
        return None
    active = [idx for idx, disp in parsed if disp.strip().lower() == "enabled"]
    if not active or active[0] == parsed[0][0]:
        return None
    ordered = active + [idx for idx, _ in parsed if idx not in active]
    return ",".join(ordered)


def run(cmd, timeout):
    env = dict(os.environ, PYTHONPATH=str(BUILD) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    order = display_first_cuda_devices()
    if order is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = order
    return run_command(example_command(cmd), timeout, cwd=PYDIR, env=env)


def run_command(cmd, timeout, *, cwd, env):
    with subprocess.Popen(cmd, cwd=cwd, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)


def run_one(sc, rx, repeat, *, execute=None):
    """ms_step is the best of `repeat` plain runs (comparable across GPU counts). Unless the
    scenario sets "profile": false, one extra --profile-tables run records the per-stage ms/frame; it is
    GPU-synchronised and (with vsync) paced by the display, so only the stage split is kept."""
    rx = re.compile(sc["metric_regex"]) if "metric_regex" in sc else rx
    execute = execute or run
    timeout = sc.get("timeout", 900)
    best = None
    for _ in range(repeat):
        t0 = time.time()
        try:
            p = execute(sc["cmd"], timeout)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "error": "Timed out after %s seconds" % timeout}
        m = rx.search(p.stdout)
        if p.returncode or not m:
            return {"status": "fail", "error": (p.stderr or p.stdout)[-500:]}
        steps = m.groupdict().get("steps")  # (or the scenario's "steps", when the output does not print them)
        r = {"status": "ok", "steps": int(steps) if steps else sc.get("steps", 0), "ms_step": float(m["ms_step"]), "fps": float(m.groupdict().get("fps") or 0), "wall_s": round(time.time() - t0, 1)}
        if best is None or r["ms_step"] < best["ms_step"]:
            best = r
    if sc.get("envs"):
        best["fps"] = round(sc["envs"] * 1000.0 / best["ms_step"], 1)
    if sc.get("profile", True):
        try:
            profile = execute(sc["cmd"] + " --profile-tables", timeout)
        except subprocess.TimeoutExpired:
            best["profile_error"] = "Timed out after %s seconds" % timeout
            return best
        if profile.returncode:
            best["profile_error"] = (profile.stderr or profile.stdout)[-500:]
            return best
        stages = parse_profile(profile.stdout)  # empty with >1 GPU
        if stages:
            best["stages"] = stages
    return best


def reindex():
    runs = []
    for f in sorted((DATA / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        runs.append({"file": "runs/" + f.name, "timestamp": r["timestamp"], "commit": r["env"]["commit"],
                     "gpu": r["env"]["gpu"], "subject": r["env"].get("subject", "")})
    cfg = json.loads((HERE / "scenarios.json").read_text())
    scen = cfg["scenarios"]
    temporary = DATA / "index.tmp"
    temporary.write_text(json.dumps(
        {"updated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         "benchmarks": [{k: b[k] for k in ("id", "title", "blurb", "headline")} for b in cfg["benchmarks"]],
         "scenarios": [{"id": s["id"], "benchmark": s["benchmark"], "group": s.get("group", s["id"]), "series": s.get("series", "")} for s in scen], "runs": runs}, indent=1))
    temporary.replace(DATA / "index.json")
    print("index.json: %d runs" % len(runs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--if-new", action="store_true", help="skip when this commit (clean tree) already has a run on this host")
    ap.add_argument("--no-build", action="store_true", help="use the module already in dashboard/build (default: rebuild it)")
    ap.add_argument("--no-preview", action="store_true", help="skip the animated PNG of the scene")
    ap.add_argument("--reindex", action="store_true")
    a = ap.parse_args()
    if a.repeat < 1:
        ap.error("--repeat must be at least 1")
    (DATA / "runs").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    if not a.reindex:
        cfg = json.loads((HERE / "scenarios.json").read_text())
        selected = [sc for sc in cfg["scenarios"] if a.only in sc["id"]]
        if not selected:
            ap.error("no scenarios match --only %r" % a.only)
        rx = re.compile(cfg["metric_regex"])
        env = environment()
        if a.if_new and not env["dirty"] and any(
                (lambda r: r.get("complete", True) and r["env"]["commit"] == env["commit"] and r["env"]["host"] == env["host"])(json.loads(f.read_text()))
                for f in (DATA / "runs").glob("*.json")):
            print("commit %s already recorded; skipping" % env["commit"])
            return reindex()
        if not a.no_build:
            print("building metamorphysics", env["commit"], flush=True)
            build_module()
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", env["gpu"]).strip("-")
        out = DATA / "runs" / ("%s_%s_%s.json" % (ts[:19].replace(":", ""), env["commit"], gpu))
        results = {}
        run = {"timestamp": ts, "env": env, "results": results, "complete": False}

        def save():
            temporary = out.with_suffix(".tmp")
            temporary.write_text(json.dumps(run, indent=1))
            temporary.replace(out)
            reindex()

        gpu_count = env["gpu_count"]
        for sc in selected:
            print("running", sc["id"], flush=True)
            if sc.get("required_gpus", 1) > gpu_count:
                results[sc["id"]] = {"status": "skipped", "error": "Requires %s GPUs, %s visible" % (sc["required_gpus"], gpu_count)}
            else:
                results[sc["id"]] = run_one(sc, rx, a.repeat)
            print("  ", results[sc["id"]], flush=True)
            save()
        if not a.no_preview:
            from make_preview import make_preview
            run["previews"] = {}
            for b in cfg["benchmarks"]:
                if any(s["benchmark"] == b["id"] and a.only in s["id"] for s in cfg["scenarios"]):
                    rel = "previews/%s_%s.png" % (env["commit"], b["id"])
                    print("rendering", rel, flush=True)
                    try:
                        make_preview(DATA / rel, b["preview"]["cmd"], b["preview"].get("fps", 20), b["preview"].get("width", 480))
                        run["previews"][b["id"]] = rel
                    except Exception as error:
                        run.setdefault("preview_errors", {})[b["id"]] = str(error)
                        print("preview failed:", error, flush=True)
                    save()
        run["complete"] = True
        save()
        print("wrote", out)
    reindex()


if __name__ == "__main__":
    sys.exit(main())
