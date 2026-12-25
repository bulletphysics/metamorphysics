# Metamorphysics performance dashboard

Generate local results before opening the dashboard. From the repository root, run

```bash
python3 dashboard/run_benchmarks.py --repeat 3
bash dashboard/serve.sh
```

Open [the local dashboard](http://localhost:8000). Generated results and previews
stay in `dashboard/site/data/`. Inspect them before sharing. Run metadata can
include a hostname, a commit subject and absolute paths in error messages.

- `scenarios.json` – what to benchmark. Scenarios sharing a `group` share a chart, one line per `series` (for example, render_boxes at 64^3 on GPU 0, GPU 1 and both). Add entries here.
- `run_benchmarks.py` – builds metamorphysics from the current checkout into `dashboard/build/` first (`--no-build` to skip), runs scenarios, writes `site/data/runs/<time>_<commit>_<gpu>.json`, rebuilds `index.json`. `run_example.py` explicitly loads that extension so an editable installation cannot override it.
- `publish.sh` – rsync to the server (`PUBLISH_TARGET=user@host:/var/www/html/dashboard`).

    python3 run_benchmarks.py --repeat 3
    PUBLISH_TARGET=user@host:/path/to/dashboard ./publish.sh
    cd site && python3 -m http.server 8000   # preview locally

The site uses static files and a local copy of Chart.js.

Local preview: `./serve.sh` then open http://localhost:8000. Each run also renders `site/data/previews/<commit>_<benchmark>.png`, an animated PNG for each benchmark (`make_preview.py`; `--no-preview` skips it). `render_boxes.py --orbit 15` rotates the camera (degrees per simulated second) and `--capture DIR N` dumps every Nth frame.

Results and the index are saved after each scenario, so the local dashboard can
be opened while collection is still running. Scenarios with `required_gpus: 2`
are marked `skipped` when fewer than two GPUs are visible. Set
`CUDA_VISIBLE_DEVICES` to a GPU UUID to restrict a run to one card. For numeric
indices, use `CUDA_DEVICE_ORDER=PCI_BUS_ID` to match the order in nvidia-smi. Timed-out scenarios are recorded as
failures; failed profiling or previews preserve the timing results and record
their errors in the run JSON. Run collector checks with
`python3 -m unittest discover -s dashboard -p 'test_*.py'`.

## Optional benchmark hook

The installer replaces the local `.git/hooks/post-commit` hook. If you already have a hook, integrate the benchmark command manually.

    ./install_hook.sh     # git post-commit hook: benchmark each new commit in the background (log: hook.log)

The hook runs `run_benchmarks.py --if-new --repeat 3` (rebuild, run, skip if this commit already has a run on this host). Publish separately with `publish.sh`, or add it to the hook once `PUBLISH_TARGET` is set.
Entries are keyed by commit + GPU name + host; runs with uncommitted changes are marked `*`.

## SDF gear stacks

`python3 run_benchmarks.py --only sdf_gears` runs 25x25 and 50x50 grids of ten
gears per stack (6,250 and 25,000 dynamic bodies), plus a profiled run of each
and an animated preview. The headline uses the 50x50 grid. Both sizes use scale
1, 60 Hz contacts, and four SDF collision/physics steps per 1/60 s frame on GPU 0.
Reported ms/step is the demo's ms/frame, including state downloads and finite-state
validation; fps is stack-frames per second. Startup and rendering are excluded
from the headless metric. The profile separates SDF collision detection from
contact solving/integration and validation downloads.

The commands explicitly pass `--module-dir ../../dashboard/build` to avoid
editable installs overriding the freshly built extension. `sdf_dcd.py --capture
DIR N` supplies the preview frames to the existing APNG generator.
