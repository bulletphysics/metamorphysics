"""Regression checks for benchmark collection (no GPU required)."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_benchmarks as runner
from run_example import example_command


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.scenario = {"id": "sample", "cmd": "python3 sample.py", "timeout": 1}
        self.regex = re.compile(r"(?P<steps>\d+) steps (?P<ms_step>[\d.]+) ms")

    def test_visible_gpus(self):
        devices = "0, GPU-0123, Model A, 590\n1, GPU-0456, Model B, 590"
        with patch.object(runner, "sh", return_value=devices), patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(len(runner.visible_gpus()), 2)
            for mask, expected in (("0", ["0"]), ("1,0", ["1", "0"]), ("GPU-0123", ["0"]),
                                   ("GPU-04", ["1"]), ("GPU-0", []), ("", []),
                                   ("-1", []), ("0,-1,1", ["0"]), ("0,0", ["0"])):
                with self.subTest(mask=mask):
                    os.environ["CUDA_VISIBLE_DEVICES"] = mask
                    self.assertEqual([gpu[0] for gpu in runner.visible_gpus()], expected)

    def test_display_first_cuda_devices(self):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with patch.object(runner, "sh", return_value="0, Disabled\n1, Enabled"):
                self.assertEqual(runner.display_first_cuda_devices(), "1,0")
            with patch.object(runner, "sh", return_value="0, Enabled\n1, Disabled"):
                self.assertIsNone(runner.display_first_cuda_devices())
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            with patch.object(runner, "sh", return_value="0, Disabled\n1, Enabled"):
                self.assertIsNone(runner.display_first_cuda_devices())

    def test_timeout_is_recorded(self):
        with patch.object(runner, "run", side_effect=subprocess.TimeoutExpired("sample", 1)):
            result = runner.run_one(self.scenario, self.regex, 1)
        self.assertEqual(result["status"], "fail")
        self.assertIn("Timed out", result["error"])

    def test_profile_timeout_preserves_measurement(self):
        measured = subprocess.CompletedProcess([], 0, "100 steps 2.5 ms", "")
        with patch.object(runner, "run", side_effect=[measured, subprocess.TimeoutExpired("sample", 1)]):
            result = runner.run_one(self.scenario, self.regex, 1)
        self.assertEqual(result["ms_step"], 2.5)
        self.assertEqual(result["status"], "ok")
        self.assertIn("profile_error", result)

    def test_failed_profile_does_not_supply_stages(self):
        measured = subprocess.CompletedProcess([], 0, "100 steps 2.5 ms", "")
        failed = subprocess.CompletedProcess([], 1, "", "profile failed")
        with patch.object(runner, "run", side_effect=[measured, failed]):
            result = runner.run_one(self.scenario, self.regex, 1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["profile_error"], "profile failed")
        self.assertNotIn("stages", result)

    def test_steps_from_scenario_when_output_has_none(self):
        measured = subprocess.CompletedProcess([], 0, "64 humanoids: 1.250 ms per step", "")
        scenario = dict(self.scenario, steps=200, envs=64, profile=False)
        with patch.object(runner, "run", return_value=measured):
            result = runner.run_one(scenario, re.compile(r"(?P<ms_step>[\d.]+) ms per step"), 1)
        self.assertEqual((result["status"], result["steps"], result["ms_step"]), ("ok", 200, 1.25))
        self.assertEqual(result["fps"], 51200.0)

    def test_wrapper_preserves_quoted_arguments(self):
        args = example_command('python3 sample.py --name "two words"')
        self.assertEqual(Path(args[1]).name, "run_example.py")
        self.assertEqual(args[2:], ["sample.py", "--name", "two words"])

    def test_checkpoint_and_skip_and_failed_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "metric_regex": self.regex.pattern,
                "benchmarks": [{"id": "demo", "title": "Demo", "blurb": "Demo", "headline": "sample",
                                "preview": {"cmd": "python3 sample.py"}}],
                "scenarios": [dict(self.scenario, benchmark="demo"),
                              dict(self.scenario, id="dual", benchmark="demo", required_gpus=2)],
            }
            (root / "scenarios.json").write_text(json.dumps(config))
            env = {"commit": "abc", "gpu": "Test", "gpu_count": 1, "host": "host", "dirty": False}

            def preview(*args):
                saved = list((root / "data/runs").glob("*.json"))
                self.assertEqual(len(saved), 1)
                checkpoint = json.loads(saved[0].read_text())
                self.assertEqual(checkpoint["results"]["sample"]["status"], "ok")
                self.assertFalse(checkpoint["complete"])
                raise RuntimeError("No display")

            with patch.object(runner, "HERE", root), patch.object(runner, "DATA", root / "data"), \
                    patch.object(runner, "environment", return_value=env), \
                    patch.object(runner, "sh", return_value="0"), \
                    patch.object(runner, "run_one", return_value={"status": "ok", "ms_step": 2.5}) as run_one, \
                    patch("make_preview.make_preview", side_effect=preview), \
                    patch("sys.argv", ["run_benchmarks.py", "--no-build"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            self.assertEqual(run_one.call_count, 1)
            run = json.loads(next((root / "data/runs").glob("*.json")).read_text())
            self.assertEqual(run["results"]["dual"]["status"], "skipped")
            self.assertEqual(run["preview_errors"]["demo"], "No display")
            self.assertTrue(run["complete"])
            self.assertEqual(len(json.loads((root / "data/index.json").read_text())["runs"]), 1)


if __name__ == "__main__":
    unittest.main()
