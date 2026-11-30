# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep unavailable displays distinct from CUDA and GUI failures."""

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "native_display", ROOT / "tests/gui/run_native_display.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class NativeDisplay(unittest.TestCase):
    def test_cuda_failure_never_skips(self):
        with patch.object(launcher, "require_cuda", side_effect=RuntimeError("no GPU")):
            with patch.object(launcher, "display_available") as display:
                self.assertEqual(launcher.main(["probe"]), 1)
                display.assert_not_called()

    def test_unavailable_display_skips_without_starting_probe(self):
        with patch.object(launcher, "require_cuda"):
            with patch.object(launcher, "display_available", return_value=False):
                with patch.object(launcher.subprocess, "run") as run:
                    self.assertEqual(launcher.main(["probe"]), 77)
                    run.assert_not_called()

    def test_probe_failures_are_not_skipped(self):
        with patch.object(launcher, "require_cuda"):
            with patch.object(launcher, "display_available", return_value=True):
                for code, expected in [(0, 0), (1, 1), (77, 1), (-11, 1)]:
                    with self.subTest(code=code):
                        with patch.object(
                            launcher.subprocess,
                            "run",
                            return_value=subprocess.CompletedProcess(["probe"], code),
                        ):
                            self.assertEqual(launcher.main(["probe"]), expected)

    def test_missing_display_does_not_load_xlib(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(launcher.c, "CDLL") as library:
                self.assertFalse(launcher.display_available())
                library.assert_not_called()

    def test_wrapper_disables_outer_xvfb_only_for_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wrapper = root / "holoscan-radar"
            wrapper.write_bytes((ROOT / "holoscan-radar").read_bytes())
            cli = root / "holoscan"
            cli.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            cli.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
            for command in ("test", "run-container"):
                result = subprocess.check_output(
                    ["bash", str(wrapper), command], env=env, text=True
                ).splitlines()
                self.assertEqual(result, [command, "--no-xvfb"] if command == "test" else [command])
