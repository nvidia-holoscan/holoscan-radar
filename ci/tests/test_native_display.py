# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Desktop-display native GUI runs fail instead of skipping."""

import importlib.util
import os
import subprocess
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
    def test_unavailable_display_fails_without_starting_probe(self):
        with patch.object(launcher, "display_available", return_value=False):
            with patch.object(launcher.subprocess, "run") as run:
                self.assertEqual(launcher.main(["probe"]), 1)
                run.assert_not_called()

    def test_missing_xlib_fails(self):
        with patch.object(launcher, "display_available", side_effect=OSError("libX11")):
            self.assertEqual(launcher.main(["probe"]), 1)

    def test_probe_results_pass_through(self):
        with patch.object(launcher, "display_available", return_value=True):
            for code, expected in [(0, 0), (1, 1), (77, 77), (-11, 1)]:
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


if __name__ == "__main__":
    unittest.main()
