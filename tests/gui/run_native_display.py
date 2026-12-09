# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a native GUI probe on the invoking desktop display."""

import ctypes as c
import os
import subprocess
import sys


def display_available():
    if not os.environ.get("DISPLAY"):
        return False
    lib = c.CDLL("libX11.so.6")
    lib.XOpenDisplay.argtypes = [c.c_char_p]
    lib.XOpenDisplay.restype = c.c_void_p
    lib.XCloseDisplay.argtypes = [c.c_void_p]
    lib.XCloseDisplay.restype = c.c_int
    display = lib.XOpenDisplay(None)
    if not display:
        return False
    lib.XCloseDisplay(display)
    return True


def main(command):
    if not command:
        print("Native display launcher requires a probe command", file=sys.stderr)
        return 1
    try:
        if not display_available():
            print(
                f"Native desktop display unavailable (DISPLAY={os.environ.get('DISPLAY', '')!r}); "
                "run from an authorized desktop session with --no-xvfb",
                file=sys.stderr,
            )
            return 1
    except OSError as error:
        print(f"Native display check failed: {error}", file=sys.stderr)
        return 1
    result = subprocess.run(command, check=False).returncode
    return result if result >= 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
