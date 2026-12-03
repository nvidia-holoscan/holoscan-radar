# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a native GUI probe, skipping only when its X11 display cannot be opened."""

import ctypes as c
import os
import subprocess
import sys

SKIP = 77


def require_cuda():
    driver = c.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [c.c_uint]
    driver.cuInit.restype = c.c_int
    driver.cuDeviceGetCount.argtypes = [c.POINTER(c.c_int)]
    driver.cuDeviceGetCount.restype = c.c_int
    status = driver.cuInit(0)
    if status:
        raise RuntimeError(f"CUDA initialization failed: driver error {status}")
    count = c.c_int()
    status = driver.cuDeviceGetCount(c.byref(count))
    if status or count.value < 1:
        raise RuntimeError(f"CUDA device query failed: driver error {status}, count {count.value}")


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
        # Missing CUDA is always a failure, including on a host without a display.
        require_cuda()
        if not display_available():
            print(
                f"SKIP: native X11 display unavailable (DISPLAY={os.environ.get('DISPLAY', '')!r}); "
                "provide a desktop display and X11 authorization",
                flush=True,
            )
            return SKIP
        result = subprocess.run(command, check=False).returncode
        # Only this launcher's display check may produce a CTest skip.
        return result if result >= 0 and result != SKIP else 1
    except (OSError, RuntimeError) as error:
        print(f"Native display test failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
