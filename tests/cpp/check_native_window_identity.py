# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native lookup with a foreign same-title window and a stale client ID."""

import ctypes as c
import os
import subprocess
import sys

from check_fmcw_x11 import find_window, xlib

TITLE = b"Radar CI window identity"


def create_window(lib, display, root):
    lib.XCreateSimpleWindow.argtypes = [
        c.c_void_p,
        c.c_ulong,
        c.c_int,
        c.c_int,
        c.c_uint,
        c.c_uint,
        c.c_uint,
        c.c_ulong,
        c.c_ulong,
    ]
    lib.XCreateSimpleWindow.restype = c.c_ulong
    lib.XStoreName.argtypes = [c.c_void_p, c.c_ulong, c.c_char_p]
    lib.XMapWindow.argtypes = [c.c_void_p, c.c_ulong]
    lib.XDestroyWindow.argtypes = [c.c_void_p, c.c_ulong]
    lib.XChangeProperty.argtypes = [
        c.c_void_p,
        c.c_ulong,
        c.c_ulong,
        c.c_ulong,
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_int,
    ]
    window = lib.XCreateSimpleWindow(display, root, 0, 0, 32, 32, 0, 0, 0)
    lib.XStoreName(display, window, TITLE + b" - Workflow")
    change_property(lib, display, window, b"_NET_WM_PID", 6, os.getpid())
    lib.XMapWindow(display, window)
    lib.XSync(display, 0)
    return window


def change_property(lib, display, window, name, kind, *values):
    atom = lib.XInternAtom(display, name, 0)
    words = (c.c_ulong * len(values))(*values)
    lib.XChangeProperty(display, window, atom, kind, 32, 0, words, len(values))


def check():
    lib = xlib()
    display = lib.XOpenDisplay(None)
    assert display, "Cannot open the private test display"
    try:
        root = lib.XDefaultRootWindow(display)
        if "--decoy" in sys.argv:
            print(create_window(lib, display, root), flush=True)
            sys.stdin.read(1)
            return

        live = create_window(lib, display, root)
        stale = create_window(lib, display, root)
        lib.XDestroyWindow(display, stale)
        with subprocess.Popen(
            [sys.executable, __file__, "--decoy"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as decoy:
            try:
                assert decoy.stdout is not None
                foreign = int(decoy.stdout.readline())
                assert find_window(lib, display, root, TITLE, pid=os.getpid()) == live
                change_property(lib, display, root, b"_NET_CLIENT_LIST", 33, stale, foreign, live)
                lib.XSync(display, 0)
                assert find_window(lib, display, root, TITLE, pid=os.getpid()) == live
                assert find_window(lib, display, root, TITLE, pid=decoy.pid) == foreign
            finally:
                if decoy.stdin is not None:
                    decoy.stdin.close()
                assert decoy.wait(timeout=5) == 0
    finally:
        lib.XCloseDisplay(display)


if __name__ == "__main__":
    check()
