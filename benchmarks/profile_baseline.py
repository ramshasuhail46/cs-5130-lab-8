"""Profile the Lab 1 baseline with cProfile in a clean process.

Usage:  python benchmarks/profile_baseline.py SIZE GRID OUT.prof
(Running cProfile inside a Jupyter kernel also captures the kernel's own
event-loop activity, so the notebook runs this script and loads the .prof.)
"""
import contextlib
import cProfile
import io
import os
import sys

import cv2 as cv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "baseline"))
import runner  # noqa: E402

size, grid, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
img = cv.imread(os.path.join(ROOT, "sample_images", "test_suite", f"test_{size}.png"))
runner.configure(size, grid)
with contextlib.redirect_stdout(io.StringIO()):
    runner.baseline_mosaic(img, size, grid)          # warm-up (imports, OpenCV init)
    prof = cProfile.Profile()
    prof.enable()
    runner.baseline_mosaic(img, size, grid)
    prof.disable()
prof.dump_stats(out)
