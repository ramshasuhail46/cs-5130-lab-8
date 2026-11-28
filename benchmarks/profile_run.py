"""Run cProfile on the Lab 1 code or the Lab 8 code and print the top functions.

Usage: python benchmarks/profile_run.py lab1|lab8 SIZE GRID

I run this as a separate script because cProfile inside Jupyter also
picks up the notebook's own background work.
"""
import contextlib
import cProfile
import io
import pstats
import sys
from pathlib import Path

import cv2 as cv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))

import runner
from mosaic_generator import MosaicBuilder, TileManager

version, size, grid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bgr = cv.imread(str(ROOT / "sample_images" / "test_suite" / f"test_{size}.png"))
rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)

if version == "lab1":
    def run():
        with contextlib.redirect_stdout(io.StringIO()):
            runner.baseline_mosaic(bgr, size, grid)
else:
    builder = MosaicBuilder(TileManager(ROOT / "tiles"), grid_size=grid, image_size=size)

    def run():
        builder.create_mosaic(rgb)

run()  # warm-up
profiler = cProfile.Profile()
profiler.enable()
run()
profiler.disable()

stats = pstats.Stats(profiler).strip_dirs()
stats.sort_stats("cumulative").print_stats(12)
stats.sort_stats("tottime").print_stats(8)
