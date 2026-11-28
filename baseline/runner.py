"""Thin wrapper around the *unmodified* Lab 1 code so it can be benchmarked
at arbitrary image/grid sizes.

Lab 1 reads TARGET_SIZE / GRID_SIZE / TILE_SIZE / TILE_FOLDER as module-level
constants, so we patch those globals before each run instead of editing the
original source.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import preprocessing  # noqa: E402  (Lab 1 module)
import mosaic_engine  # noqa: E402  (Lab 1 module)

TILE_DIR = os.path.join(os.path.dirname(_HERE), "tiles")


def configure(image_size: int, grid_size: int, tile_dir: str = TILE_DIR) -> None:
    """Patch the Lab 1 module globals for a given image size and grid size."""
    preprocessing.TARGET_SIZE = image_size
    mosaic_engine.GRID_SIZE = grid_size
    mosaic_engine.TILE_SIZE = image_size // grid_size
    mosaic_engine.TILE_FOLDER = tile_dir


def baseline_mosaic(bgr_img, image_size: int = 512, grid_size: int = 32):
    """Run the full Lab 1 pipeline (preprocess + engine) and return the mosaic."""
    configure(image_size, grid_size)
    pre = preprocessing.preprocess(bgr_img)
    return mosaic_engine.engine(pre)
