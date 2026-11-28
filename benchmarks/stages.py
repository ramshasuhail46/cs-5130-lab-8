"""The optimizations added one at a time, so I can time each one.

stage0: Lab 1 code
stage1: + tiles loaded once and kept in memory
stage2: + removed the unused np.unique palette step
stage3: + k-d tree matching and no nested paste loop
(stage 4 is the final mosaic_generator package with the faster k-means)
"""
import contextlib
import io
import os
import sys

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baseline"))
import mosaic_engine
import preprocessing
import runner

tile_cache = {}


def load_tiles_once(tile_px):
    """Load and resize the tiles the first time, then reuse them."""
    if tile_px not in tile_cache:
        names = sorted(os.listdir(runner.TILE_DIR))
        tiles = np.array([cv.resize(cv.imread(os.path.join(runner.TILE_DIR, n)), (tile_px, tile_px),
                                    interpolation=cv.INTER_AREA) for n in names if n.endswith(".png")])
        q = tile_px // 4
        avg = tiles[:, q:3 * q, q:3 * q].mean(axis=(1, 2)).astype(np.uint8)
        lab = cv.cvtColor(avg.reshape(1, -1, 3), cv.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        tile_cache[tile_px] = (tiles, lab, cKDTree(lab))
    return tile_cache[tile_px]


def lab1_match_and_paste(cell_avg, tiles, lab, grid, tile_px):
    """Lab 1's matching (all distances) and pasting (nested loop)."""
    cell_lab = cv.cvtColor(np.clip(cell_avg, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB).astype(np.float32)
    dist = ((cell_lab[:, :, None, :] - lab[None, None, :, :]) ** 2).sum(axis=-1)
    best = dist.argmin(axis=-1)
    canvas = np.zeros((grid * tile_px, grid * tile_px, 3), np.uint8)
    for i in range(grid):
        for j in range(grid):
            canvas[i * tile_px:(i + 1) * tile_px, j * tile_px:(j + 1) * tile_px] = tiles[best[i, j]]
    return canvas


def stage0(bgr, size, grid):
    """Original Lab 1 code."""
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.baseline_mosaic(bgr, size, grid)


def stage1(bgr, size, grid):
    """Lab 1 with the tiles kept in memory."""
    runner.configure(size, grid)
    img = preprocessing.preprocess(bgr)
    cell_avg = mosaic_engine.image_grid(img)
    with contextlib.redirect_stdout(io.StringIO()):
        mosaic_engine.image_colour_map_display(img, cell_avg)  # still doing the unused step
    tiles, lab, _ = load_tiles_once(size // grid)
    return lab1_match_and_paste(cell_avg, tiles, lab, grid, size // grid)


def stage2(bgr, size, grid):
    """Stage 1 without the unused palette step."""
    runner.configure(size, grid)
    img = preprocessing.preprocess(bgr)
    cell_avg = mosaic_engine.image_grid(img)
    tiles, lab, _ = load_tiles_once(size // grid)
    return lab1_match_and_paste(cell_avg, tiles, lab, grid, size // grid)


def stage3(bgr, size, grid):
    """Stage 2 with a k-d tree and array indexing instead of the loop."""
    runner.configure(size, grid)
    img = preprocessing.preprocess(bgr)
    cell_avg = mosaic_engine.image_grid(img)
    tiles, _, tree = load_tiles_once(size // grid)
    cell_lab = cv.cvtColor(np.clip(cell_avg, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB).astype(np.float32)
    _, best = tree.query(cell_lab.reshape(-1, 3))
    best = best.reshape(grid, grid)
    return tiles[best].transpose(0, 2, 1, 3, 4).reshape(size, size, 3)
