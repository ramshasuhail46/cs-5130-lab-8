"""Cumulative optimization stages, used to measure the speedup of each change.

Each stage keeps everything from the previous one and adds one optimization:

S0  Lab 1 baseline (unmodified code via ``baseline/runner.py``)
S1  + tiles loaded/resized once and cached (no disk I/O per mosaic)
S2  + removed dead ``np.unique`` palette computation (result was never used)
S3  + k-d tree matching and vectorized tile pasting (no nested Python loop)
S4  + fast k-means (subsample + lookup table) and cv.resize block means
    == the final ``mosaic_generator`` package
"""
from __future__ import annotations

import contextlib
import io
import os
import sys

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "baseline"))
import preprocessing as lab1_pre  # noqa: E402
import mosaic_engine as lab1_engine  # noqa: E402
import runner  # noqa: E402

_TILE_CACHE: dict = {}


def _cached_tiles(tile_px: int):
    """Load + resize tiles once per tile size and pre-compute LAB features (S1)."""
    if tile_px not in _TILE_CACHE:
        files = sorted(f for f in os.listdir(runner.TILE_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        tiles = np.array([
            cv.resize(cv.imread(os.path.join(runner.TILE_DIR, f)), (tile_px, tile_px), interpolation=cv.INTER_AREA)
            for f in files
        ])
        h = w = tile_px
        avg = tiles[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4, :].mean(axis=(1, 2)).astype(np.uint8)
        lab = cv.cvtColor(avg.reshape(1, -1, 3), cv.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        _TILE_CACHE[tile_px] = (tiles, lab, cKDTree(lab))
    return _TILE_CACHE[tile_px]


def stage0(bgr, size, grid):
    """Lab 1 baseline."""
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.baseline_mosaic(bgr, size, grid)


def _match_brute(cell_avg, lab):
    cell_lab = cv.cvtColor(np.clip(cell_avg, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB).astype(np.float32)
    d = cell_lab[:, :, None, :] - lab[None, None, :, :]
    return np.argmin(np.sum(d ** 2, axis=-1), axis=-1)


def _paste_loop(tiles, idx, grid, tile_px, shape):
    canvas = np.zeros(shape, np.uint8)
    for i in range(grid):
        for j in range(grid):
            canvas[i * tile_px:(i + 1) * tile_px, j * tile_px:(j + 1) * tile_px] = tiles[idx[i, j]]
    return canvas


def stage1(bgr, size, grid):
    """S0 + cached tiles (still computes the unused palette)."""
    runner.configure(size, grid)
    pre = lab1_pre.preprocess(bgr)
    cell_avg = lab1_engine.image_grid(pre)
    with contextlib.redirect_stdout(io.StringIO()):
        lab1_engine.image_colour_map_display(pre, cell_avg)   # dead code, kept in S1
    tiles, lab, _ = _cached_tiles(size // grid)
    return _paste_loop(tiles, _match_brute(cell_avg, lab), grid, size // grid, pre.shape)


def stage2(bgr, size, grid):
    """S1 - dead palette computation."""
    runner.configure(size, grid)
    pre = lab1_pre.preprocess(bgr)
    cell_avg = lab1_engine.image_grid(pre)
    tiles, lab, _ = _cached_tiles(size // grid)
    return _paste_loop(tiles, _match_brute(cell_avg, lab), grid, size // grid, pre.shape)


def stage3(bgr, size, grid):
    """S2 + k-d tree + vectorized paste (k-means still the Lab 1 version)."""
    runner.configure(size, grid)
    pre = lab1_pre.preprocess(bgr)
    cell_avg = lab1_engine.image_grid(pre)
    tiles, _, tree = _cached_tiles(size // grid)
    cell_lab = cv.cvtColor(np.clip(cell_avg, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB).astype(np.float32)
    idx = tree.query(cell_lab.reshape(-1, 3))[1].reshape(grid, grid)
    t = size // grid
    return tiles[idx].transpose(0, 2, 1, 3, 4).reshape(size, size, 3)
