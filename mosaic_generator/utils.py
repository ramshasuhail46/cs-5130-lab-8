"""Helper functions used by several modules."""
import time

import numpy as np


def normalize_grid_size(grid_size):
    """Turn 32 or (32, 32) into a (rows, cols) tuple.

    Args:
        grid_size (int or tuple): Grid size.

    Returns:
        tuple: (rows, cols)

    Raises:
        TypeError: If grid_size is not an int or a pair of ints.
    """
    if isinstance(grid_size, bool):
        raise TypeError("grid_size must be an int or (rows, cols)")
    if isinstance(grid_size, (int, np.integer)):
        return int(grid_size), int(grid_size)
    if isinstance(grid_size, (tuple, list)) and len(grid_size) == 2:
        rows, cols = grid_size
        if isinstance(rows, (int, np.integer)) and isinstance(cols, (int, np.integer)):
            return int(rows), int(cols)
    raise TypeError(f"grid_size must be an int or (rows, cols), got {grid_size!r}")


def cell_shape(image_shape, grid_size):
    """Return the (height, width) of one grid cell.

    Raises an error if the image can't be split evenly into the grid.

    Args:
        image_shape (tuple): Image shape (H, W, ...).
        grid_size (tuple): (rows, cols)

    Returns:
        tuple: (cell_height, cell_width)

    Raises:
        ValueError: If the grid doesn't divide the image evenly.
    """
    rows, cols = grid_size
    h, w = image_shape[0], image_shape[1]
    if rows < 1 or cols < 1:
        raise ValueError(f"grid must be at least 1x1, got {rows}x{cols}")
    if h % rows != 0 or w % cols != 0:
        raise ValueError(f"a {h}x{w} image can't be split evenly into a {rows}x{cols} grid")
    return h // rows, w // cols


def time_function(fn, *args, repeats=3, warmup=1):
    """Run fn(*args) several times and return timing stats in seconds.

    Args:
        fn (callable): Function to time.
        *args: Arguments passed to fn.
        repeats (int): Number of timed runs.
        warmup (int): Untimed runs done first.

    Returns:
        dict: mean, std, min and the list of runs.
    """
    for _ in range(warmup):
        fn(*args)
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        runs.append(time.perf_counter() - start)
    return {"mean": np.mean(runs), "std": np.std(runs), "min": np.min(runs), "runs": runs}
