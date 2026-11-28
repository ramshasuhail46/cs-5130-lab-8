"""Small helper utilities shared across modules."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, Tuple, Union

import numpy as np

GridLike = Union[int, Tuple[int, int]]


def normalize_grid_size(grid_size: GridLike) -> Tuple[int, int]:
    """Convert a grid specification to a ``(rows, cols)`` tuple.

    Args:
        grid_size (int | tuple[int, int]): ``32`` or ``(32, 32)``.

    Returns:
        tuple[int, int]: ``(rows, cols)``.

    Raises:
        TypeError: If ``grid_size`` is not an int or a pair of ints.

    Example:
        >>> normalize_grid_size(16)
        (16, 16)
    """
    if isinstance(grid_size, (int, np.integer)) and not isinstance(grid_size, bool):
        return int(grid_size), int(grid_size)
    if (
        isinstance(grid_size, (tuple, list))
        and len(grid_size) == 2
        and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in grid_size)
    ):
        return int(grid_size[0]), int(grid_size[1])
    raise TypeError(f"grid_size must be an int or a (rows, cols) pair of ints, got {grid_size!r}")


@contextmanager
def timer() -> Iterator[dict]:
    """Context manager that measures wall-clock time with ``time.perf_counter``.

    Yields:
        dict: Populated with key ``"seconds"`` when the block exits.

    Example:
        >>> with timer() as t:
        ...     _ = sum(range(1000))
        >>> t["seconds"] >= 0
        True
    """
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def time_function(fn, *args, repeats: int = 3, warmup: int = 1, **kwargs) -> dict:
    """Time ``fn(*args, **kwargs)`` several times.

    Args:
        fn (callable): Function to benchmark.
        *args: Positional arguments for ``fn``.
        repeats (int): Number of timed runs.
        warmup (int): Untimed runs executed first (fills caches, JIT, etc.).
        **kwargs: Keyword arguments for ``fn``.

    Returns:
        dict: ``{"mean", "std", "min", "runs"}`` in seconds.
    """
    for _ in range(warmup):
        fn(*args, **kwargs)
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        runs.append(time.perf_counter() - start)
    arr = np.asarray(runs)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "runs": runs}
