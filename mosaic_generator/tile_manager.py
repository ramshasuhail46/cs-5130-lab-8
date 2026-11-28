"""Tile loading, caching and feature extraction."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import config

logger = logging.getLogger(__name__)


class TileManager:
    """Loads a tile library once and serves cached, resized tiles and features.

    Tiles are read from disk exactly once (at construction). For each cell size
    that is requested, the resized tile stack, its LAB colour features and a
    k-d tree over those features are computed once and cached, so repeated
    mosaics at the same size do no tile work at all.

    Args:
        tile_directory (str | Path): Folder containing tile images.
        extensions (tuple[str, ...]): Accepted file extensions.
        center_fraction (float): Centred fraction of each tile used to compute
            its representative colour (Lab 1 used the centre 50%).

    Raises:
        FileNotFoundError: If ``tile_directory`` does not exist.
        ValueError: If no readable tiles are found.

    Example:
        >>> tm = TileManager("tiles/")
        >>> tiles = tm.get_tiles((16, 16))   # (n_tiles, 16, 16, 3) uint8 RGB
    """

    def __init__(
        self,
        tile_directory: Union[str, Path] = config.DEFAULT_TILE_DIR,
        extensions: Tuple[str, ...] = config.IMAGE_EXTENSIONS,
        center_fraction: float = config.TILE_CENTER_FRACTION,
    ) -> None:
        if not 0 < center_fraction <= 1:
            raise ValueError(f"center_fraction must be in (0, 1], got {center_fraction}")
        self.tile_directory = Path(tile_directory)
        self.extensions = tuple(e.lower() for e in extensions)
        self.center_fraction = center_fraction
        self.skipped_files: List[str] = []
        self.tile_names: List[str] = []
        self._raw_tiles: List[np.ndarray] = self._load_tiles()
        self._tile_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._feature_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._tree_cache: Dict[Tuple[int, int], cKDTree] = {}

    # ------------------------------------------------------------------ loading
    def _load_tiles(self) -> List[np.ndarray]:
        """Read every valid tile image from disk (called once).

        Returns:
            list[np.ndarray]: RGB uint8 tiles at their native size.
        """
        if not self.tile_directory.is_dir():
            raise FileNotFoundError(f"Tile directory not found: {self.tile_directory}")

        tiles: List[np.ndarray] = []
        for path in sorted(self.tile_directory.iterdir()):
            if path.suffix.lower() not in self.extensions:
                continue
            bgr = cv.imread(str(path), cv.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                logger.warning("Skipping unreadable tile: %s", path.name)
                self.skipped_files.append(path.name)
                continue
            tiles.append(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
            self.tile_names.append(path.name)

        if not tiles:
            raise ValueError(
                f"No readable tiles with extensions {self.extensions} found in {self.tile_directory}"
            )
        logger.info("Loaded %d tiles (%d skipped)", len(tiles), len(self.skipped_files))
        return tiles

    @property
    def num_tiles(self) -> int:
        """int: Number of tiles successfully loaded."""
        return len(self._raw_tiles)

    # -------------------------------------------------------------- accessors
    def get_tiles(self, cell_size: Tuple[int, int]) -> np.ndarray:
        """Return all tiles resized to ``cell_size`` as one stacked array (cached).

        Args:
            cell_size (tuple[int, int]): ``(height, width)`` of a mosaic cell.

        Returns:
            np.ndarray: ``(n_tiles, height, width, 3)`` uint8 RGB array.
        """
        cell_size = (int(cell_size[0]), int(cell_size[1]))
        if cell_size[0] < 1 or cell_size[1] < 1:
            raise ValueError(f"cell_size must be positive, got {cell_size}")
        cached = self._tile_cache.get(cell_size)
        if cached is None:
            h, w = cell_size
            cached = np.stack(
                [
                    t if t.shape[:2] == (h, w) else cv.resize(t, (w, h), interpolation=cv.INTER_AREA)
                    for t in self._raw_tiles
                ]
            )
            self._tile_cache[cell_size] = cached
        return cached

    def get_features(self, cell_size: Tuple[int, int]) -> np.ndarray:
        """Return the LAB representative colour of every tile (cached).

        The representative colour is the mean of the centred
        ``center_fraction`` region of each resized tile, converted to OpenCV's
        8-bit CIELAB space for perceptual matching.

        Args:
            cell_size (tuple[int, int]): ``(height, width)`` of a mosaic cell.

        Returns:
            np.ndarray: ``(n_tiles, 3)`` float32 LAB features.
        """
        cell_size = (int(cell_size[0]), int(cell_size[1]))
        cached = self._feature_cache.get(cell_size)
        if cached is None:
            tiles = self.get_tiles(cell_size)
            h, w = cell_size
            mh = max(1, int(round(h * (1 - self.center_fraction) / 2)))
            mw = max(1, int(round(w * (1 - self.center_fraction) / 2)))
            # Lab 1 used tile[h//4 : 3h//4]; keep that exact slice for the default fraction.
            if self.center_fraction == 0.5:
                y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
            else:
                y0, y1, x0, x1 = mh, h - mh, mw, w - mw
            if y1 <= y0 or x1 <= x0:  # tiny cells: fall back to the whole tile
                y0, y1, x0, x1 = 0, h, 0, w
            means = tiles[:, y0:y1, x0:x1, :].mean(axis=(1, 2)).astype(np.uint8)
            cached = cv.cvtColor(means[None], cv.COLOR_RGB2LAB)[0].astype(np.float32)
            self._feature_cache[cell_size] = cached
        return cached

    def get_tree(self, cell_size: Tuple[int, int]) -> cKDTree:
        """Return a k-d tree over the tile LAB features (cached).

        Args:
            cell_size (tuple[int, int]): ``(height, width)`` of a mosaic cell.

        Returns:
            scipy.spatial.cKDTree: Tree for nearest-neighbour lookup.
        """
        cell_size = (int(cell_size[0]), int(cell_size[1]))
        tree = self._tree_cache.get(cell_size)
        if tree is None:
            tree = cKDTree(self.get_features(cell_size))
            self._tree_cache[cell_size] = tree
        return tree

    def find_best_tiles(
        self, cell_lab: np.ndarray, cell_size: Tuple[int, int], method: str = config.MATCHER
    ) -> np.ndarray:
        """Index of the nearest tile (Euclidean distance in LAB) for each cell colour.

        Args:
            cell_lab (np.ndarray): ``(..., 3)`` LAB colours of the cells.
            cell_size (tuple[int, int]): Cell size, selects the cached features.
            method (str): ``"kdtree"`` or ``"brute"`` (vectorized broadcasting).

        Returns:
            np.ndarray: Integer tile indices with shape ``cell_lab.shape[:-1]``.
        """
        flat = np.asarray(cell_lab, dtype=np.float32).reshape(-1, 3)
        if method == "kdtree":
            _, idx = self.get_tree(cell_size).query(flat, k=1)
        elif method == "brute":
            feats = self.get_features(cell_size)
            d2 = ((flat[:, None, :] - feats[None, :, :]) ** 2).sum(axis=-1)
            idx = d2.argmin(axis=1)
        else:
            raise ValueError(f"Unknown matching method {method!r}; use 'kdtree' or 'brute'")
        return np.asarray(idx, dtype=np.intp).reshape(cell_lab.shape[:-1])

    def clear_cache(self) -> None:
        """Drop all cached resized tiles, features and trees (raw tiles are kept)."""
        self._tile_cache.clear()
        self._feature_cache.clear()
        self._tree_cache.clear()

    def __repr__(self) -> str:
        return f"TileManager(tile_directory={str(self.tile_directory)!r}, num_tiles={self.num_tiles})"
