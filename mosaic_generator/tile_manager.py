"""Loads the tile images once and keeps them in memory."""
import logging
from pathlib import Path

import cv2 as cv
import numpy as np

from . import config
from .image_processor import colors_to_lab

logger = logging.getLogger(__name__)


class TileManager:
    """Loads tiles from a folder and caches resized tiles and their colours.

    The files are only read once, when the object is created. Resized tiles
    and tile colours are saved per cell size, so they're only computed once.

    Args:
        tile_directory (str or Path): Folder with the tile images.
        extensions (tuple): File extensions to load.

    Raises:
        FileNotFoundError: If the folder doesn't exist.
        ValueError: If no tiles could be loaded.

    Example:
        >>> tm = TileManager("tiles/")
        >>> tiles = tm.get_tiles((16, 16))
    """

    def __init__(self, tile_directory=config.DEFAULT_TILE_DIR, extensions=config.IMAGE_EXTENSIONS):
        """Load all the tiles (see the class docstring)."""
        self.tile_directory = Path(tile_directory)
        self.extensions = tuple(ext.lower() for ext in extensions)
        self.tile_names = []
        self.skipped_files = []
        self.raw_tiles = self._load_tiles()
        self._tiles = {}     # cell size -> resized tiles
        self._features = {}  # cell size -> LAB colours

    def _load_tiles(self):
        """Read every tile image from the folder. Bad files are skipped."""
        if not self.tile_directory.is_dir():
            raise FileNotFoundError(f"tile folder not found: {self.tile_directory}")

        tiles = []
        for path in sorted(self.tile_directory.iterdir()):
            if path.suffix.lower() not in self.extensions:
                continue
            img = cv.imread(str(path))
            if img is None:
                logger.warning("skipping unreadable tile %s", path.name)
                self.skipped_files.append(path.name)
                continue
            tiles.append(cv.cvtColor(img, cv.COLOR_BGR2RGB))
            self.tile_names.append(path.name)

        if not tiles:
            raise ValueError(f"no tiles could be loaded from {self.tile_directory}")
        return tiles

    @property
    def num_tiles(self):
        """int: Number of loaded tiles."""
        return len(self.raw_tiles)

    def get_tiles(self, cell_size):
        """Return all tiles resized to cell_size as one array.

        Args:
            cell_size (tuple): (height, width) of a cell.

        Returns:
            np.ndarray: Tiles with shape (n_tiles, height, width, 3).
        """
        h, w = cell_size
        if h < 1 or w < 1:
            raise ValueError(f"cell size must be positive, got {cell_size}")
        if (h, w) not in self._tiles:
            resized = [cv.resize(t, (w, h), interpolation=cv.INTER_AREA) for t in self.raw_tiles]
            self._tiles[(h, w)] = np.array(resized)
        return self._tiles[(h, w)]

    def get_features(self, cell_size):
        """Return the LAB colour of each tile.

        Like Lab 1, only the centre half of the tile is averaged. Very small
        tiles use the whole tile.

        Args:
            cell_size (tuple): (height, width) of a cell.

        Returns:
            np.ndarray: LAB colours, shape (n_tiles, 3).
        """
        h, w = cell_size
        if (h, w) not in self._features:
            tiles = self.get_tiles((h, w))
            if h >= 2 and w >= 2:
                tiles = tiles[:, h // 4:3 * h // 4, w // 4:3 * w // 4]
            avg = tiles.mean(axis=(1, 2)).astype(np.uint8)
            self._features[(h, w)] = colors_to_lab(avg)
        return self._features[(h, w)]

    def __repr__(self):
        """Show the folder and number of tiles."""
        return f"TileManager({str(self.tile_directory)!r}, num_tiles={self.num_tiles})"
