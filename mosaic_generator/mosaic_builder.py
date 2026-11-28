"""Builds the mosaic: preprocess, match each cell to a tile, put tiles together."""
import time
from dataclasses import dataclass, field

import numpy as np

from . import config
from .image_processor import (assemble_mosaic, cell_mean_colors, colors_to_lab,
                              load_image, preprocess, quantize_colors)
from .matchers import make_matcher
from .metrics import compute_metrics
from .utils import cell_shape, normalize_grid_size


@dataclass
class MosaicResult:
    """What MosaicBuilder.build() returns.

    Attributes:
        mosaic (np.ndarray): The mosaic image (H, W, 3).
        tile_indices (np.ndarray): Tile used for each cell, shape (rows, cols).
        timings (dict): Seconds spent in each step.
    """

    mosaic: np.ndarray
    tile_indices: np.ndarray
    timings: dict = field(default_factory=dict)

    @property
    def total_time(self):
        """float: Total time in seconds."""
        return sum(self.timings.values())


class MosaicBuilder:
    """Creates photo mosaics.

    Steps: crop/resize -> k-means (optional) -> average colour per cell ->
    LAB -> closest tile -> put the tiles together. There are no Python loops
    over cells or pixels.

    Args:
        tile_manager (TileManager): Gives the tiles and their colours.
        grid_size (int or tuple): Number of cells across and down, e.g. (32, 32).
        image_size (int): Width and height of the mosaic in pixels.
        quantize (bool): Whether to run k-means first (Lab 1 did).
        matcher (str or TileMatcher): "kdtree", "brute" or your own matcher.

    Raises:
        TypeError: If tile_manager or grid_size have the wrong type.
        ValueError: If image_size and grid_size don't fit together.

    Example:
        >>> from mosaic_generator import TileManager
        >>> builder = MosaicBuilder(TileManager("tiles/"), grid_size=(32, 32))
        >>> mosaic = builder.create_mosaic("sample_images/test-image.jpg")
    """

    def __init__(self, tile_manager, grid_size=config.DEFAULT_GRID_SIZE,
                 image_size=config.DEFAULT_IMAGE_SIZE, quantize=config.QUANTIZE,
                 matcher=config.MATCHER):
        """Check the settings and prepare the matcher (see the class docstring)."""
        # check what the object can do rather than its exact class, so a cached
        # TileManager still works after Streamlit reloads this module
        if not (hasattr(tile_manager, "get_tiles") and hasattr(tile_manager, "get_features")):
            raise TypeError("tile_manager must be a TileManager (needs get_tiles and get_features)")
        if not config.MIN_IMAGE_SIZE <= image_size <= config.MAX_IMAGE_SIZE:
            raise ValueError(f"image_size must be between {config.MIN_IMAGE_SIZE} "
                             f"and {config.MAX_IMAGE_SIZE}, got {image_size}")
        self.grid_size = normalize_grid_size(grid_size)
        if max(self.grid_size) > config.MAX_GRID_SIZE:
            raise ValueError(f"grid size can be at most {config.MAX_GRID_SIZE}")

        self.image_size = image_size
        self.cell_size = cell_shape((image_size, image_size), self.grid_size)
        self.tile_manager = tile_manager
        self.quantize = quantize
        self.matcher = make_matcher(matcher)
        self.matcher.fit(tile_manager.get_features(self.cell_size))

    def build(self, input_image):
        """Make a mosaic and also return the tile indices and step timings.

        Args:
            input_image (str, Path, PIL.Image or np.ndarray): The source image.

        Returns:
            MosaicResult: The mosaic, the tile indices and the timings.
        """
        timings = {}

        start = time.perf_counter()
        img = preprocess(load_image(input_image), self.image_size)
        timings["preprocess"] = time.perf_counter() - start

        start = time.perf_counter()
        if self.quantize:
            img = quantize_colors(img)
        timings["quantize"] = time.perf_counter() - start

        start = time.perf_counter()
        cell_colors = colors_to_lab(cell_mean_colors(img, self.grid_size))
        indices = self.matcher.match(cell_colors.reshape(-1, 3)).reshape(self.grid_size)
        timings["match"] = time.perf_counter() - start

        start = time.perf_counter()
        tiles = self.tile_manager.get_tiles(self.cell_size)
        mosaic = assemble_mosaic(tiles, indices)
        timings["assemble"] = time.perf_counter() - start

        return MosaicResult(mosaic, indices, timings)

    def create_mosaic(self, input_image):
        """Make a mosaic.

        Args:
            input_image (str, Path, PIL.Image or np.ndarray): The source image.

        Returns:
            np.ndarray: The mosaic, shape (image_size, image_size, 3).
        """
        return self.build(input_image).mosaic

    def compute_similarity(self, input_image, mosaic):
        """Compare the mosaic with the original image.

        Args:
            input_image (str, Path, PIL.Image or np.ndarray): The source image.
            mosaic (np.ndarray): The mosaic from create_mosaic().

        Returns:
            dict: {"mse": ..., "psnr": ..., "ssim": ...}
        """
        original = preprocess(load_image(input_image), mosaic.shape[0])
        return compute_metrics(original, mosaic)

    def __repr__(self):
        """Show the builder settings."""
        return (f"MosaicBuilder(grid_size={self.grid_size}, image_size={self.image_size}, "
                f"quantize={self.quantize}, matcher={type(self.matcher).__name__})")
