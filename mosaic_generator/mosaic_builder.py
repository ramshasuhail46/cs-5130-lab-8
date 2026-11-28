"""Main mosaic construction logic."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2 as cv
import numpy as np

from . import config
from .image_processor import cell_mean_colors, load_image, preprocess, quantize_colors
from .metrics import compute_metrics
from .tile_manager import TileManager
from .utils import GridLike, normalize_grid_size, timer


@dataclass
class MosaicResult:
    """Output of :meth:`MosaicBuilder.build`.

    Attributes:
        mosaic (np.ndarray): ``(H, W, 3)`` uint8 RGB mosaic.
        tile_indices (np.ndarray): ``(rows, cols)`` index of the tile used per cell.
        timings (dict[str, float]): Seconds spent in each pipeline stage.
    """

    mosaic: np.ndarray
    tile_indices: np.ndarray
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        """float: Total pipeline time in seconds."""
        return float(sum(self.timings.values()))


class MosaicBuilder:
    """Builds photo mosaics from a :class:`TileManager`'s tile library.

    Pipeline (all vectorized, no per-cell or per-pixel Python loops):

    1. centre-crop + resize once to ``image_size``;
    2. optional fast k-means colour quantization;
    3. per-cell mean colour via one reshape + reduction;
    4. RGB -> LAB, nearest tile via a cached k-d tree;
    5. paste all tiles at once with fancy indexing + reshape.

    Args:
        tile_manager (TileManager): Provides cached tiles and features.
        grid_size (int | tuple[int, int]): Cells across and down, e.g. ``(32, 32)``.
        image_size (int): Side length of the (square) output in pixels.
        quantize (bool): Apply k-means colour quantization before matching.
        matcher (str): ``"kdtree"`` or ``"brute"``.

    Raises:
        TypeError: If ``tile_manager`` is not a TileManager.
        ValueError: If the grid/image size combination is invalid.

    Example:
        >>> tm = TileManager("tiles/")
        >>> builder = MosaicBuilder(tm, grid_size=(32, 32))
        >>> mosaic = builder.create_mosaic("sample_images/test-image.jpg")
    """

    def __init__(
        self,
        tile_manager: TileManager,
        grid_size: GridLike = config.DEFAULT_GRID_SIZE,
        image_size: int = config.DEFAULT_IMAGE_SIZE,
        quantize: bool = config.QUANTIZE,
        matcher: str = config.MATCHER,
    ) -> None:
        if not isinstance(tile_manager, TileManager):
            raise TypeError("tile_manager must be a TileManager instance")
        if matcher not in ("kdtree", "brute"):
            raise ValueError(f"matcher must be 'kdtree' or 'brute', got {matcher!r}")
        self.tile_manager = tile_manager
        self.grid_size = normalize_grid_size(grid_size)
        self.image_size = int(image_size)
        self.quantize = bool(quantize)
        self.matcher = matcher
        self.cell_size = self.validate(self.image_size, self.grid_size)

    # ----------------------------------------------------------------- checks
    @staticmethod
    def validate(image_size: int, grid_size: Tuple[int, int]) -> Tuple[int, int]:
        """Check that ``image_size`` can be split evenly into ``grid_size`` cells.

        Args:
            image_size (int): Output side length in pixels.
            grid_size (tuple[int, int]): ``(rows, cols)``.

        Returns:
            tuple[int, int]: Cell ``(height, width)`` in pixels.

        Raises:
            ValueError: With an explanation of what is wrong and how to fix it.
        """
        rows, cols = grid_size
        if not config.MIN_IMAGE_SIZE <= image_size <= config.MAX_IMAGE_SIZE:
            raise ValueError(
                f"image_size must be between {config.MIN_IMAGE_SIZE} and {config.MAX_IMAGE_SIZE} px, got {image_size}"
            )
        for name, n in (("rows", rows), ("cols", cols)):
            if not config.MIN_GRID_SIZE <= n <= config.MAX_GRID_SIZE:
                raise ValueError(
                    f"grid {name} must be between {config.MIN_GRID_SIZE} and {config.MAX_GRID_SIZE}, got {n}"
                )
            if image_size % n:
                raise ValueError(
                    f"image_size {image_size} is not divisible by grid {name} {n}; "
                    f"choose a grid that divides the image size (e.g. {image_size // max(1, image_size // n)})"
                )
        return image_size // rows, image_size // cols

    # --------------------------------------------------------------- pipeline
    def build(self, input_image) -> MosaicResult:
        """Run the full pipeline and return the mosaic plus diagnostics.

        Args:
            input_image (str | Path | np.ndarray | PIL.Image.Image): Source image
                (arrays are interpreted as RGB).

        Returns:
            MosaicResult: Mosaic, chosen tile indices and per-stage timings.
        """
        timings: Dict[str, float] = {}
        rows, cols = self.grid_size
        ch, cw = self.cell_size

        with timer() as t:
            img = preprocess(load_image(input_image), self.image_size)
        timings["preprocess"] = t["seconds"]

        with timer() as t:
            work = quantize_colors(img) if self.quantize else img
        timings["quantize"] = t["seconds"]

        with timer() as t:
            means = cell_mean_colors(work, self.grid_size)                    # (rows, cols, 3) float
            cell_lab = cv.cvtColor(np.clip(means, 0, 255).astype(np.uint8), cv.COLOR_RGB2LAB)
            indices = self.tile_manager.find_best_tiles(cell_lab, self.cell_size, self.matcher)
        timings["match"] = t["seconds"]

        with timer() as t:
            tiles = self.tile_manager.get_tiles(self.cell_size)               # cached
            mosaic = (
                tiles[indices]                                                 # (rows, cols, ch, cw, 3)
                .transpose(0, 2, 1, 3, 4)                                      # (rows, ch, cols, cw, 3)
                .reshape(rows * ch, cols * cw, 3)
            )
        timings["assemble"] = t["seconds"]

        return MosaicResult(mosaic=mosaic, tile_indices=indices, timings=timings)

    def create_mosaic(self, input_image) -> np.ndarray:
        """Generate a mosaic.

        Args:
            input_image (str | Path | np.ndarray | PIL.Image.Image): Source image.

        Returns:
            np.ndarray: ``(image_size, image_size, 3)`` uint8 RGB mosaic.
        """
        return self.build(input_image).mosaic

    def compute_similarity(self, input_image, mosaic: np.ndarray) -> Dict[str, float]:
        """Compare a mosaic with its source image (MSE, PSNR, SSIM).

        The source is centre-cropped and resized to the mosaic's size first.

        Args:
            input_image (str | Path | np.ndarray | PIL.Image.Image): Source image.
            mosaic (np.ndarray): Mosaic returned by :meth:`create_mosaic`.

        Returns:
            dict[str, float]: ``{"mse", "psnr", "ssim"}``.
        """
        reference = preprocess(load_image(input_image), mosaic.shape[0])
        return compute_metrics(reference, mosaic)

    def __repr__(self) -> str:
        return (
            f"MosaicBuilder(grid_size={self.grid_size}, image_size={self.image_size}, "
            f"quantize={self.quantize}, matcher={self.matcher!r}, tiles={self.tile_manager.num_tiles})"
        )
