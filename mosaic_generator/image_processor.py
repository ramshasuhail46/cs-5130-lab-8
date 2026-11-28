"""Image loading, preprocessing, colour quantization and grid division.

All functions work on RGB ``uint8`` arrays of shape ``(H, W, 3)``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2 as cv
import numpy as np

from . import config

ImageInput = Union[str, Path, np.ndarray, "PIL.Image.Image"]  # noqa: F821


def load_image(source: ImageInput) -> np.ndarray:
    """Load an image from a path, a PIL image or an array and return it as RGB uint8.

    Args:
        source (str | Path | np.ndarray | PIL.Image.Image): Image to load. Arrays
            are assumed to already be RGB (grayscale and RGBA are converted).

    Returns:
        np.ndarray: RGB image, dtype ``uint8``, shape ``(H, W, 3)``.

    Raises:
        FileNotFoundError: If a path does not exist.
        ValueError: If the file cannot be decoded or the array is malformed.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        bgr = cv.imread(str(path), cv.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode image file: {path}")
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)

    if hasattr(source, "convert") and hasattr(source, "size"):  # PIL.Image
        return np.asarray(source.convert("RGB"), dtype=np.uint8)

    if isinstance(source, np.ndarray):
        return ensure_rgb(source)

    raise TypeError(f"Unsupported image type: {type(source).__name__}")


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Return ``img`` as a 3-channel RGB ``uint8`` array.

    Handles grayscale ``(H, W)``/``(H, W, 1)`` and RGBA ``(H, W, 4)`` inputs.

    Args:
        img (np.ndarray): Input image.

    Returns:
        np.ndarray: ``(H, W, 3)`` uint8 array.

    Raises:
        ValueError: If the array is empty or has an unsupported shape.
    """
    if img.size == 0:
        raise ValueError("Image is empty")
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv.cvtColor(img, cv.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv.cvtColor(img[:, :, 0], cv.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv.cvtColor(img, cv.COLOR_RGBA2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Unsupported image shape {img.shape}; expected (H, W), (H, W, 3) or (H, W, 4)")


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """Crop the largest centred square from ``img`` (a view, no copy).

    Args:
        img (np.ndarray): ``(H, W, C)`` image.

    Returns:
        np.ndarray: ``(S, S, C)`` view where ``S = min(H, W)``.
    """
    h, w = img.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return img[y0 : y0 + side, x0 : x0 + side]


def resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize once with an interpolation suited to the direction of scaling.

    ``INTER_AREA`` is used for downsampling (anti-aliased, same as Lab 1) and
    ``INTER_LINEAR`` for upsampling. Returns the input unchanged if it already
    has the requested size.

    Args:
        img (np.ndarray): Input image.
        size (tuple[int, int]): Target ``(height, width)``.

    Returns:
        np.ndarray: Resized image.
    """
    h, w = size
    if img.shape[0] == h and img.shape[1] == w:
        return img
    shrinking = h <= img.shape[0] and w <= img.shape[1]
    interp = cv.INTER_AREA if shrinking else cv.INTER_LINEAR
    return cv.resize(img, (w, h), interpolation=interp)


def preprocess(img: np.ndarray, image_size: int) -> np.ndarray:
    """Convert to RGB, centre-crop to square and resize to ``image_size``.

    Args:
        img (np.ndarray): Input image of any size.
        image_size (int): Output side length in pixels.

    Returns:
        np.ndarray: ``(image_size, image_size, 3)`` uint8 RGB image.
    """
    img = ensure_rgb(img)
    return resize_image(center_crop_square(img), (image_size, image_size))


def quantize_colors(
    img: np.ndarray,
    k: int = config.K_COLORS,
    sample_size: int = config.KMEANS_SAMPLE_SIZE,
    attempts: int = config.KMEANS_ATTEMPTS,
    lut_bits: int = config.LUT_BITS,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Fast k-means colour quantization.

    Two optimizations over Lab 1 (which ran 10 k-means attempts on *every* pixel):

    1. The centres are fitted on a strided subsample of ``sample_size`` pixels.
    2. Pixels are mapped to their centre through a pre-computed lookup table
       indexed by the top ``lut_bits`` bits of each channel, so assignment is a
       single gather instead of an ``(N, K)`` distance computation.

    Args:
        img (np.ndarray): ``(H, W, 3)`` uint8 image.
        k (int): Number of colours.
        sample_size (int): Pixels used to fit the centres.
        attempts (int): k-means restarts.
        lut_bits (int): Bits per channel used to index the lookup table (1–8).
        seed (int): RNG seed for reproducible results.

    Returns:
        np.ndarray: Quantized image, same shape and dtype as ``img``.
    """
    pixels = img.reshape(-1, 3)
    step = max(1, pixels.shape[0] // sample_size)
    sample = np.ascontiguousarray(pixels[::step], dtype=np.float32)
    k = max(1, min(int(k), len(sample)))

    cv.setRNGSeed(seed)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, config.KMEANS_MAX_ITER, config.KMEANS_EPSILON)
    _, _, centers = cv.kmeans(sample, k, None, criteria, attempts, cv.KMEANS_PP_CENTERS)

    # Lookup table: for every coarse RGB bin, the colour of the nearest centre.
    shift = 8 - lut_bits
    levels = np.arange(1 << lut_bits, dtype=np.float32) * (1 << shift) + ((1 << shift) - 1) / 2.0
    grid = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(-1, 3)
    # ||g - c||^2 = ||g||^2 - 2 g.c + ||c||^2 ; ||g||^2 is constant per row so it is dropped.
    d2 = (centers * centers).sum(axis=1)[None, :] - 2.0 * (grid @ centers.T)
    lut = np.clip(centers, 0, 255).astype(np.uint8)[d2.argmin(axis=1)]  # (bins, 3)

    q = img >> shift
    codes = (q[..., 0].astype(np.int32) << (2 * lut_bits)) | (q[..., 1].astype(np.int32) << lut_bits) | q[..., 2]
    return lut[codes]


def split_into_cells(img: np.ndarray, grid_size: Tuple[int, int]) -> np.ndarray:
    """Divide an image into grid cells with a single reshape/transpose (no loops).

    Args:
        img (np.ndarray): ``(H, W, 3)`` image; ``H`` and ``W`` must be multiples
            of the grid rows/cols.
        grid_size (tuple[int, int]): ``(rows, cols)``.

    Returns:
        np.ndarray: ``(rows * cols, cell_h, cell_w, 3)`` array of cells in
        row-major order.

    Raises:
        ValueError: If the image dimensions are not divisible by the grid.
    """
    rows, cols = grid_size
    h, w = img.shape[:2]
    if h % rows or w % cols:
        raise ValueError(f"Image {h}x{w} is not divisible into a {rows}x{cols} grid")
    ch, cw = h // rows, w // cols
    cells = img.reshape(rows, ch, cols, cw, 3).transpose(0, 2, 1, 3, 4)
    return cells.reshape(-1, ch, cw, 3)


def cell_mean_colors(img: np.ndarray, grid_size: Tuple[int, int]) -> np.ndarray:
    """Average colour of every grid cell, computed in one vectorized reduction.

    When the image divides evenly into the grid, ``cv.resize`` with
    ``INTER_AREA`` on a float64 image computes *exactly* the block means (each
    output pixel is the average of one non-overlapping block) and is ~6x faster
    than ``img.reshape(rows, ch, cols, cw, 3).mean(axis=(1, 3))`` because it
    runs as a single cache-friendly C++ pass. The two are verified to be
    identical in ``tests/test_mosaic.py``.

    Args:
        img (np.ndarray): ``(H, W, 3)`` image divisible by ``grid_size``.
        grid_size (tuple[int, int]): ``(rows, cols)``.

    Returns:
        np.ndarray: ``(rows, cols, 3)`` float32 mean colours.
    """
    rows, cols = grid_size
    h, w = img.shape[:2]
    if h % rows or w % cols:
        raise ValueError(f"Image {h}x{w} is not divisible into a {rows}x{cols} grid")
    return cv.resize(img.astype(np.float64), (cols, rows), interpolation=cv.INTER_AREA).astype(np.float32)


def cell_mean_colors_reshape(img: np.ndarray, grid_size: Tuple[int, int]) -> np.ndarray:
    """Reference implementation of :func:`cell_mean_colors` using the reshape trick.

    Args:
        img (np.ndarray): ``(H, W, 3)`` image divisible by ``grid_size``.
        grid_size (tuple[int, int]): ``(rows, cols)``.

    Returns:
        np.ndarray: ``(rows, cols, 3)`` float32 mean colours.
    """
    rows, cols = grid_size
    h, w = img.shape[:2]
    if h % rows or w % cols:
        raise ValueError(f"Image {h}x{w} is not divisible into a {rows}x{cols} grid")
    return img.reshape(rows, h // rows, cols, w // cols, 3).mean(axis=(1, 3), dtype=np.float32)
