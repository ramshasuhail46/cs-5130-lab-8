"""Image loading, preprocessing, colour quantization and grid functions.

All images are RGB uint8 arrays with shape (H, W, 3).
"""
from pathlib import Path

import cv2 as cv
import numpy as np

from . import config
from .utils import cell_shape


def load_image(source):
    """Load an image from a file path, a PIL image or a NumPy array.

    Args:
        source (str, Path, PIL.Image or np.ndarray): The image.

    Returns:
        np.ndarray: RGB image, shape (H, W, 3), dtype uint8.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file can't be read as an image.
        TypeError: If source is some other type.
    """
    if isinstance(source, (str, Path)):
        if not Path(source).is_file():
            raise FileNotFoundError(f"image not found: {source}")
        bgr = cv.imread(str(source))
        if bgr is None:
            raise ValueError(f"could not read image: {source}")
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    if hasattr(source, "convert"):  # PIL image
        return np.array(source.convert("RGB"))
    if isinstance(source, np.ndarray):
        return ensure_rgb(source)
    raise TypeError(f"unsupported image type: {type(source).__name__}")


def ensure_rgb(img):
    """Convert grayscale, RGBA or float images to RGB uint8.

    Args:
        img (np.ndarray): Input image.

    Returns:
        np.ndarray: Image with shape (H, W, 3) and dtype uint8.

    Raises:
        ValueError: If the image is empty or has a strange shape.
    """
    if img.size == 0:
        raise ValueError("image is empty")
    if img.dtype != np.uint8:
        if img.dtype.kind == "f" and img.max() <= 1.0:  # floats in [0, 1]
            img = img * 255
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        return cv.cvtColor(img, cv.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv.cvtColor(img, cv.COLOR_RGBA2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"unsupported image shape {img.shape}")


def center_crop_square(img):
    """Crop the biggest square from the centre of the image.

    Args:
        img (np.ndarray): Image (H, W, C).

    Returns:
        np.ndarray: Square image (S, S, C) where S = min(H, W).
    """
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return img[top:top + side, left:left + side]


def preprocess(img, image_size):
    """Convert to RGB, crop to a square and resize to image_size x image_size.

    INTER_AREA is used for shrinking (same as Lab 1), INTER_LINEAR for enlarging.

    Args:
        img (np.ndarray): Input image.
        image_size (int): Output width and height.

    Returns:
        np.ndarray: Image of shape (image_size, image_size, 3).
    """
    img = center_crop_square(ensure_rgb(img))
    if img.shape[0] == image_size:
        return img
    interp = cv.INTER_AREA if img.shape[0] > image_size else cv.INTER_LINEAR
    return cv.resize(img, (image_size, image_size), interpolation=interp)


def colors_to_lab(colors):
    """Convert RGB colours to LAB (OpenCV 8-bit LAB, same as Lab 1).

    Used for both the cell colours and the tile colours so they are compared
    the same way.

    Args:
        colors (np.ndarray): RGB colours with shape (..., 3).

    Returns:
        np.ndarray: LAB colours (float32) with the same shape.
    """
    shape = colors.shape
    rgb = np.clip(colors, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    return lab.reshape(shape).astype(np.float32)


def quantize_colors(img, k=config.K_COLORS, sample_size=config.KMEANS_SAMPLE_SIZE,
                    attempts=config.KMEANS_ATTEMPTS, lut_bits=config.LUT_BITS,
                    seed=config.RANDOM_SEED):
    """Reduce the image to k colours with k-means (faster version of Lab 1).

    Lab 1 ran k-means 10 times on every pixel. Here k-means runs once on a
    sample of pixels, and then each pixel is mapped to its colour with a
    lookup table instead of computing distances to every centre.

    Args:
        img (np.ndarray): RGB image (H, W, 3).
        k (int): Number of colours.
        sample_size (int): How many pixels to fit k-means on.
        attempts (int): Number of k-means restarts.
        lut_bits (int): Bits per channel used by the lookup table.
        seed (int): Random seed so results are repeatable.

    Returns:
        np.ndarray: Quantized image, same shape as img.
    """
    pixels = img.reshape(-1, 3)
    step = max(1, len(pixels) // sample_size)
    sample = pixels[::step].astype(np.float32)
    k = min(k, len(sample))

    cv.setRNGSeed(seed)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
                config.KMEANS_MAX_ITER, config.KMEANS_EPSILON)
    _, _, centers = cv.kmeans(sample, k, None, criteria, attempts, cv.KMEANS_PP_CENTERS)

    lut = build_color_lut(centers, lut_bits)
    q = (img >> (8 - lut_bits)).astype(np.int32)
    index = (q[:, :, 0] << (2 * lut_bits)) | (q[:, :, 1] << lut_bits) | q[:, :, 2]
    return lut[index]


def build_color_lut(centers, lut_bits):
    """Make a table that gives the closest centre colour for every RGB bin.

    With lut_bits=5 there are 32*32*32 bins. The distances are computed with
    one matrix multiply: |b - c|^2 = |b|^2 - 2 b.c + |c|^2, and |b|^2 can be
    skipped because it is the same for every centre.

    Args:
        centers (np.ndarray): k-means centres, shape (k, 3).
        lut_bits (int): Bits per channel.

    Returns:
        np.ndarray: Table of colours, shape (2 ** (3 * lut_bits), 3), uint8.
    """
    bin_width = 2 ** (8 - lut_bits)
    levels = np.arange(2 ** lut_bits) * bin_width + (bin_width - 1) / 2
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    bins = np.stack([r, g, b], axis=-1).reshape(-1, 3).astype(np.float32)

    dist = (centers ** 2).sum(axis=1) - 2 * bins @ centers.T
    nearest = dist.argmin(axis=1)
    return np.clip(centers, 0, 255).astype(np.uint8)[nearest]


def split_into_cells(img, grid_size):
    """Split the image into grid cells using reshape (no loops).

    Args:
        img (np.ndarray): Image (H, W, 3).
        grid_size (tuple): (rows, cols)

    Returns:
        np.ndarray: Cells with shape (rows * cols, cell_h, cell_w, 3).
    """
    rows, cols = grid_size
    ch, cw = cell_shape(img.shape, grid_size)
    cells = img.reshape(rows, ch, cols, cw, 3)
    cells = cells.transpose(0, 2, 1, 3, 4)
    return cells.reshape(-1, ch, cw, 3)


def cell_mean_colors(img, grid_size):
    """Average colour of each grid cell.

    Resizing a float image down to (rows, cols) with INTER_AREA gives exactly
    the average of each cell, and it's faster than reshape + mean. I use
    float64 so the numbers match Lab 1's np.mean.

    Args:
        img (np.ndarray): Image (H, W, 3).
        grid_size (tuple): (rows, cols)

    Returns:
        np.ndarray: Average colours, shape (rows, cols, 3), float32.
    """
    rows, cols = grid_size
    cell_shape(img.shape, grid_size)  # check the grid fits
    means = cv.resize(img.astype(np.float64), (cols, rows), interpolation=cv.INTER_AREA)
    return means.astype(np.float32)


def assemble_mosaic(tiles, indices):
    """Build the mosaic by putting tiles[indices[r, c]] in each cell (no loops).

    Args:
        tiles (np.ndarray): Tile images, shape (n_tiles, cell_h, cell_w, 3).
        indices (np.ndarray): Tile index for each cell, shape (rows, cols).

    Returns:
        np.ndarray: Mosaic image, shape (rows * cell_h, cols * cell_w, 3).
    """
    rows, cols = indices.shape
    ch, cw = tiles.shape[1], tiles.shape[2]
    mosaic = tiles[indices]                     # (rows, cols, ch, cw, 3)
    mosaic = mosaic.transpose(0, 2, 1, 3, 4)    # (rows, ch, cols, cw, 3)
    return mosaic.reshape(rows * ch, cols * cw, 3)
