"""Functions for comparing images."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .utils import cell_shape


def _check_same_shape(a, b):
    """Raise ValueError if a and b have different shapes."""
    if a.shape != b.shape:
        raise ValueError(f"images must have the same shape, got {a.shape} and {b.shape}")


def mse(a, b):
    """Mean squared error between two images (0 means identical).

    Args:
        a (np.ndarray): First image.
        b (np.ndarray): Second image, same shape.

    Returns:
        float: The MSE.
    """
    _check_same_shape(a, b)
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    """Peak signal-to-noise ratio in dB (higher is better).

    Args:
        a (np.ndarray): Reference image (uint8).
        b (np.ndarray): Other image (uint8).

    Returns:
        float: PSNR, or inf if the images are identical.
    """
    _check_same_shape(a, b)
    if np.array_equal(a, b):
        return float("inf")
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a, b):
    """Structural similarity from scikit-image (1 means identical).

    Args:
        a (np.ndarray): Reference image (H, W, 3).
        b (np.ndarray): Other image, same shape.

    Returns:
        float: SSIM between -1 and 1.
    """
    _check_same_shape(a, b)
    channel_axis = -1 if a.ndim == 3 else None
    return float(structural_similarity(a, b, data_range=255, channel_axis=channel_axis))


def compute_metrics(original, mosaic):
    """Return MSE, PSNR and SSIM in a dict.

    Args:
        original (np.ndarray): Reference image.
        mosaic (np.ndarray): Image to compare.

    Returns:
        dict: {"mse": ..., "psnr": ..., "ssim": ...}
    """
    return {"mse": mse(original, mosaic), "psnr": psnr(original, mosaic), "ssim": ssim(original, mosaic)}


def tile_agreement(indices_a, indices_b):
    """Percentage of cells that use the same tile in two mosaics.

    Args:
        indices_a (np.ndarray): Tile indices (rows, cols).
        indices_b (np.ndarray): Tile indices (rows, cols).

    Returns:
        float: Percentage from 0 to 100.
    """
    _check_same_shape(indices_a, indices_b)
    return float(np.mean(indices_a == indices_b) * 100)


def cell_agreement(mosaic_a, mosaic_b, grid_size):
    """Percentage of cells that are pixel-identical in two mosaics.

    Useful for the Lab 1 output, where we don't have the tile indices.

    Args:
        mosaic_a (np.ndarray): First mosaic (H, W, 3).
        mosaic_b (np.ndarray): Second mosaic (H, W, 3).
        grid_size (tuple): (rows, cols)

    Returns:
        float: Percentage from 0 to 100.
    """
    _check_same_shape(mosaic_a, mosaic_b)
    rows, cols = grid_size
    ch, cw = cell_shape(mosaic_a.shape, grid_size)
    same_pixel = (mosaic_a == mosaic_b).all(axis=2)
    same_cell = same_pixel.reshape(rows, ch, cols, cw).all(axis=(1, 3))
    return float(same_cell.mean() * 100)
