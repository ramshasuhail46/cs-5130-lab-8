"""Image similarity metrics."""
from __future__ import annotations

from typing import Dict

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    """Raise ``ValueError`` if two images cannot be compared."""
    if a.shape != b.shape:
        raise ValueError(f"Images must have the same shape, got {a.shape} and {b.shape}")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two images (lower is better, 0 = identical).

    Args:
        a (np.ndarray): First image.
        b (np.ndarray): Second image, same shape as ``a``.

    Returns:
        float: Mean of the squared per-pixel, per-channel differences.
    """
    _check_pair(a, b)
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (higher is better).

    Args:
        a (np.ndarray): Reference uint8 image.
        b (np.ndarray): Test uint8 image.

    Returns:
        float: PSNR in dB (``inf`` for identical images).
    """
    _check_pair(a, b)
    if np.array_equal(a, b):
        return float("inf")
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity index (scikit-image), averaged over RGB channels.

    Args:
        a (np.ndarray): Reference ``(H, W, 3)`` uint8 image.
        b (np.ndarray): Test image, same shape.

    Returns:
        float: SSIM in ``[-1, 1]`` (1 = identical).
    """
    _check_pair(a, b)
    channel_axis = -1 if a.ndim == 3 else None
    return float(structural_similarity(a, b, data_range=255, channel_axis=channel_axis))


def compute_metrics(reference: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    """Compute MSE, PSNR and SSIM in one call.

    Args:
        reference (np.ndarray): Reference image.
        test (np.ndarray): Image to evaluate.

    Returns:
        dict[str, float]: ``{"mse", "psnr", "ssim"}``.
    """
    return {"mse": mse(reference, test), "psnr": psnr(reference, test), "ssim": ssim(reference, test)}


def tile_agreement(indices_a: np.ndarray, indices_b: np.ndarray) -> float:
    """Percentage of cells assigned the same tile in two mosaics.

    Args:
        indices_a (np.ndarray): ``(rows, cols)`` tile indices.
        indices_b (np.ndarray): ``(rows, cols)`` tile indices.

    Returns:
        float: Agreement in percent (0–100).
    """
    _check_pair(indices_a, indices_b)
    return float(np.mean(indices_a == indices_b) * 100.0)


def cell_agreement(mosaic_a: np.ndarray, mosaic_b: np.ndarray, grid_size) -> float:
    """Percentage of grid cells whose pixels are identical in two mosaics.

    Useful when tile indices are not available (e.g. for the Lab 1 output).

    Args:
        mosaic_a (np.ndarray): ``(H, W, 3)`` mosaic.
        mosaic_b (np.ndarray): ``(H, W, 3)`` mosaic.
        grid_size (tuple[int, int]): ``(rows, cols)``.

    Returns:
        float: Agreement in percent (0–100).
    """
    _check_pair(mosaic_a, mosaic_b)
    rows, cols = grid_size
    h, w = mosaic_a.shape[:2]
    eq = (mosaic_a == mosaic_b).all(axis=-1).reshape(rows, h // rows, cols, w // cols)
    return float(eq.all(axis=(1, 3)).mean() * 100.0)
