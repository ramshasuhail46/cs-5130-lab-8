"""Configuration constants for the mosaic generator.

All tunable values live here so nothing is hard-coded in the algorithm modules.
"""
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DEFAULT_TILE_DIR = PROJECT_DIR / "tiles"
SAMPLE_IMAGE_DIR = PROJECT_DIR / "sample_images"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# --- Mosaic geometry ---------------------------------------------------------
DEFAULT_IMAGE_SIZE = 512          # output is DEFAULT_IMAGE_SIZE x DEFAULT_IMAGE_SIZE px
DEFAULT_GRID_SIZE = (32, 32)      # (rows, cols) of cells
MIN_IMAGE_SIZE = 32
MAX_IMAGE_SIZE = 4096
MIN_GRID_SIZE = 1
MAX_GRID_SIZE = 256

# --- Tile features -------------------------------------------------------------
# Fraction of each tile (centred) used to compute its representative colour.
# 0.5 == the centre 50%, matching the Lab 1 implementation.
TILE_CENTER_FRACTION = 0.5

# --- Colour quantization (k-means) --------------------------------------------
QUANTIZE = True                   # apply k-means colour quantization before matching
K_COLORS = 32
KMEANS_MAX_ITER = 10
KMEANS_EPSILON = 1.0
KMEANS_ATTEMPTS = 1               # Lab 1 used 10 attempts on every pixel
KMEANS_SAMPLE_SIZE = 8192         # pixels used to fit the centres (Lab 1: all pixels)
LUT_BITS = 5                      # bits per channel for the colour -> centre lookup table
RANDOM_SEED = 42

# --- Matching ------------------------------------------------------------------
MATCHER = "kdtree"                # "kdtree" (scipy cKDTree) or "brute" (NumPy broadcasting)
