"""Settings for the mosaic generator."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TILE_DIR = PROJECT_DIR / "tiles"
SAMPLE_IMAGE_DIR = PROJECT_DIR / "sample_images"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# mosaic size
DEFAULT_IMAGE_SIZE = 512
DEFAULT_GRID_SIZE = (32, 32)
MIN_IMAGE_SIZE = 32
MAX_IMAGE_SIZE = 4096
MAX_GRID_SIZE = 256

# k-means colour quantization
QUANTIZE = True
K_COLORS = 32
KMEANS_MAX_ITER = 10
KMEANS_EPSILON = 1.0
KMEANS_ATTEMPTS = 1        # Lab 1 used 10
KMEANS_SAMPLE_SIZE = 8192  # Lab 1 used every pixel
LUT_BITS = 5               # lookup table uses the top 5 bits of each channel
RANDOM_SEED = 42

# tile matching: "kdtree" or "brute"
MATCHER = "kdtree"
