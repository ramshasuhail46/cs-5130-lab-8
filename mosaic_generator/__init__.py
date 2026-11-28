"""Fast, modular photo-mosaic generator (CS5130 Lab 8).

Example:
    >>> from mosaic_generator import MosaicBuilder, TileManager
    >>> tm = TileManager(tile_directory="tiles/")
    >>> builder = MosaicBuilder(tm, grid_size=(32, 32))
    >>> mosaic = builder.create_mosaic("sample_images/test-image.jpg")
    >>> builder.compute_similarity("sample_images/test-image.jpg", mosaic)
"""
from .mosaic_builder import MosaicBuilder, MosaicResult
from .tile_manager import TileManager

__all__ = ["MosaicBuilder", "MosaicResult", "TileManager"]
__version__ = "2.0.0"
