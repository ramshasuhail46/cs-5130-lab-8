"""Photo mosaic generator (CS5130 Lab 8).

Example:
    from mosaic_generator import MosaicBuilder, TileManager

    tile_manager = TileManager(tile_directory="tiles/")
    builder = MosaicBuilder(tile_manager, grid_size=(32, 32))
    mosaic = builder.create_mosaic("sample_images/test-image.jpg")
"""
from .mosaic_builder import MosaicBuilder, MosaicResult
from .tile_manager import TileManager

__all__ = ["MosaicBuilder", "MosaicResult", "TileManager"]
