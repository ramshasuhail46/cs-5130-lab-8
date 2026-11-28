"""Tests for the mosaic_generator package. Run with: pytest"""
import contextlib
import io
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from mosaic_generator import MosaicBuilder, TileManager
from mosaic_generator.image_processor import (
    assemble_mosaic,
    cell_mean_colors,
    center_crop_square,
    colors_to_lab,
    ensure_rgb,
    preprocess,
    quantize_colors,
    split_into_cells,
)
from mosaic_generator.metrics import cell_agreement, compute_metrics, mse, tile_agreement
from mosaic_generator.matchers import BruteForceMatcher, KDTreeMatcher, TileMatcher, make_matcher
from mosaic_generator.utils import cell_shape, normalize_grid_size

ROOT = Path(__file__).resolve().parents[1]
TILE_DIR = ROOT / "tiles"
SAMPLE = ROOT / "sample_images" / "test-image.jpg"


@pytest.fixture(scope="module")
def tm():
    return TileManager(TILE_DIR)


@pytest.fixture(scope="module")
def rgb():
    return cv.cvtColor(cv.imread(str(SAMPLE)), cv.COLOR_BGR2RGB)


# image_processor
def test_ensure_rgb_handles_gray_and_rgba():
    assert ensure_rgb(np.zeros((8, 8), np.uint8)).shape == (8, 8, 3)
    assert ensure_rgb(np.zeros((8, 8, 4), np.uint8)).shape == (8, 8, 3)
    assert ensure_rgb(np.ones((8, 8, 3), np.float32)).max() == 255


def test_center_crop_square():
    assert center_crop_square(np.zeros((100, 60, 3))).shape == (60, 60, 3)


def test_split_into_cells_matches_loop():
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    cells = split_into_cells(img, (4, 4))
    assert cells.shape == (16, 16, 16, 3)
    assert np.array_equal(cells[5], img[16:32, 16:32])  # row 1, col 1


def test_cell_mean_resize_equals_reshape():
    img = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    for g in (16, 32, 64):
        reshape_means = split_into_cells(img, (g, g)).mean(axis=(1, 2)).reshape(g, g, 3)
        np.testing.assert_allclose(cell_mean_colors(img, (g, g)), reshape_means, atol=1e-3)


def test_assemble_is_inverse_of_split():
    img = np.random.default_rng(3).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    cells = split_into_cells(img, (4, 6))
    assert np.array_equal(assemble_mosaic(cells, np.arange(24).reshape(4, 6)), img)


def test_colors_to_lab_keeps_shape():
    assert colors_to_lab(np.zeros((5, 7, 3))).shape == (5, 7, 3)
    assert colors_to_lab(np.full((1, 3), 255))[0, 0] == pytest.approx(255)  # white -> L=255


def test_cell_shape_validation():
    assert cell_shape((512, 512, 3), (32, 16)) == (16, 32)
    with pytest.raises(ValueError):
        cell_shape((100, 100), (32, 32))
    with pytest.raises(ValueError):
        cell_shape((100, 100), (0, 10))


def test_split_rejects_indivisible():
    with pytest.raises(ValueError):
        split_into_cells(np.zeros((100, 100, 3), np.uint8), (32, 32))


def test_quantize_limits_colors(rgb):
    q = quantize_colors(preprocess(rgb, 256), k=8)
    assert q.shape == (256, 256, 3)
    assert len(np.unique(q.reshape(-1, 3), axis=0)) <= 8


# tile_manager
def test_tile_manager_loads_and_caches(tm):
    assert tm.num_tiles > 0
    a = tm.get_tiles((8, 8))
    assert a.shape == (tm.num_tiles, 8, 8, 3)
    assert tm.get_tiles((8, 8)) is a  # cached


def test_tile_manager_missing_dir():
    with pytest.raises(FileNotFoundError):
        TileManager("does/not/exist")


def test_tile_manager_skips_bad_files(tmp_path):
    cv.imwrite(str(tmp_path / "good.png"), np.full((16, 16, 3), 128, np.uint8))
    (tmp_path / "broken.png").write_bytes(b"not an image")
    tm = TileManager(tmp_path)
    assert tm.num_tiles == 1 and tm.skipped_files == ["broken.png"]


def test_tile_manager_empty_dir(tmp_path):
    with pytest.raises(ValueError):
        TileManager(tmp_path)


def test_tile_features_shape(tm):
    assert tm.get_features((16, 16)).shape == (tm.num_tiles, 3)
    assert tm.get_features((1, 1)).shape == (tm.num_tiles, 3)  # tiny cells fall back to the whole tile


# matchers
def test_kdtree_equals_brute(tm):
    feats = tm.get_features((16, 16))
    q = np.random.default_rng(2).uniform(0, 255, (1024, 3)).astype(np.float32)
    a = KDTreeMatcher().fit(feats).match(q)
    b = BruteForceMatcher().fit(feats).match(q)
    assert tile_agreement(a, b) > 99.0  # only exact ties may differ


def test_make_matcher():
    assert isinstance(make_matcher("kdtree"), KDTreeMatcher)
    custom = BruteForceMatcher()
    assert make_matcher(custom) is custom
    with pytest.raises(ValueError):
        make_matcher("nope")


def test_custom_matcher_plugs_into_builder(tm, rgb):
    class FirstTile(TileMatcher):  # any TileMatcher works without changing MosaicBuilder
        def fit(self, features):
            return self

        def match(self, queries):
            return np.zeros(len(queries), dtype=np.intp)

    res = MosaicBuilder(tm, (8, 8), 256, matcher=FirstTile()).build(rgb)
    assert (res.tile_indices == 0).all()


# mosaic_builder
@pytest.mark.parametrize("size,grid", [(256, 16), (512, 32), (1024, 64), (512, (16, 32))])
def test_mosaic_shape(tm, rgb, size, grid):
    res = MosaicBuilder(tm, grid, size).build(rgb)
    rows, cols = normalize_grid_size(grid)
    assert res.mosaic.shape == (size, size, 3) and res.mosaic.dtype == np.uint8
    assert res.tile_indices.shape == (rows, cols)


def test_mosaic_cells_are_the_chosen_tiles(tm, rgb):
    b = MosaicBuilder(tm, (32, 32), 512)
    res = b.build(rgb)
    tiles = tm.get_tiles(b.cell_size)
    i, j = 7, 19
    assert np.array_equal(res.mosaic[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16], tiles[res.tile_indices[i, j]])


def test_deterministic(tm, rgb):
    b = MosaicBuilder(tm, (32, 32), 512)
    assert np.array_equal(b.create_mosaic(rgb), b.create_mosaic(rgb))


def test_matches_lab1_when_given_same_quantized_image(tm, rgb):
    """With quantization disabled on both sides, the vectorized pipeline must
    reproduce the Lab 1 tile choices exactly (same grid means, LAB, tiles)."""
    import mosaic_engine
    import preprocessing as lab1_pre
    import runner

    bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    runner.configure(512, 32)
    pre = lab1_pre.resize(lab1_pre.crop(bgr))  # Lab 1 preprocessing without k-means
    with contextlib.redirect_stdout(io.StringIO()):
        lab1 = cv.cvtColor(mosaic_engine.engine(pre), cv.COLOR_BGR2RGB)
    ours = MosaicBuilder(tm, (32, 32), 512, quantize=False).create_mosaic(rgb)
    assert cell_agreement(lab1, ours, (32, 32)) > 99.0


@pytest.mark.parametrize("kwargs", [dict(grid_size=30, image_size=512), dict(grid_size=0), dict(image_size=10), dict(grid_size="x")])
def test_invalid_parameters(tm, kwargs):
    with pytest.raises((ValueError, TypeError)):
        MosaicBuilder(tm, **kwargs)


def test_builder_rejects_wrong_tile_manager():
    with pytest.raises(TypeError):
        MosaicBuilder("tiles/")


def test_load_missing_image(tm):
    with pytest.raises(FileNotFoundError):
        MosaicBuilder(tm).create_mosaic("nope.jpg")


# metrics
def test_metrics(tm, rgb):
    assert mse(rgb, rgb) == 0
    b = MosaicBuilder(tm, (32, 32), 512)
    m = b.compute_similarity(rgb, b.create_mosaic(rgb))
    assert set(m) == {"mse", "psnr", "ssim"} and m["mse"] > 0 and -1 <= m["ssim"] <= 1
    assert compute_metrics(rgb, rgb)["ssim"] == pytest.approx(1.0)
