"""Streamlit web interface for the optimized mosaic generator (Lab 8).

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import streamlit as st
from PIL import Image

from mosaic_generator import MosaicBuilder, TileManager
from mosaic_generator import config
from mosaic_generator.image_processor import load_image

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Photo Mosaic Generator", page_icon="🧩", layout="wide")


@st.cache_resource(show_spinner="Loading tile library (once per server)…")
def get_tile_manager() -> TileManager:
    """Load tiles once per server process; every request reuses the cache."""
    return TileManager(config.DEFAULT_TILE_DIR)


def run_baseline(rgb: np.ndarray, image_size: int, grid: int):
    """Run the original Lab 1 code for a side-by-side timing comparison."""
    sys.path.insert(0, str(ROOT / "baseline"))
    import runner  # noqa: WPS433  (Lab 1 wrapper)

    bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        out = runner.baseline_mosaic(bgr, image_size, grid)
    return cv.cvtColor(out, cv.COLOR_BGR2RGB), time.perf_counter() - start


tm = get_tile_manager()

st.title("🧩 Photo Mosaic Generator")
st.caption(
    f"Lab 8: profiled, vectorized and refactored. {tm.num_tiles} tiles are cached in memory. "
    "The pipeline is fully vectorized with a k-d tree for tile matching."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    image_size = st.select_slider("Output size (px)", options=[256, 512, 1024], value=512)
    valid_grids = [g for g in (8, 16, 32, 64, 128) if image_size % g == 0 and image_size // g >= 2]
    grid = st.select_slider("Grid size (cells across and down)", options=valid_grids, value=32)
    quantize = st.checkbox("K-means colour quantization", value=True,
                           help="Reduce the source to 32 colours before matching, as in Lab 1.")
    matcher = st.radio("Tile matcher", ["kdtree", "brute"], horizontal=True,
                       help="k-d tree (scipy cKDTree) or brute-force NumPy broadcasting.")
    compare = st.checkbox("Also run the Lab 1 baseline (slow)", value=False)

# -------------------------------------------------------------------- input
samples = sorted(p for p in config.SAMPLE_IMAGE_DIR.iterdir() if p.suffix.lower() in config.IMAGE_EXTENSIONS)
left, right = st.columns(2)
with left:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"])
with right:
    sample_name = st.selectbox("…or pick an example", [p.name for p in samples])

try:
    if uploaded is not None:
        source = load_image(Image.open(uploaded))
        source_label = uploaded.name
    else:
        source = load_image(config.SAMPLE_IMAGE_DIR / sample_name)
        source_label = sample_name
except Exception as exc:  # unreadable upload, etc.
    st.error(f"Could not read the image: {exc}")
    st.stop()

if st.button("Generate mosaic", type="primary") or "result" not in st.session_state:
    try:
        builder = MosaicBuilder(tm, grid_size=(grid, grid), image_size=image_size,
                                quantize=quantize, matcher=matcher)
        result = builder.build(source)
        metrics = builder.compute_similarity(source, result.mosaic)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        st.stop()
    baseline = run_baseline(source, image_size, grid) if compare else None
    st.session_state["result"] = (source_label, image_size, grid, result, metrics, baseline)

label, size_used, grid_used, result, metrics, baseline = st.session_state["result"]

# ------------------------------------------------------------------- output
c1, c2, c3, c4 = st.columns(4)
c1.metric("Processing time", f"{result.total_time * 1000:.1f} ms")
c2.metric("MSE", f"{metrics['mse']:.1f}")
c3.metric("SSIM", f"{metrics['ssim']:.3f}")
c4.metric("PSNR", f"{metrics['psnr']:.2f} dB")

if baseline is not None:
    b_img, b_time = baseline
    st.success(f"Lab 1 baseline: **{b_time:.3f} s**, optimized: **{result.total_time:.4f} s**, "
               f"so **{b_time / result.total_time:.0f}× faster**")

cols = st.columns(3 if baseline is not None else 2)
with cols[0]:
    st.image(source, caption=f"Input: {label}", use_container_width=True)
with cols[1]:
    st.image(result.mosaic, caption=f"Optimized mosaic: {size_used}px, {grid_used}×{grid_used} grid",
             use_container_width=True)
if baseline is not None:
    with cols[2]:
        st.image(baseline[0], caption="Lab 1 baseline mosaic", use_container_width=True)

with st.expander("Stage timings"):
    st.table({stage: f"{sec * 1000:.2f} ms" for stage, sec in result.timings.items()})

buf = io.BytesIO()
Image.fromarray(result.mosaic).save(buf, format="PNG")
st.download_button("Download mosaic (PNG)", buf.getvalue(), file_name="mosaic.png", mime="image/png")
