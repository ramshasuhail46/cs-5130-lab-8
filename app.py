"""Streamlit app for the Lab 8 mosaic generator.

Run with: streamlit run app.py
"""
import contextlib
import io
import sys
import time
from pathlib import Path

import cv2 as cv
import streamlit as st
from PIL import Image

from mosaic_generator import MosaicBuilder, TileManager, config
from mosaic_generator.image_processor import load_image

ROOT = Path(__file__).parent

st.set_page_config(page_title="Photo Mosaic Generator", page_icon="🧩", layout="wide")


@st.cache_resource
def get_tile_manager():
    """Load the tiles once when the server starts (shared by all users)."""
    return TileManager(config.DEFAULT_TILE_DIR)


def run_lab1(rgb, image_size, grid):
    """Run my original Lab 1 code so the app can compare the speed."""
    sys.path.insert(0, str(ROOT / "baseline"))
    import runner

    bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):  # Lab 1 prints to the console
        out = runner.baseline_mosaic(bgr, image_size, grid)
    seconds = time.perf_counter() - start
    return cv.cvtColor(out, cv.COLOR_BGR2RGB), seconds


tile_manager = get_tile_manager()

st.title("🧩 Photo Mosaic Generator")
st.caption(f"Lab 8: optimized version of Lab 1. {tile_manager.num_tiles} tiles loaded in memory.")

# settings
with st.sidebar:
    st.header("Settings")
    image_size = st.select_slider("Output size (px)", options=[256, 512, 1024], value=512)
    grid_options = [g for g in [8, 16, 32, 64, 128] if image_size // g >= 2]
    grid = st.select_slider("Grid size (cells across and down)", options=grid_options, value=32)
    quantize = st.checkbox("K-means colour quantization", value=True)
    matcher = st.radio("Tile matcher", ["kdtree", "brute"], horizontal=True)
    compare = st.checkbox("Also run the Lab 1 version (slow)")

# input image
samples = sorted(p.name for p in config.SAMPLE_IMAGE_DIR.iterdir()
                 if p.suffix.lower() in config.IMAGE_EXTENSIONS)
left, right = st.columns(2)
uploaded = left.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"])
sample_name = right.selectbox("...or pick an example", samples)

try:
    if uploaded is not None:
        image = load_image(Image.open(uploaded))
        image_name = uploaded.name
    else:
        image = load_image(config.SAMPLE_IMAGE_DIR / sample_name)
        image_name = sample_name
except Exception as e:
    st.error(f"Could not read the image: {e}")
    st.stop()

# generate
if st.button("Generate mosaic", type="primary") or "result" not in st.session_state:
    try:
        builder = MosaicBuilder(tile_manager, grid_size=grid, image_size=image_size,
                                quantize=quantize, matcher=matcher)
        result = builder.build(image)
        scores = builder.compute_similarity(image, result.mosaic)
    except (ValueError, TypeError) as e:
        st.error(str(e))
        st.stop()
    lab1 = run_lab1(image, image_size, grid) if compare else None
    st.session_state["result"] = (image_name, image_size, grid, result, scores, lab1)

image_name, image_size, grid, result, scores, lab1 = st.session_state["result"]

# results
col1, col2, col3, col4 = st.columns(4)
col1.metric("Processing time", f"{result.total_time * 1000:.1f} ms")
col2.metric("MSE", f"{scores['mse']:.1f}")
col3.metric("SSIM", f"{scores['ssim']:.3f}")
col4.metric("PSNR", f"{scores['psnr']:.2f} dB")

if lab1 is not None:
    lab1_mosaic, lab1_time = lab1
    speedup = lab1_time / result.total_time
    st.success(f"Lab 1: {lab1_time:.3f} s, Lab 8: {result.total_time:.4f} s ({speedup:.0f}x faster)")

columns = st.columns(3 if lab1 is not None else 2)
columns[0].image(image, caption=f"Input: {image_name}", width="stretch")
columns[1].image(result.mosaic, caption=f"Mosaic ({image_size}px, {grid}x{grid} grid)",
                 width="stretch")
if lab1 is not None:
    columns[2].image(lab1[0], caption="Lab 1 mosaic", width="stretch")

with st.expander("Time per step"):
    st.table({step: f"{sec * 1000:.2f} ms" for step, sec in result.timings.items()})

png = io.BytesIO()
Image.fromarray(result.mosaic).save(png, format="PNG")
st.download_button("Download mosaic", png.getvalue(), file_name="mosaic.png", mime="image/png")
