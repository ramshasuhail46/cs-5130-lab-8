# Photo Mosaic Generator: Lab 8 (Profiling, Optimization and Refactoring)

This is a profiled, vectorized and modular version of my [Lab 1 mosaic generator](https://github.com/ramshasuhail46/lab-1-cs5130).
It is **101× faster** than Lab 1 at 512×512 with a 32×32 grid (0.726 s → 7.2 ms).

**Live demo:** https://cs-5130-lab-8-si7vaxzeuyhswunxefe5xn.streamlit.app

**Baseline:** my own Lab 1 code, kept unmodified in [`baseline/`](baseline/). `baseline/runner.py` only patches its module-level size constants so it can run at every benchmark size.

## Installation

```bash
git clone https://github.com/ramshasuhail46/cs-5130-lab-8.git
cd cs-5130-lab-8
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # app + package
pip install -r requirements-dev.txt      # + notebook, line_profiler, pytest
```

## Usage

### Web app (Streamlit)

```bash
streamlit run app.py
```

Upload an image or pick one of the examples. You can set the output size, grid size, k-means quantization and matcher (k-d tree or brute force). The app shows processing time, a per-stage timing breakdown and MSE/SSIM/PSNR. An optional checkbox runs the original Lab 1 code next to it for a live side-by-side speed comparison. Tiles load **once per server** via `st.cache_resource`, not on every request.

I kept **Streamlit** (Lab 1 was also deployed with Streamlit) so the deployment workflow carries over unchanged.

### Python API

```python
from mosaic_generator import MosaicBuilder, TileManager

tile_manager = TileManager(tile_directory="tiles/")          # loads tiles once
builder = MosaicBuilder(tile_manager, grid_size=(32, 32), image_size=512)

mosaic = builder.create_mosaic("sample_images/test-image.jpg")   # (512, 512, 3) uint8 RGB
similarity = builder.compute_similarity("sample_images/test-image.jpg", mosaic)
# {'mse': ..., 'psnr': ..., 'ssim': ...}

result = builder.build("sample_images/test-image.jpg")          # mosaic + tile indices + per-stage timings
print(result.timings, result.total_time)
```

### Reproduce the benchmarks

```bash
python benchmarks/make_notebook.py      # (re)generates profiling_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace profiling_analysis.ipynb
python benchmarks/build_docs.py         # README tables + report from benchmarks/results.json
pytest -q                               # 24 unit tests
```

## Performance benchmarks (Lab 1 baseline vs Lab 8)

Means of 3 runs for the baseline and 10 for Lab 8, each after one warm-up run. Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, Python 3.13.7.

| Image size | Grid size | Baseline time (s) | Lab 8 time (s) | Speedup |
|---|---|---|---|---|
| 256×256 | 16×16 | 0.227 | 0.0053 | **43×** |
| 256×256 | 32×32 | 0.232 | 0.0054 | **43×** |
| 256×256 | 64×64 | 0.254 | 0.0065 | **39×** |
| 512×512 | 16×16 | 0.721 | 0.0072 | **101×** |
| 512×512 | 32×32 | 0.726 | 0.0072 | **101×** |
| 512×512 | 64×64 | 0.760 | 0.0080 | **95×** |
| 1024×1024 | 16×16 | 2.792 | 0.0156 | **178×** |
| 1024×1024 | 32×32 | 2.887 | 0.0156 | **185×** |
| 1024×1024 | 64×64 | 2.932 | 0.0151 | **194×** |

![Execution time](figures/execution_time.png)
![Speedup](figures/speedup.png)
![Scaling](figures/scaling.png)

### What made it fast (512×512, 32×32, cumulative)

| Step | Time | Total speedup |
|---|---|---|
| Lab 1 baseline | 776.1 ms | 1.0× |
| + cache tiles in memory | 752.4 ms | 1.0× |
| + remove dead np.unique palette | 635.0 ms | 1.2× |
| + k-d tree + vectorized paste | 635.5 ms | 1.2× |
| + fast k-means (sample + LUT) = final | 7.5 ms | 103.2× |

1. **k-means quantization** was 80% of the runtime: 10 restarts over all 262k pixels. Lab 8 fits the 32 centres on an 8k-pixel strided sample with 1 restart. It then maps every pixel through a 32,768-entry lookup table (top 5 bits per channel), so there is no N×K distance matrix.
2. **Dead code:** `np.unique(axis=0)` built a palette image that was never used. It took 16% of the runtime and is now removed.
3. **Tile I/O:** 560 tiles were re-read and resized on every call. `TileManager` now loads them once and caches the resized stacks, LAB features and the k-d tree per cell size.
4. **Matching and assembly:** a `scipy.spatial.cKDTree` replaces the cells × tiles distance tensor, and fancy indexing plus a reshape replaces the nested paste loop. Cell means come from `cv.resize(INTER_AREA)`, which gives exact block averages and is about 6× faster than `reshape().mean()`.

### Correctness

The Lab 1 baseline itself is non-deterministic (random k-means++ seeding). At 512×512 / 32×32:

| Comparison | Same tile (% of cells) | MSE between mosaics |
|---|---|---|
| Lab 1 vs Lab 1 (different seeds) | 91.7% | 46.2 |
| **Lab 8 vs Lab 1** | **87.0%** | **69.4** |
| Lab 8 vs Lab 1, both without k-means | 99.9% | 0.5 |

With quantization disabled on both sides, Lab 8 reproduces Lab 1 exactly: cell means and LAB values are bit-identical. The few differing cells are exact distance ties between two tiles, which Lab 1 breaks by `os.listdir` order.

## Project structure

```text
mosaic_generator/
├── __init__.py          # exports MosaicBuilder, TileManager
├── image_processor.py   # loading, RGB conversion, crop/resize, fast k-means, grid division
├── tile_manager.py      # TileManager: load once, cache tiles / LAB features / k-d tree
├── mosaic_builder.py    # MosaicBuilder: pipeline, validation, timings, similarity
├── metrics.py           # MSE, PSNR, SSIM (scikit-image), tile/cell agreement
├── config.py            # all constants (sizes, k-means, LUT bits, matcher)
└── utils.py             # grid-size normalisation, timers
app.py                   # Streamlit web interface
baseline/                # unmodified Lab 1 code + runner.py wrapper
benchmarks/              # notebook generator, staged optimizations, cProfile script, doc builder
profiling_analysis.ipynb # Part 1 and Part 2 analysis (executed)
figures/                 # charts used in README and report
report/                  # performance report (HTML source + PDF)
sample_images/           # example inputs and the 256/512/1024 test suite
tests/test_mosaic.py     # 24 pytest unit tests
tiles/                   # 560 16×16 tiles
```

## Deploying (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. On share.streamlit.io choose **New app**, then select the repo, branch `main` and main file `app.py`.
3. Python version 3.12 or newer. `requirements.txt` is picked up automatically.
4. Paste the resulting URL at the top of this README and in the report.

Sample images: `test-image.jpg` and `test-image1.jpg` are from Lab 1. `astronaut.jpg`, `coffee.jpg` and `chelsea.jpg` are the public-domain/CC0 sample images bundled with scikit-image.
