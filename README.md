# Photo Mosaic Generator - Lab 8

This is my Lab 1 mosaic generator ([lab-1-cs5130](https://github.com/ramshasuhail46/lab-1-cs5130)) after profiling, optimizing and splitting it into a package.
At 512x512 with a 32x32 grid it went from **0.726 s to 7.4 ms (98x faster)**.

**Live demo:** https://cs-5130-lab-8-si7vaxzeuyhswunxefe5xn.streamlit.app

**Baseline:** my own Lab 1 code, copied unchanged into `baseline/`. `baseline/runner.py` only changes Lab 1's size settings so it can run at different sizes.

## Installation

```bash
git clone https://github.com/ramshasuhail46/cs-5130-lab-8.git
cd cs-5130-lab-8
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # to run the app
pip install -r requirements-dev.txt    # also needed for the notebook and tests
```

## Usage

Web app:

```bash
streamlit run app.py
```

Upload an image or choose an example, pick the output size and grid size, and click **Generate mosaic**. The app shows the processing time, the time for each step, and MSE / SSIM / PSNR. The checkbox "Also run the Lab 1 version" runs my old code too, so you can see the speed difference.

I kept Streamlit because Lab 1 also used Streamlit.

In Python:

```python
from mosaic_generator import MosaicBuilder, TileManager

tile_manager = TileManager(tile_directory="tiles/")
builder = MosaicBuilder(tile_manager, grid_size=(32, 32))

mosaic = builder.create_mosaic("sample_images/test-image.jpg")
similarity = builder.compute_similarity("sample_images/test-image.jpg", mosaic)
print(similarity)   # {'mse': ..., 'psnr': ..., 'ssim': ...}
```

Tests:

```bash
pytest
```

## Performance

Lab 1 times are the mean of 3 runs and Lab 8 the mean of 10 runs, each after one warm-up run (MacBook, Apple Silicon, Python 3.13).

| Image size | Grid size | Lab 1 (s) | Lab 8 (s) | Speedup |
|---|---|---|---|---|
| 256x256 | 16x16 | 0.241 | 0.0055 | 44x |
| 256x256 | 32x32 | 0.249 | 0.0056 | 45x |
| 256x256 | 64x64 | 0.255 | 0.0063 | 41x |
| 512x512 | 16x16 | 0.722 | 0.0068 | 105x |
| **512x512** | **32x32** | **0.726** | **0.0074** | **98x** |
| 512x512 | 64x64 | 0.773 | 0.0082 | 94x |
| 1024x1024 | 16x16 | 2.801 | 0.0148 | 189x |
| 1024x1024 | 32x32 | 2.805 | 0.0148 | 190x |
| **1024x1024** | **64x64** | **2.871** | **0.0147** | **195x** |

![Execution time](figures/execution_time.png)
![Speedup](figures/speedup.png)
![Scaling](figures/scaling.png)

### What I changed

Profiling showed where the time went in Lab 1:

1. **k-means took about 80% of the time.** It ran 10 times on every pixel. Now it runs once on a sample of 8,192 pixels, and each pixel gets its colour from a lookup table.
2. **`np.unique` took about 16%** and its result was never used. I removed it.
3. **All 560 tiles were loaded from disk on every run.** `TileManager` now loads them once and keeps them in memory.
4. The nested loop that pasted the tiles is replaced by array indexing, and tile matching uses a k-d tree (`scipy.spatial.cKDTree`).

Step by step at 512x512 / 32x32:

| Change | Time | vs Lab 1 |
|---|---|---|
| Lab 1 | 771 ms | 1.0x |
| + tiles cached in memory | 749 ms | 1.0x |
| + removed unused `np.unique` | 635 ms | 1.2x |
| + k-d tree, no paste loop | 610 ms | 1.3x |
| + faster k-means (final) | 7.4 ms | 104x |

### Is the output still correct?

Lab 1 doesn't give the same result every time, because k-means starts from random centres. At 512x512 / 32x32:

| Comparison | Same tile | MSE |
|---|---|---|
| Lab 1 vs Lab 1 (different seeds) | 91.7% | 46.2 |
| **Lab 8 vs Lab 1** | **87.0%** | **69.4** |
| Lab 8 vs Lab 1, both without k-means | 99.9% | 0.5 |

Without k-means, the cell colours are exactly the same as Lab 1. The 0.1% that differs are ties, where two tiles are exactly equally close. Details are in `profiling_analysis.ipynb`.

## Project structure

```text
mosaic_generator/
    __init__.py          exports MosaicBuilder and TileManager
    image_processor.py   loading, crop/resize, k-means, grid functions
    tile_manager.py      TileManager: loads tiles once, caches resized tiles and colours
    matchers.py          KDTreeMatcher and BruteForceMatcher (find the closest tile)
    mosaic_builder.py    MosaicBuilder: runs the steps, create_mosaic(), compute_similarity()
    metrics.py           MSE, PSNR, SSIM
    config.py            all settings
    utils.py             grid size checks and timing
app.py                   Streamlit app
baseline/                Lab 1 code (unchanged) + runner.py
benchmarks/              stages.py (optimizations one at a time), profile_run.py (cProfile)
profiling_analysis.ipynb profiling and benchmarks (Parts 1 and 2)
report/                  performance report (PDF)
figures/                 charts
sample_images/           example images and the 256/512/1024 test images
tests/test_mosaic.py     unit tests
tiles/                   560 tile images (16x16)
```

How the code is organised:
- **One job per module.** Image functions, tiles, matching, metrics and the main pipeline are all separate, and `app.py` only has UI code.
- **Easy to extend.** A new matcher is a small class with `fit()` and `match()`. `MosaicBuilder` works with any of them without changes, and there's a test that checks this with a custom matcher.
- **No repeated code.** Grid checking is only in `utils.cell_shape`, and RGB to LAB conversion is only in `colors_to_lab`.
- **Simple to use.** You only need `TileManager`, `MosaicBuilder` and `create_mosaic()`.

## Sample images

`test-image.jpg` and `test-image1.jpg` are from Lab 1. `astronaut.jpg`, `coffee.jpg` and `chelsea.jpg` are the free sample images that come with scikit-image.
