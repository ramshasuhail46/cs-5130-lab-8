"""Builds README.md and report/report.html from benchmarks/results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "benchmarks" / "results.json").read_text())
T = {(t["size"], t["grid"]): t for t in R["timings"]}
REQ = [(256, 16), (512, 32), (1024, 64)]
C = {(c["size"], c["grid"]): c for c in R["correctness"]}
SH = R["baseline_profile_shares"]
ST = R["stages"]
APP_URL = "https://YOUR-APP.streamlit.app"          # <-- replace after deploying
REPO_URL = "https://github.com/ramshasuhail46/cs-5130-lab-8"
s512 = T[(512, 32)]["speedup"]

def ms(x): return f"{x*1000:.1f} ms"

# ------------------------------------------------------------------ README
md_rows = "\n".join(
    f"| {s}×{s} | {g}×{g} | {T[(s,g)]['baseline']:.3f} | {T[(s,g)]['optimized']:.4f} | **{T[(s,g)]['speedup']:.0f}×** |"
    for s in (256, 512, 1024) for g in (16, 32, 64))
readme = f"""# Photo Mosaic Generator: Lab 8 (Profiling, Optimization and Refactoring)

This is a profiled, vectorized and modular version of my [Lab 1 mosaic generator](https://github.com/ramshasuhail46/lab-1-cs5130).
It is **{s512:.0f}× faster** than Lab 1 at 512×512 with a 32×32 grid ({T[(512,32)]['baseline']:.3f} s → {ms(T[(512,32)]['optimized'])}).

**Live demo:** {APP_URL}

**Baseline:** my own Lab 1 code, kept unmodified in [`baseline/`](baseline/). `baseline/runner.py` only patches its module-level size constants so it can run at every benchmark size.

## Installation

```bash
git clone {REPO_URL}.git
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
# {{'mse': ..., 'psnr': ..., 'ssim': ...}}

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

Means of 3 runs for the baseline and 10 for Lab 8, each after one warm-up run. Machine: {R['platform']}, Python {R['python']}.

| Image size | Grid size | Baseline time (s) | Lab 8 time (s) | Speedup |
|---|---|---|---|---|
{md_rows}

![Execution time](figures/execution_time.png)
![Speedup](figures/speedup.png)
![Scaling](figures/scaling.png)

### What made it fast (512×512, 32×32, cumulative)

| Step | Time | Total speedup |
|---|---|---|
""" + "\n".join(f"| {s['name'][3:]} | {ms(s['seconds'])} | {ST[0]['seconds']/s['seconds']:.1f}× |" for s in ST) + f"""

1. **k-means quantization** was {100*SH['quantization']:.0f}% of the runtime: 10 restarts over all 262k pixels. Lab 8 fits the 32 centres on an 8k-pixel strided sample with 1 restart. It then maps every pixel through a 32,768-entry lookup table (top 5 bits per channel), so there is no N×K distance matrix.
2. **Dead code:** `np.unique(axis=0)` built a palette image that was never used. It took {100*SH['image_colour_map_display']:.0f}% of the runtime and is now removed.
3. **Tile I/O:** 560 tiles were re-read and resized on every call. `TileManager` now loads them once and caches the resized stacks, LAB features and the k-d tree per cell size.
4. **Matching and assembly:** a `scipy.spatial.cKDTree` replaces the cells × tiles distance tensor, and fancy indexing plus a reshape replaces the nested paste loop. Cell means come from `cv.resize(INTER_AREA)`, which gives exact block averages and is about 6× faster than `reshape().mean()`.

### Correctness

The Lab 1 baseline itself is non-deterministic (random k-means++ seeding). At 512×512 / 32×32:

| Comparison | Same tile (% of cells) | MSE between mosaics |
|---|---|---|
| Lab 1 vs Lab 1 (different seeds) | {C[(512,32)]['base_vs_base_agree']:.1f}% | {C[(512,32)]['base_vs_base_mse']:.1f} |
| **Lab 8 vs Lab 1** | **{C[(512,32)]['opt_vs_base_agree']:.1f}%** | **{C[(512,32)]['opt_vs_base_mse']:.1f}** |
| Lab 8 vs Lab 1, both without k-means | {C[(512,32)]['exact_agree']:.1f}% | {C[(512,32)]['exact_mse']:.1f} |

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
"""
(ROOT / "README.md").write_text(readme)

# ------------------------------------------------------------------ report
def trow(s, g, bold=False):
    t = T[(s, g)]; b = ' class="req"' if bold else ''
    return f"<tr{b}><td>{s}×{s}</td><td>{g}×{g}</td><td>{t['baseline']:.3f}</td><td>{t['optimized']:.4f}</td><td>{t['speedup']:.0f}×</td></tr>"

table_req = "\n".join(trow(s, g, True) for s, g in REQ)
table_all = "\n".join(trow(s, g, (s, g) in REQ) for s in (256, 512, 1024) for g in (16, 32, 64))
stage_rows = "\n".join(
    f"<tr><td>{s['name'][:2]}</td><td>{s['name'][3:].replace(' = final','')}</td><td>{ms(s['seconds'])}</td>"
    f"<td>{(ST[i-1]['seconds']/s['seconds']) if i else 1:.2f}×</td><td>{ST[0]['seconds']/s['seconds']:.1f}×</td></tr>"
    for i, s in enumerate(ST))
corr_rows = "\n".join(
    f"<tr><td>{s}²/{g}×{g}</td><td>{C[(s,g)]['base_vs_base_agree']:.1f}% / {C[(s,g)]['base_vs_base_mse']:.0f}</td>"
    f"<td><b>{C[(s,g)]['opt_vs_base_agree']:.1f}% / {C[(s,g)]['opt_vs_base_mse']:.0f}</b></td>"
    f"<td>{C[(s,g)]['exact_agree']:.1f}% / {C[(s,g)]['exact_mse']:.1f}</td></tr>" for s, g in REQ)
ot = R["optimized_stage_timings"]

html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Lab 8 Performance Report</title>
<style>
@page {{ size: Letter; margin: 0.6in 0.65in; }}
body {{ font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 9.6pt; line-height: 1.38; color: #1d1d1b; }}
h1 {{ font-size: 16pt; margin: 0 0 2px; }} .sub {{ color: #52514e; margin: 0 0 8px; font-size: 9pt; }}
h2 {{ font-size: 11.5pt; margin: 11px 0 4px; border-bottom: 1px solid #ddd; padding-bottom: 2px; }}
h3 {{ font-size: 10pt; margin: 7px 0 2px; break-after: avoid; }} h2 {{ break-after: avoid; }}
p {{ margin: 3px 0 5px; }} ul, ol {{ margin: 3px 0 5px; padding-left: 18px; }} li {{ margin: 1px 0; }}
table {{ border-collapse: collapse; margin: 4px 0 6px; font-size: 8.8pt; }}
th, td {{ border-bottom: 1px solid #e3e2dd; padding: 2px 8px; text-align: left; }}
th {{ background: #f4f3ef; }} tr.req td {{ font-weight: 600; }}
td:nth-child(n+3) {{ text-align: right; font-variant-numeric: tabular-nums; }}
code, pre {{ font-family: Menlo, monospace; font-size: 7.9pt; }}
pre {{ background: #f6f6f3; padding: 5px 7px; border-radius: 3px; margin: 3px 0 6px; white-space: pre-wrap; }}
.figrow {{ display: flex; gap: 10px; }} .figrow img {{ width: 49%; }}
img {{ max-width: 100%; }} .cap {{ font-size: 8pt; color: #52514e; margin-top: -2px; }}
.kpi {{ display: flex; gap: 12px; margin: 6px 0; }} .kpi div {{ flex: 1; background: #f4f3ef; padding: 5px 8px; border-radius: 4px; }}
.kpi b {{ font-size: 13pt; display: block; }}
.pb {{ page-break-before: always; }}
</style></head><body>

<h1>Lab 8: Profiling, Optimizing and Refactoring the Mosaic Generator</h1>
<p class="sub">CS5130 · Baseline: my own Lab 1 code (unmodified, in <code>baseline/</code>) · Repo: {REPO_URL} · Demo: {APP_URL}</p>

<h2>1. Executive summary</h2>
<p>I profiled my Lab 1 Streamlit mosaic generator, removed its bottlenecks, and refactored it into the <code>mosaic_generator</code> package.
Lab 1 already used NumPy reshaping for grid averages and broadcasting for colour distances. The profiler showed that the real costs were elsewhere: a
10-restart k-means over every pixel, a dead <code>np.unique</code> computation, and reloading 560 tiles on each call.</p>
<div class="kpi">
<div><b>{s512:.0f}×</b>speedup at 512²/32×32<br>({T[(512,32)]['baseline']:.3f} s → {ms(T[(512,32)]['optimized'])})</div>
<div><b>{T[(256,16)]['speedup']:.0f}× – {T[(1024,64)]['speedup']:.0f}×</b>across the required configurations</div>
<div><b>{C[(512,32)]['opt_vs_base_agree']:.0f}%</b>same tiles as Lab 1 (Lab 1 vs itself: {C[(512,32)]['base_vs_base_agree']:.0f}%)</div>
<div><b>0</b>Python loops over cells or pixels</div>
</div>

<h2>2. Profiling analysis</h2>
<p>Tools: <code>cProfile</code> (function level, run in a clean subprocess because profiling inside the Jupyter kernel also captured event-loop noise) and
<code>line_profiler</code> (<code>%lprun</code>). Test suite: 256², 512² and 1024² images × 16, 32 and 64 grids, 3 runs each. cProfile excerpt at 512²/32×32, sorted by internal time:</p>
<pre>   ncalls  tottime  cumtime  function
        1    {SH['kmeans (C call)']*R['baseline_profile_total']:.3f}    {SH['kmeans (C call)']*R['baseline_profile_total']:.3f}  {{kmeans}}                       &lt;- preprocessing.quantization
        1    {SH['np.unique (sort)']*R['baseline_profile_total']:.3f}    {SH['np.unique (sort)']*R['baseline_profile_total']:.3f}  {{method 'sort' of ndarray}}     &lt;- np.unique in image_colour_map_display
      560    {SH['cv.imread x560']*R['baseline_profile_total']:.3f}    {SH['cv.imread x560']*R['baseline_profile_total']:.3f}  {{imread}}                       &lt;- tile_mapping, every call
        1    0.005    {SH['tile_mapping']*R['baseline_profile_total']:.3f}  mosaic_engine.py:51(tile_mapping)
   total {R['baseline_profile_total']:.3f} s</pre>
<h3>Top 3 bottlenecks and why</h3>
<ol>
<li><b>k-means quantization: {100*SH['quantization']:.0f}% of runtime.</b> <code>cv.kmeans(K=32, attempts=10)</code> runs on all 262,144 pixels (1M at 1024²). The cost is
O(pixels × K × iterations × attempts), so it grows linearly with image area. line_profiler puts 99.6% of <code>quantization()</code> on that single line.</li>
<li><b>Dead palette computation: {100*SH['image_colour_map_display']:.0f}%.</b> <code>np.unique(img.reshape(-1,3), axis=0)</code> lexicographically sorts every pixel row (O(N log N)) to build a palette-mapped image.
That image is passed to <code>tile_mapping</code> but never read.</li>
<li><b>Tile I/O and per-call setup: {100*SH['tile_mapping']:.0f}%.</b> Each mosaic re-reads and decodes 560 PNGs (32% of <code>tile_mapping</code> in line_profiler), resizes them and recomputes their features.
At 64×64, the nested 4,096-iteration paste loop and a 4096×560×3 distance tensor add more per-call cost.</li>
</ol>

<h2>3. Optimization strategy</h2>
<table><tr><th></th><th>Cumulative change (512²/32×32)</th><th>Time</th><th>Step</th><th>Total</th></tr>{stage_rows}</table>
<ul>
<li><b>Fast k-means (subsample + LUT).</b> Thirty-two colour centres are a property of the colour distribution, which a strided sample of 8,192 pixels estimates almost
as well as all 262k. The fit is now 32× smaller with 1 restart instead of 10. Pixel assignment uses a 32³ lookup table: for each 5-bit-per-channel RGB bin it stores the nearest centre,
computed with one <code>(32768×3)·(3×32)</code> matmul. Every pixel is then mapped with a single integer gather instead of an N×K distance matrix.
Time: {ST[3]['seconds']*1000:.0f} ms → {ot['quantize']*1000:.1f} ms.</li>
<li><b>Dead-code removal.</b> Deleting the unused palette step saved the {SH['image_colour_map_display']*R['baseline_profile_total']*1000:.0f} ms sort outright.</li>
<li><b>Caching (<code>TileManager</code>).</b> Tiles are read once at start-up. Resized tile stacks, centre-crop LAB features and a <code>cKDTree</code> are memoised per cell size, so a repeated request does no tile work.
In the app, <code>st.cache_resource</code> shares one <code>TileManager</code> across all users.</li>
<li><b>Vectorized grid, matching and assembly.</b> Cell means: <code>cv.resize(img_f64, (cols, rows), INTER_AREA)</code> computes exact non-overlapping block means in one C++ pass, about 6× faster than <code>reshape(...).mean(axis=(1,3))</code> (equality is unit-tested).
Matching: a k-d tree query costs O(cells·log tiles) instead of a cells×tiles×3 tensor. Assembly: <code>tiles[idx].transpose(0,2,1,3,4).reshape(H,W,3)</code> replaces the double loop.
These changes matter little at 512²/32 (Lab 1 was already partly vectorized) but remove all grid²-scaling Python work.</li>
<li><b>Resizing.</b> The image is centre-cropped (a view) and resized once. Resizing is skipped when the size already matches.</li>
</ul>
<div style="display:flex;gap:10px"><pre style="flex:1"># before (Lab 1): 4,096 Python iterations at 64x64
for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        tile = tile_images[best[i, j]]
        canvas[i*T:(i+1)*T, j*T:(j+1)*T] = tile</pre><pre style="flex:1"># after (Lab 8): one gather + reshape
# tiles[indices]: (r, c, h, w, 3)
mosaic = (tiles[indices]
          .transpose(0, 2, 1, 3, 4)
          .reshape(r * h, c * w, 3))</pre></div>

<h2>4. Performance results</h2>
<div style="display:flex;gap:14px;align-items:flex-start">
<div><table><tr><th>Image size</th><th>Grid size</th><th>Baseline (s)</th><th>Lab 8 (s)</th><th>Speedup</th></tr>{table_req}</table>
<p class="cap">Mean of 3 baseline runs / 10 optimized runs after one warm-up. All 9 configurations are in Appendix A.<br>{R['platform']}, Python {R['python']}.</p></div>
<div style="flex:1"><p><b>Target met:</b> {s512:.0f}× at 512²/32×32 (target ≥ 20×, stretch 50–100×). The speedup grows with image size because the baseline is O(pixels·K·attempts).
The optimized k-means fit uses a fixed sample size, so only the cheap O(pixels) LUT gather grows.</p></div></div>
<div class="figrow"><img src="../figures/execution_time.png"><img src="../figures/speedup.png"></div>
<img src="../figures/scaling.png" style="width:80%;display:block;margin:2px auto">
<p class="cap">Scaling: the baseline grows ~3.3–3.9× per 4× pixels and grid size barely matters. Lab 8 stays almost flat up to 512², then grows gently.</p>

<h3>Correctness check</h3>
<p>Lab 1 uses random k-means++ seeding, so it does not even agree with itself. Each cell reports % of cells with the same tile / pixel MSE between the mosaics:</p>
<table><tr><th>Config</th><th>Lab 1 vs Lab 1 (seeds)</th><th>Lab 8 vs Lab 1</th><th>Both without k-means</th></tr>{corr_rows}</table>
<p>With quantization disabled on both sides, Lab 8's cell means and LAB values are <b>bit-identical</b> to Lab 1. The remaining 0–0.5% of differing cells are exact distance ties
between two tiles (Lab 1 breaks ties in <code>os.listdir</code> order). The full-pipeline agreement of {C[(512,32)]['opt_vs_base_agree']:.0f}% is within a few points of Lab 1's own
run-to-run agreement ({C[(512,32)]['base_vs_base_agree']:.0f}%). The differences are near-ties among 560 densely spaced solid-colour tiles and are visually indistinguishable (Appendix B).</p>

<h2>5. Code quality improvements</h2>
<p>The four flat Lab 1 scripts became a package with one responsibility per module: <code>image_processor</code> (I/O, RGB conversion, crop/resize, quantization, grid),
<code>tile_manager</code> (tile library and caches), <code>mosaic_builder</code> (pipeline), <code>metrics</code> (MSE/PSNR/SSIM via scikit-image, agreement), <code>config</code> (every constant) and <code>utils</code>.
<code>app.py</code> only handles UI.</p>
<ul>
<li><b>Design patterns:</b> <i>Facade</i> (<code>MosaicBuilder.create_mosaic</code> hides five stages), <i>dependency injection</i> (the builder receives a <code>TileManager</code>, so one cache serves many builders and tests can inject a temp folder),
<i>memoisation/cache</i> (per-cell-size dicts), <i>Strategy</i> (<code>matcher="kdtree" | "brute"</code>), and a <i>result object</i> (<code>MosaicResult</code> dataclass with indices and timings).</li>
<li><b>Error handling:</b> grid/image-size validation with actionable messages, a missing tile folder raises <code>FileNotFoundError</code>, unreadable tiles are skipped and logged, an empty folder raises <code>ValueError</code>, and grayscale/RGBA/float inputs are normalised.</li>
<li><b>Docs and tests:</b> Google-style docstrings with types on every function, plus 24 pytest tests. These include equivalence tests (k-d tree vs brute force, resize-mean vs reshape-mean, Lab 8 vs Lab 1 without k-means).</li>
<li><b>Benefits:</b> each stage can be profiled, tested and swapped on its own. The app gained per-stage timings, a live Lab 1 comparison and new controls with no algorithm code in the UI.</li>
</ul>

<h2>6. Challenges and lessons learned</h2>
<ul>
<li><b>"Already vectorized" code can still be 100× too slow.</b> Removing the remaining loops (S3) gave no measurable gain at 512²/32×32 because they were not the hot path. Only the profiler pointed at k-means and a dead <code>np.unique</code>.</li>
<li><b>Correctness against a non-deterministic baseline.</b> Comparing to a single Lab 1 run would be misleading. I measured Lab 1's own noise floor and isolated the exact stages by disabling quantization.</li>
<li><b>Chasing the last 0.5%.</b> Even with k-means disabled, ~0.5% of cells differed from Lab 1. Comparing intermediate arrays showed the cell means and LAB values were identical (max difference 0.0). The differing cells were exact distance ties between two tiles, resolved in a different file order. I also compute block means in float64 so that truncation to uint8 matches Lab 1's <code>np.mean</code>.</li>
<li><b>Trade-offs:</b> the faster k-means is an approximation (sampled fit, 5-bit LUT bins), accepted because its effect is smaller than Lab 1's own seed variance. It can be turned off (<code>quantize=False</code>), which is faster still.
The cache uses memory per cell size (≈ tiles × cell area × 3 bytes, e.g. 0.4 MB at 16×16).</li>
<li><b>Measurement hygiene:</b> warm-up runs, repeated runs with std, <code>perf_counter</code>, and cProfile in a clean process (in-kernel profiling counted Jupyter's event loop).</li>
</ul>

<div class="pb"></div>
<h2>Appendix A: All 9 configurations</h2>
<table><tr><th>Image size</th><th>Grid size</th><th>Baseline (s)</th><th>Lab 8 (s)</th><th>Speedup</th></tr>{table_all}</table>
<img src="../figures/stages.png" style="width:85%">
<p class="cap">Per-stage time of the final pipeline at 512²/32×32: preprocess {ot['preprocess']*1000:.2f} ms, quantize {ot['quantize']*1000:.2f} ms, match {ot['match']*1000:.2f} ms, assemble {ot['assemble']*1000:.2f} ms.</p>
<h2>Appendix B: Visual comparison (512², 32×32)</h2>
<img src="../figures/visual_comparison.png">
<p class="cap">Differences concentrate where neighbouring tiles have almost the same colour. Full profiler outputs (cProfile and line_profiler for the baseline and the optimized code) are in <code>profiling_analysis.ipynb</code>.</p>
</body></html>"""
(ROOT / "report" / "report.html").write_text(html)
print("README.md and report/report.html written")
