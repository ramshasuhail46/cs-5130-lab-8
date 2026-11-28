"""Generates profiling_analysis.ipynb (run it, then execute the notebook)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Lab 8: Profiling and Optimizing the Image Mosaic Generator

**Baseline used:** my own **Lab 1 code** ([lab-1-cs5130](https://github.com/ramshasuhail46/lab-1-cs5130)), copied *unmodified* into `baseline/`.
Lab 1 reads `TARGET_SIZE`, `GRID_SIZE` and `TILE_SIZE` as module constants, so `baseline/runner.py` only patches those globals to run different image and grid sizes. No algorithm code was changed.

Lab 1 was already partly vectorized: grid averages used a reshape and tile distances used broadcasting. So the big wins here come from profiling the *other* stages rather than from rewriting those loops.

Structure:
1. Setup and test suite
2. Baseline timing (all 9 image × grid combinations, 3 runs each)
3. cProfile (function level)
4. line_profiler (line level)
5. Bottlenecks identified
6. Optimizations, measured one at a time
7. Optimized timing, speedups and scaling
8. Correctness check
9. Profiling the optimized code
""")

code("""
import sys, os, platform, json, io, contextlib, cProfile, pstats, time
import numpy as np, cv2 as cv
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath('baseline'))
sys.path.insert(0, os.path.abspath('.'))
import runner, preprocessing, mosaic_engine           # Lab 1 (baseline)
from benchmarks import stages
from mosaic_generator import MosaicBuilder, TileManager
from mosaic_generator import image_processor as ip
from mosaic_generator.metrics import cell_agreement, mse, tile_agreement
from mosaic_generator.utils import time_function
%load_ext line_profiler
print(platform.platform(), '|', platform.processor() or platform.machine(), '| Python', platform.python_version())
print('numpy', np.__version__, '| opencv', cv.__version__)
""")

md("## 1. Test suite\nThe source photo (`test-image.jpg`, 1200×1600) is centre-cropped and resized to **256×256, 512×512 and 1024×1024**. Each is run with **16×16, 32×32 and 64×64** grids.")
code("""
SIZES, GRIDS = [256, 512, 1024], [16, 32, 64]
src = cv.imread('sample_images/test-image.jpg')
side = min(src.shape[:2]); y0 = (src.shape[0]-side)//2; x0 = (src.shape[1]-side)//2
os.makedirs('sample_images/test_suite', exist_ok=True)
test_bgr = {}
for s in SIZES:
    test_bgr[s] = cv.resize(src[y0:y0+side, x0:x0+side], (s, s), interpolation=cv.INTER_AREA)
    cv.imwrite(f'sample_images/test_suite/test_{s}.png', test_bgr[s])
test_rgb = {s: cv.cvtColor(im, cv.COLOR_BGR2RGB) for s, im in test_bgr.items()}
{s: im.shape for s, im in test_bgr.items()}
""")

md("## 2. Baseline timing\nEach configuration gets one warm-up run, then the mean ± std of **3 timed runs** with `time.perf_counter`. The required configurations are 256/16, 512/32 and 1024/64, but all 9 are measured.")
code("""
baseline = {}
for s in SIZES:
    for g in GRIDS:
        r = time_function(stages.stage0, test_bgr[s], s, g, repeats=3, warmup=1)
        baseline[(s, g)] = r
        print(f'{s:>5}x{s:<5} grid {g:>2}x{g:<2}  {r["mean"]:.3f} s ± {r["std"]:.3f}')
""")

md("## 3. cProfile: function-level analysis (512×512, 32×32)")
code("""
import subprocess
for s_, g_ in [(512, 32), (1024, 64)]:
    subprocess.run([sys.executable, 'benchmarks/profile_baseline.py', str(s_), str(g_), f'benchmarks/baseline_{s_}_{g_}.prof'], check=True)
pr = pstats.Stats('benchmarks/baseline_512_32.prof')
buf = io.StringIO(); pr.stream = buf; pr.strip_dirs().sort_stats('cumulative').print_stats(15); print(buf.getvalue())
""")
code("""
buf = io.StringIO(); pr.stream = buf; pr.sort_stats('tottime').print_stats(10); print(buf.getvalue())
""")
md("The same profile at **1024×1024 / 64×64**, to see how the hot spots scale:")
code("""
pr2 = pstats.Stats('benchmarks/baseline_1024_64.prof')
buf = io.StringIO(); pr2.stream = buf; pr2.strip_dirs().sort_stats('tottime').print_stats(10); print(buf.getvalue())
""")
code("""
# Share of total time per Lab 1 function (512/32), used in the report
st = pr.stats
def cum(name):
    return max(v[3] for k, v in st.items() if k[2] == name)
tot = cum('baseline_mosaic')
shares = {n: cum(n) for n in ['quantization', 'image_colour_map_display', 'tile_mapping', 'image_grid', 'resize', 'crop']}
shares['kmeans (C call)'] = cum('<kmeans>'); shares['np.unique (sort)'] = cum('unique'); shares['cv.imread x560'] = cum('<imread>')
for n, t in shares.items(): print(f'{n:<26} {t*1000:7.1f} ms  {100*t/tot:5.1f} %')
print(f'{"TOTAL":<26} {tot*1000:7.1f} ms')
""")

md("## 4. line_profiler: line-level analysis\nThe three most expensive functions, `quantization`, `image_colour_map_display` and `tile_mapping`, profiled line by line at 512×512 / 32×32.")
code("""
runner.configure(512, 32)
with contextlib.redirect_stdout(io.StringIO()):
    lp = %lprun -r -f preprocessing.quantization -f mosaic_engine.image_colour_map_display -f mosaic_engine.tile_mapping runner.baseline_mosaic(test_bgr[512], 512, 32)
lp.print_stats(output_unit=1e-3, stripzeros=True)
""")
md("`tile_mapping` at **1024×1024 / 64×64**. With 4,096 cells, the nested paste loop and the cells × tiles distance tensor (4096 × 560 × 3 values) become much larger:")
code("""
with contextlib.redirect_stdout(io.StringIO()):
    lp = %lprun -r -f mosaic_engine.tile_mapping runner.baseline_mosaic(test_bgr[1024], 1024, 64)
lp.print_stats(output_unit=1e-3, stripzeros=True)
""")

md("""
## 5. Bottlenecks identified

| # | Bottleneck | Evidence | Why it is slow |
|---|---|---|---|
| 1 | **k-means colour quantization** (`cv.kmeans`, `KMEANS_ATTEMPTS=10`, every pixel) | ~75–80% of total time in cProfile; the single `cv.kmeans` line dominates line_profiler | Runs 10 full restarts × 10 iterations over all 262,144 pixels (1,048,576 at 1024²) against 32 centres. Cost grows with *pixels × K × attempts*. Thirty-two centres can be estimated just as well from a few thousand pixels. |
| 2 | **Dead palette computation** (`np.unique(..., axis=0)` in `image_colour_map_display`) | ~15% of total time; nearly all of it in the `np.unique` line (a sort) | `np.unique` with `axis=0` sorts every pixel row-wise (O(N log N)). Its output, the palette-mapped image, is passed into `tile_mapping` but **never used**. This is pure wasted work. |
| 3 | **Tile loading on every call** (560 × `cv.imread` + `cv.resize` + feature extraction) | 560 `imread` calls per mosaic in cProfile; the load loop is the top of `tile_mapping` in line_profiler | Disk I/O and PNG decoding repeat on *every* mosaic, even though the tile set never changes. |
| 4 | **Nested Python paste loop + brute-force matching** | Grows with grid²: small at 16×16, visible in `tile_mapping` at 64×64 | 4,096 Python-level slice assignments, plus a cells × tiles × 3 float tensor (~27 MB at 64×64) built just to take an `argmin`. |
""")

md("## 6. Optimizations, measured one at a time (512×512 / 32×32)\nEach stage keeps the previous changes and adds one (see `benchmarks/stages.py`). S4 is the final `mosaic_generator` package.")
code("""
tm = TileManager('tiles')
opt_builders = {(s, g): MosaicBuilder(tm, (g, g), s) for s in SIZES for g in GRIDS}
for b in opt_builders.values(): b.build(test_rgb[b.image_size])   # warm the per-size tile cache
S, G = 512, 32
stage_fns = [
    ('S0 Lab 1 baseline',                      lambda: stages.stage0(test_bgr[S], S, G)),
    ('S1 + cache tiles in memory',             lambda: stages.stage1(test_bgr[S], S, G)),
    ('S2 + remove dead np.unique palette',     lambda: stages.stage2(test_bgr[S], S, G)),
    ('S3 + k-d tree + vectorized paste',       lambda: stages.stage3(test_bgr[S], S, G)),
    ('S4 + fast k-means (sample + LUT) = final', lambda: opt_builders[(S, G)].create_mosaic(test_rgb[S])),
]
stage_times = []
for name, fn in stage_fns:
    r = time_function(fn, repeats=5 if 'S4' not in name else 20, warmup=1)
    stage_times.append((name, r['mean']))
prev = stage_times[0][1]
print(f'{"stage":<44}{"time (ms)":>10}{"step x":>9}{"total x":>9}')
for name, t in stage_times:
    print(f'{name:<44}{t*1000:>10.2f}{prev/t:>9.2f}{stage_times[0][1]/t:>9.1f}'); prev = t
""")

md("## 7. Optimized timing, speedups and scaling\nSame test suite as Part 1. Each configuration gets one warm-up run (fills the per-cell-size tile cache, as happens once at app start-up), then the mean of 10 runs.")
code("""
optimized = {}
for s in SIZES:
    for g in GRIDS:
        optimized[(s, g)] = time_function(opt_builders[(s, g)].create_mosaic, test_rgb[s], repeats=10, warmup=1)
rows = []
print(f'{"image":>11} {"grid":>7} {"baseline (s)":>13} {"Lab 8 (s)":>10} {"speedup":>8}')
for s in SIZES:
    for g in GRIDS:
        b, o = baseline[(s, g)]['mean'], optimized[(s, g)]['mean']
        rows.append(dict(size=s, grid=g, baseline=b, baseline_std=baseline[(s, g)]['std'], optimized=o,
                         optimized_std=optimized[(s, g)]['std'], speedup=b / o))
        flag = '  <- required' if (s, g) in [(256, 16), (512, 32), (1024, 64)] else ''
        print(f'{s:>5}x{s:<5} {g:>3}x{g:<3} {b:>13.4f} {o:>10.4f} {b/o:>7.1f}x{flag}')
""")
code("""
BLUE, ORANGE = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e',
                     'ytick.color': '#52514e', 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
req = [(256, 16), (512, 32), (1024, 64)]
labels = [f'{s}² / {g}×{g}' for s, g in req]
x = np.arange(len(req)); w = 0.38
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bb = ax.bar(x - w/2 - 0.01, [baseline[k]['mean'] for k in req], w, color=ORANGE, label='Lab 1 baseline')
ob = ax.bar(x + w/2 + 0.01, [optimized[k]['mean'] for k in req], w, color=BLUE, label='Lab 8 optimized')
ax.set_yscale('log'); ax.set_ylabel('Execution time (s, log scale)'); ax.set_xticks(x, labels)
for rect, k in zip(bb, req): ax.annotate(f"{baseline[k]['mean']:.3f}s", (rect.get_x()+rect.get_width()/2, rect.get_height()), ha='center', va='bottom', fontsize=8, color='#52514e', xytext=(0, 2), textcoords='offset points')
for rect, k in zip(ob, req): ax.annotate(f"{optimized[k]['mean']*1000:.1f}ms", (rect.get_x()+rect.get_width()/2, rect.get_height()), ha='center', va='bottom', fontsize=8, color='#52514e', xytext=(0, 2), textcoords='offset points')
ax.set_title('Execution time: baseline vs optimized', loc='left', fontsize=11); ax.legend(frameon=False)
ax.grid(axis='x', visible=False)
fig.savefig('figures/execution_time.png'); plt.show()
""")
code("""
fig, ax = plt.subplots(figsize=(6.4, 3.2))
sp = [baseline[k]['mean'] / optimized[k]['mean'] for k in req]
bars = ax.bar(labels, sp, 0.55, color=BLUE)
ax.axhline(20, color='#52514e', lw=1, ls='--', label='20× target'); ax.legend(frameon=False, loc='upper left', fontsize=8)
for r, v in zip(bars, sp): ax.annotate(f'{v:.0f}×', (r.get_x()+r.get_width()/2, v), ha='center', va='bottom', fontsize=9, xytext=(0, 2), textcoords='offset points')
ax.set_ylabel('Speedup (baseline / optimized)'); ax.set_title('Speedup factor (required configurations)', loc='left', fontsize=11)
ax.grid(axis='x', visible=False)
fig.savefig('figures/speedup.png'); plt.show()
""")
code("""
fig, ax = plt.subplots(figsize=(7.4, 3.4))
step_names = [n.split(' ', 1)[1].replace(' = final', '') for n, _ in stage_times]
step_vals = [t * 1000 for _, t in stage_times]
bars = ax.barh(step_names[::-1], step_vals[::-1], 0.6, color=[BLUE]*4 + [ORANGE])
ax.set_xscale('log'); ax.set_xlabel('Time at 512² / 32×32 (ms, log scale)')
base_t = step_vals[0]
for r, v in zip(bars, step_vals[::-1]): ax.annotate(f'{v:.1f} ms ({base_t/v:.1f}×)', (v, r.get_y()+r.get_height()/2), va='center', fontsize=8, xytext=(3, 0), textcoords='offset points', color='#52514e')
ax.set_title('Cumulative effect of each optimization', loc='left', fontsize=11); ax.grid(axis='y', visible=False)
ax.set_xlim(right=base_t * 4)
fig.savefig('figures/stages.png'); plt.show()
""")
code("""
GRID_COLORS = {16: '#2a78d6', 32: '#eb6834', 64: '#1baf7a'}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
for ax, data, title in [(axes[0], baseline, 'Lab 1 baseline'), (axes[1], optimized, 'Lab 8 optimized')]:
    for g in GRIDS:
        ys = [data[(s, g)]['mean'] for s in SIZES]
        ax.plot(SIZES, ys, marker='o', ms=6, lw=2, color=GRID_COLORS[g], label=f'{g}×{g} grid')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(SIZES, [f'{s}²' for s in SIZES])
    ax.set_xlabel('Image size (pixels)'); ax.set_title(title, loc='left', fontsize=10); ax.set_xlim(200, 1250)
axes[0].set_ylabel('Time (s, log scale)'); axes[0].legend(frameon=False, fontsize=8)
fig.suptitle('Scaling with image size and grid size', x=0.07, y=1.02, ha='left', fontsize=11)
fig.savefig('figures/scaling.png'); plt.show()
""")
md("""
**Scaling.** The baseline grows almost linearly with pixel count: time is roughly ×3.3 per 4× pixels because k-means is O(pixels × K × attempts). Grid size barely matters for it.
The optimized pipeline is about flat from 256² to 512². There it is dominated by fixed costs: the k-means fit on a constant 8k-pixel sample and the 32k-entry LUT. At 1024² it grows only with the O(pixels) LUT gather and resize.
""")

md("""
## 8. Correctness check

The Lab 1 baseline is **not deterministic**: `cv.kmeans` uses random k-means++ seeding, so two baseline runs on the same image can choose different tiles. I measure three things:

1. **Baseline vs baseline** (different RNG seeds). This is the noise floor.
2. **Optimized vs baseline**, with the full pipeline including fast k-means.
3. **Exactness of the vectorized code**: with quantization disabled on *both* sides, every other stage should reproduce Lab 1 exactly.

Metric: percentage of cells assigned the same tile (pixel-identical cells), plus pixel MSE between the two mosaics.
""")
code("""
corr = []
for s, g in req:
    bl = []
    for seed in range(3):
        cv.setRNGSeed(seed); bl.append(cv.cvtColor(stages.stage0(test_bgr[s], s, g), cv.COLOR_BGR2RGB))
    ours = opt_builders[(s, g)].create_mosaic(test_rgb[s])
    # exactness: Lab 1 pipeline minus k-means vs ours minus k-means
    runner.configure(s, g)
    with contextlib.redirect_stdout(io.StringIO()):
        lab1_nq = cv.cvtColor(mosaic_engine.engine(preprocessing.resize(preprocessing.crop(test_bgr[s]))), cv.COLOR_BGR2RGB)
    ours_nq = MosaicBuilder(tm, (g, g), s, quantize=False).create_mosaic(test_rgb[s])
    corr.append(dict(size=s, grid=g,
        base_vs_base_agree=float(np.mean([cell_agreement(bl[0], b, (g, g)) for b in bl[1:]])),
        base_vs_base_mse=float(np.mean([mse(bl[0], b) for b in bl[1:]])),
        opt_vs_base_agree=float(np.mean([cell_agreement(b, ours, (g, g)) for b in bl])),
        opt_vs_base_mse=float(np.mean([mse(b, ours) for b in bl])),
        exact_agree=cell_agreement(lab1_nq, ours_nq, (g, g)), exact_mse=mse(lab1_nq, ours_nq)))
import pandas as pd
pd.DataFrame(corr).round(2)
""") if False else None
code("""
corr = []
for s, g in req:
    bl = []
    for seed in range(3):
        cv.setRNGSeed(seed); bl.append(cv.cvtColor(stages.stage0(test_bgr[s], s, g), cv.COLOR_BGR2RGB))
    ours = opt_builders[(s, g)].create_mosaic(test_rgb[s])
    runner.configure(s, g)   # exactness check: both pipelines without k-means
    with contextlib.redirect_stdout(io.StringIO()):
        lab1_nq = cv.cvtColor(mosaic_engine.engine(preprocessing.resize(preprocessing.crop(test_bgr[s]))), cv.COLOR_BGR2RGB)
    ours_nq = MosaicBuilder(tm, (g, g), s, quantize=False).create_mosaic(test_rgb[s])
    corr.append(dict(size=s, grid=g,
        base_vs_base_agree=float(np.mean([cell_agreement(bl[0], b, (g, g)) for b in bl[1:]])),
        base_vs_base_mse=float(np.mean([mse(bl[0], b) for b in bl[1:]])),
        opt_vs_base_agree=float(np.mean([cell_agreement(b, ours, (g, g)) for b in bl])),
        opt_vs_base_mse=float(np.mean([mse(b, ours) for b in bl])),
        exact_agree=cell_agreement(lab1_nq, ours_nq, (g, g)), exact_mse=mse(lab1_nq, ours_nq)))
print(f'{"config":<14}{"base↔base %":>12}{"MSE":>8}{"opt↔base %":>12}{"MSE":>8}{"exact %":>9}{"MSE":>6}')
for c in corr:
    print(f'{c["size"]}²/{c["grid"]}×{c["grid"]:<6}{c["base_vs_base_agree"]:>12.1f}{c["base_vs_base_mse"]:>8.1f}'
          f'{c["opt_vs_base_agree"]:>12.1f}{c["opt_vs_base_mse"]:>8.1f}{c["exact_agree"]:>9.1f}{c["exact_mse"]:>6.1f}')
""")
code("""
cv.setRNGSeed(0)
b512 = cv.cvtColor(stages.stage0(test_bgr[512], 512, 32), cv.COLOR_BGR2RGB)
o512 = opt_builders[(512, 32)].create_mosaic(test_rgb[512])
diff = np.abs(b512.astype(int) - o512.astype(int)).sum(-1)
fig, axs = plt.subplots(1, 4, figsize=(12, 3.3))
for a, im, t in zip(axs, [test_rgb[512], b512, o512, diff], ['Input 512²', 'Lab 1 baseline', 'Lab 8 optimized', '|difference| (summed RGB)']):
    a.imshow(im, cmap='magma' if im.ndim == 2 else None); a.set_title(t, fontsize=10); a.axis('off')
fig.savefig('figures/visual_comparison.png'); plt.show()
""")
md("Why is the 'exact' column 99.5–99.9% rather than 100%? Below, for 1024²/64×64, the cell means and LAB values are compared directly. The cells that differ are checked for **exact distance ties** between two tiles.")
code("""
s, g = 1024, 64
runner.configure(s, g)
ca = mosaic_engine.image_grid(preprocessing.resize(preprocessing.crop(test_bgr[s])))          # Lab 1, BGR float64
ours_m = ip.cell_mean_colors(ip.preprocess(test_rgb[s], s), (g, g))                          # ours, RGB
lab_b = cv.cvtColor(np.clip(ca, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB).astype(np.float32)
lab_o = cv.cvtColor(np.clip(ours_m, 0, 255).astype(np.uint8), cv.COLOR_RGB2LAB).astype(np.float32)
print('max |cell mean difference| :', np.abs(ca[..., ::-1] - ours_m).max())
print('max |cell LAB difference|  :', np.abs(lab_b - lab_o).max())
feats = tm.get_features((16, 16))
d = ((lab_o.reshape(-1, 1, 3) - feats[None]) ** 2).sum(-1)
kd = tm.find_best_tiles(lab_o, (16, 16), 'kdtree').ravel()
dmin = d.min(1); ties = (np.isclose(d, dmin[:, None])).sum(1) > 1
print(f'cells whose nearest tile is an exact tie: {ties.sum()} of {len(dmin)} ({100*ties.mean():.2f}%)')
print('k-d tree always returns a tile at the minimum distance:', bool(np.allclose(d[np.arange(len(kd)), kd], dmin)))
""")
md("""
**Result.** With quantization removed, the vectorized grid averaging, LAB conversion, k-d tree matching and pasting reproduce Lab 1 **exactly**: cell means and LAB values are bit-identical, and every cell gets a tile at the minimum distance. The only cells that differ (0–0.5%) are exact ties between two equally close tiles. Lab 1 breaks ties by `os.listdir` order, while we use sorted filenames and the k-d tree. All remaining differences come from the faster k-means, which fits 32 centres on an 8k-pixel sample with one restart instead of on all pixels with 10 restarts.
The optimized-vs-baseline agreement (~85–88%) sits close to the baseline's **own** run-to-run agreement (~90%). The changed cells are near-ties between almost identical solid-colour tiles (560 tiles cover the colour space densely), so the mosaics look essentially the same.
""")

md("## 9. Profiling the optimized code")
code("""
b = opt_builders[(512, 32)]
pr3 = cProfile.Profile(); pr3.enable()
for _ in range(50): b.create_mosaic(test_rgb[512])
pr3.disable()
buf = io.StringIO(); pstats.Stats(pr3, stream=buf).strip_dirs().sort_stats('tottime').print_stats(10); print(buf.getvalue())
""")
code("""
lp = %lprun -r -f ip.quantize_colors -f MosaicBuilder.build b.create_mosaic(test_rgb[512])
lp.print_stats(output_unit=1e-3, stripzeros=True)
""")
code("""
res = b.build(test_rgb[512])
{k: f'{v*1000:.2f} ms' for k, v in res.timings.items()}
""")
md("""
The hot path is now spread over a handful of C-level calls: `cv.kmeans` on the sample, the LUT matmul and argmin, the LUT gather, and `cv.resize`. There is no Python loop over cells or pixels anywhere. The only loop left is the one-time tile load in `TileManager.__init__`, which runs once at start-up.
""")

code("""
out = dict(
    platform=platform.platform(), processor=platform.processor() or platform.machine(), python=platform.python_version(),
    timings=rows, stages=[dict(name=n, seconds=t) for n, t in stage_times], correctness=corr,
    baseline_profile_shares={n: t / tot for n, t in shares.items()}, baseline_profile_total=tot,
    optimized_stage_timings=res.timings)
with open('benchmarks/results.json', 'w') as f: json.dump(out, f, indent=2)
print('saved benchmarks/results.json')
""")

nb["cells"] = [c for c in C if c is not None]
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "profiling_analysis.ipynb")
print("notebook written")
