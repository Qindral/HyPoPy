"""HyPoPy (6 x mean wall distance) versus local thickness: agreement, accuracy, speed, diffusion.

Both methods are evaluated on identical binary pore masks, with the production code:
software/local_thickness.py, and HyPoPy as in pore_table.py = 6 x mean(EDM - 0.5 px) over the pore pixels
(standard edge-corrected wall distance, hypopy_publication/edge_correction.py: scipy's EDM measures to the
centre of the nearest wall pixel, the pore boundary lies half a pixel closer).

  A  shapes      analytic dummy pores (circle, square, tubes, triangle, ring, dumbbell, ...)
  B  sampling    fixed 10 um triangle, rectangle 1:5, cross and dumbbell; pixel size varied from
                 coarse (3 px across) to fine (320 px across), 1/5.5 um per pixel marked
  C  amorphous   random structures (Gaussian random field, Voronoi foam, fibre network,
                 Boolean disks, needles): ratio HyPoPy / local thickness
  D  noise       random pixel flips on an amorphous mask, with and without the legacy cleanup
  E  speed       run time versus image size (synthetic) and on the real SEM masks
  F  diffusion   open 2D obstacle media: steric tracer diffusion D(d)/D(0) from a Laplace
                 solve on the space accessible to a tracer of diameter d (EDM > d/2).
                 Diffusion length scales: d_c (largest tracer that still crosses the image)
                 and d_50 (tracer diameter that halves D). Which static pore size tracks them?
  G  SEM         real images of the newest Porenanalyse_* run (stored thresholds/preprocessing)

Outputs: tests/throughput/outputs/method_benchmark/  (CSV per part, method_benchmark.png)
Run:     .venv\\Scripts\\python.exe tests\\throughput\\method_benchmark.py [parts, e.g. ABC] [RESULT] [SOURCE]
"""
from multiprocessing import Pool
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software"))

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage.draw import disk as draw_disk, line as draw_line, polygon as draw_polygon
from skimage.measure import perimeter_crofton
import local_thickness as lt
from hypopy_publication.edge_correction import wall_distance

OUT = Path(__file__).resolve().parent / "outputs" / "method_benchmark"


# ----------------------------------------------------------------- the two methods
def hypopy(mask):
    """HyPoPy pore diameter in px: 6 x mean edge-corrected wall distance (EDM - 0.5 px)."""
    return 6 * wall_distance(ndi.distance_transform_edt(mask))[mask].mean()


def lt_values(mask):
    """Local-thickness diameters of the pore pixels in px."""
    return lt.local_thickness(mask)[mask].astype(float)


def both(mask):
    edm = ndi.distance_transform_edt(mask)
    thick = lt_values(mask)
    return {"HyPoPy": 6 * wall_distance(edm)[mask].mean(), "LT_mean": thick.mean(), "LT_median": np.median(thick),
            "inscribed_max": 2 * edm.max(), "porosity": mask.mean()}


def timed(function, mask, repeats=1):
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        function(mask)
        best = min(best, time.perf_counter() - start)
    return best


# ----------------------------------------------------------------- A: analytic shapes
def canvas(h, w, margin=4):
    return np.zeros((int(h) + 2 * margin, int(w) + 2 * margin), bool), margin


def shape_masks(s=120):
    """name -> (mask, nominal width in px = diameter of the largest inscribed circle)."""
    shapes = {}
    m, o = canvas(s, s); m[draw_disk((o + s / 2 - .5, o + s / 2 - .5), s / 2, shape=m.shape)] = True
    shapes["Circle"] = (m, s)
    m, o = canvas(s, s); m[o:o + s, o:o + s] = True
    shapes["Square"] = (m, s)
    for aspect in (2, 5, 20):
        m, o = canvas(s, s * aspect); m[o:o + s, o:o + s * aspect] = True
        shapes[f"Rectangle 1:{aspect}"] = (m, s)
    side = s * np.sqrt(3)  # equilateral triangle with inscribed diameter s
    m, o = canvas(1.5 * s, side)
    m[draw_polygon([o, o + 1.5 * s, o + 1.5 * s], [o + side / 2, o, o + side], shape=m.shape)] = True
    shapes["Equilateral triangle"] = (m, s)
    m, o = canvas(s, 3 * s)
    yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]
    m |= ((yy - o - s / 2 + .5) / (s / 2)) ** 2 + ((xx - o - 1.5 * s + .5) / (1.5 * s)) ** 2 <= 1
    shapes["Ellipse 1:3"] = (m, s)
    outer = 5 * s  # ring-shaped channel of width s
    m, o = canvas(outer, outer)
    rr = np.hypot(*np.ogrid[-outer / 2 + .5:outer / 2, -outer / 2 + .5:outer / 2])
    m[o:o + outer, o:o + outer] = (rr <= outer / 2) & (rr >= outer / 2 - s)
    shapes["Ring channel"] = (m, s)
    m, o = canvas(3 * s, 3 * s); m[o + s:o + 2 * s, o:o + 3 * s] = True; m[o:o + 3 * s, o + s:o + 2 * s] = True
    shapes["Cross"] = (m, s * np.sqrt(2))
    neck = s // 5  # two chambers joined by a narrow neck
    m, o = canvas(s, 3 * s)
    for cx in (s / 2, 2.5 * s):
        m[draw_disk((o + s / 2 - .5, o + cx - .5), s / 2, shape=m.shape)] = True
    m[o + s // 2 - neck // 2:o + s // 2 + neck // 2, o + s // 2:o + int(2.5 * s)] = True
    shapes["Dumbbell (neck s/5)"] = (m, s)
    m, o = canvas(s, 4 * s)  # bimodal circles: one of diameter s, nine of s/3 -> equal area
    m[draw_disk((o + s / 2 - .5, o + s / 2 - .5), s / 2, shape=m.shape)] = True
    for k in range(9):
        cy, cx = o + (k % 2) * s / 2 + s / 4, o + 1.3 * s + (k // 2) * s / 2
        m[draw_disk((cy - .5, cx - .5), s / 6, shape=m.shape)] = True
    shapes["Bimodal circles (s, s/3)"] = (m, np.nan)
    m, o = canvas(s, s); m[draw_disk((o + s / 2 - .5, o + s / 2 - .5), s / 2, shape=m.shape)] = True
    m[o + s // 2 - 1:o + s // 2 + 1, o + s // 2 - 1:o + s // 2 + 1] = False
    shapes["Circle with 2-px defect"] = (m, s)
    return shapes


def part_shapes():
    rows = []
    for name, (mask, nominal) in shape_masks().items():
        v = both(mask)
        hydraulic = 4 * mask.sum() / perimeter_crofton(mask, directions=4)
        rows.append({"shape": name, "nominal_px": nominal, "hydraulic_4A/P_px": hydraulic,
                     "HyPoPy_px": v["HyPoPy"], "LT_mean_px": v["LT_mean"],
                     "LT_median_px": v["LT_median"], "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"],
                     "HyPoPy/nominal": v["HyPoPy"] / nominal,
                     "LT/nominal": v["LT_mean"] / nominal})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- B: resolution
DX_RES = 5.5  # px per um, i.e. 1/5.5 um per pixel
SIZES_UM = (1, 2, 5, 10, 20, 50)


def _triangle(x, y, s):
    return np.max([x * np.cos(t) + y * np.sin(t) for t in np.deg2rad((90, 210, 330))], axis=0) <= s / 2


ANALYTIC = {  # name -> (inside(x, y, s), half extent (hx, hy) in units of s, inscribed diameter / s)
    "Circle": (lambda x, y, s: x ** 2 + y ** 2 <= (s / 2) ** 2, (0.5, 0.5), 1),
    "Square": (lambda x, y, s: (abs(x) <= s / 2) & (abs(y) <= s / 2), (0.5, 0.5), 1),
    "Rectangle 1:5": (lambda x, y, s: (abs(x) <= 2.5 * s) & (abs(y) <= s / 2), (2.5, 0.5), 1),
    "Rectangle 1:20": (lambda x, y, s: (abs(x) <= 10 * s) & (abs(y) <= s / 2), (10, 0.5), 1),
    "Equilateral triangle": (_triangle, (0.87, 1.0), 1),
    "Ellipse 1:3": (lambda x, y, s: (x / (1.5 * s)) ** 2 + (y / (s / 2)) ** 2 <= 1, (1.5, 0.5), 1),
    "Ring channel": (lambda x, y, s: (x ** 2 + y ** 2 <= (2.5 * s) ** 2) & (x ** 2 + y ** 2 >= (1.5 * s) ** 2),
                     (2.5, 2.5), 1),
    "Cross": (lambda x, y, s: ((abs(x) <= 1.5 * s) & (abs(y) <= s / 2)) | ((abs(y) <= 1.5 * s) & (abs(x) <= s / 2)),
              (1.5, 1.5), np.sqrt(2)),
    "Dumbbell (neck s/5)": (lambda x, y, s: ((x - s) ** 2 + y ** 2 <= (s / 2) ** 2) | ((x + s) ** 2 + y ** 2 <= (s / 2) ** 2)
                            | ((abs(x) <= s) & (abs(y) <= s / 10)), (1.5, 0.5), 1),
}


def rasterise(inside, extent, s_um, pixel_um, shift):
    hx, hy = extent[0] * s_um + 3 * pixel_um, extent[1] * s_um + 3 * pixel_um
    xs = np.arange(-hx, hx, pixel_um) + shift[0] * pixel_um
    ys = np.arange(-hy, hy, pixel_um) + shift[1] * pixel_um
    return inside(xs[None, :], ys[:, None], s_um)


MPP_SHAPES = ("Equilateral triangle", "Rectangle 1:5", "Cross", "Dumbbell (neck s/5)")
OBJECT_UM = 10.0  # fixed shape parameter s (triangle: inscribed diameter, rectangle: width, cross: arm width, dumbbell: bulb)
PIXELS_ACROSS = (3, 4, 5, 7, 10, 14, 20, 28, 40, 57, 80, 113, 160, 226, 320)  # pixels across s, coarse -> fine


def _mpp_job(job):
    import hypopy_pore_analysis as hpa
    name, mpp, shift = job
    inside, extent, _ = ANALYTIC[name]
    mask = rasterise(inside, extent, OBJECT_UM, mpp, shift)
    legacy = hpa.analyze_binary(mask.astype(np.uint8), 1 / mpp)["pore_diameter_um"] if shift == (0.0, 0.0) else np.nan
    return {"HyPoPy": hypopy(mask) * mpp, "LT": lt_values(mask).mean() * mpp,
            "inscribed_rasterised": 2 * ndi.distance_transform_edt(mask).max() * mpp, "legacy": legacy}


def part_resolution(offsets=8, seed=0):
    """Sampling from coarse to fine: fixed object (s = OBJECT_UM), pixel size varied (um per pixel).

    Only the number of pixels across the pore matters to both methods, so this is the object-size
    series seen from the other side. Each value is the mean of `offsets` sub-pixel positions;
    HyPoPy is checked against Analysis_neu's own dummy-image path (dx_res = 1 / mpp).
    """
    rng = np.random.default_rng(seed)
    keys = [(name, n) for name in MPP_SHAPES for n in PIXELS_ACROSS]
    jobs = [(name, OBJECT_UM / n, (0.0, 0.0) if k == 0 else tuple(rng.uniform(-.5, .5, 2)))
            for name, n in keys for k in range(offsets)]
    with Pool(min(12, os.cpu_count() or 1)) as pool:
        results = pool.map(_mpp_job, jobs, chunksize=1)
    rows = []
    for i, (name, n) in enumerate(keys):
        frame = pd.DataFrame(results[i * offsets:(i + 1) * offsets])
        legacy = frame.pop("legacy").iloc[0]
        assert abs(legacy - frame.HyPoPy.iloc[0]) < 1e-3 * OBJECT_UM, (name, n, legacy, frame.HyPoPy.iloc[0])
        nominal = OBJECT_UM * ANALYTIC[name][2]
        record = {"shape": name, "um_per_px": OBJECT_UM / n, "pixels_across_s": n, "nominal_um": nominal}
        for key in frame:
            record[f"{key}_um"] = frame[key].mean()
            record[f"{key}_SD_um"] = frame[key].std(ddof=1)
            record[f"{key}/nominal"] = frame[key].mean() / nominal
        rows.append(record)
    return pd.DataFrame(rows)


def draw_mpp(ax, table):
    """Measured / nominal width versus pixel size, coarse (left) to fine (right); marker = the shape."""
    from matplotlib.lines import Line2D
    for name in MPP_SHAPES:
        part = table[table["shape"] == name]
        marker = shape_marker(name)
        for key, color in (("HyPoPy", "black"), ("LT", "tab:blue")):
            ax.plot(part.um_per_px, part[f"{key}/nominal"], "-", color=color, lw=0.9, alpha=0.5)
            ax.plot(part.um_per_px, part[f"{key}/nominal"], ls="", color=color, marker=marker, ms=9,
                    mew=0.4, mec="white")
    ax.axhline(1, color="0.5", ls="--", lw=1)
    ax.set_ylim(0.75, 1.75)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ticks = [5, 2, 1, 0.5, 0.2, 0.1, 0.05]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xticks([], minor=True)
    top = ax.secondary_xaxis("top", functions=(lambda m: OBJECT_UM / np.maximum(m, 1e-9),
                                                   lambda p: OBJECT_UM / np.maximum(p, 1e-9)))
    top.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    top.set_xticks([], minor=True)
    top.tick_params(labelsize=7)
    top.set_xlabel("pixels across the object", fontsize=8)
    methods = [Line2D([], [], color=c, lw=2, label=l) for c, l in (("black", "HyPoPy"), ("tab:blue", "Local thickness"))]
    shapes = [Line2D([], [], ls="", marker=shape_marker(n), ms=8, color="0.35", label=n) for n in MPP_SHAPES]
    ax.legend(handles=methods + shapes, fontsize=6.5, ncol=3, loc="upper center", frameon=False,
              handletextpad=0.3, columnspacing=0.9, handlelength=1.5)


def object_size_series(offsets=8, seed=0):
    """Dummy shapes of known physical size (1 ... 50 um) rasterised at 1/DX_RES um per pixel.

    Same pixel size throughout, so a larger object also spans more pixels. Nominal width = diameter
    of the largest inscribed circle of the ideal shape; each value is the mean of `offsets` sub-pixel
    positions. HyPoPy is checked against Analysis_neu's own dummy-image path.
    """
    import hypopy_pore_analysis as hpa
    pixel_um = 1 / DX_RES
    rng = np.random.default_rng(seed)
    rows = []
    for name, (inside, extent, inscribed) in ANALYTIC.items():
        for size in SIZES_UM:
            per_offset = []
            for k in range(offsets):
                shift = (0.0, 0.0) if k == 0 else rng.uniform(-.5, .5, 2)
                mask = rasterise(inside, extent, size, pixel_um, shift)
                v = {"HyPoPy": hypopy(mask) * pixel_um, "LT": lt_values(mask).mean() * pixel_um}
                if k == 0:
                    legacy = hpa.analyze_binary(mask.astype(np.uint8), DX_RES)["pore_diameter_um"]
                    assert abs(legacy - v["HyPoPy"]) < 1e-3, (name, size, legacy, v["HyPoPy"])
                v["inscribed_rasterised"] = 2 * ndi.distance_transform_edt(mask).max() * pixel_um
                per_offset.append(v)
            frame = pd.DataFrame(per_offset)
            nominal = size * inscribed
            record = {"shape": name, "nominal_um": nominal, "nominal_px": nominal * DX_RES,
                      "Analysis_neu_um_centred": legacy}
            for key in frame:
                record[f"{key}_um"] = frame[key].mean()
                record[f"{key}_SD_um"] = frame[key].std(ddof=1)
                record[f"{key}/nominal"] = frame[key].mean() / nominal
            rows.append(record)
        print(f"  {name}", flush=True)
    return pd.DataFrame(rows)


def draw_resolution(axes, table):
    """One small panel per dummy shape: measured / nominal width versus object size (um, top axis px)."""
    for ax, name in zip(axes.flat, ANALYTIC):
        part = table[table["shape"] == name]
        for key, label, color in (("HyPoPy", "HyPoPy", "black"), ("LT", "Local thickness", "tab:blue")):
            ax.errorbar(part.nominal_um, part[f"{key}/nominal"], yerr=part[f"{key}_SD_um"] / part.nominal_um,
                        fmt="o-", color=color, ms=3.5, capsize=2, label=label)
        ax.axhline(1, color="0.5", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 90)
        ax.set_xticks(SIZES_UM, [f"{s:g}" for s in SIZES_UM])
        ax.set_xticks([], minor=True)
        ax.set_title(name, fontsize=9)
        top = ax.secondary_xaxis("top", functions=(lambda u: u * DX_RES, lambda p: p / DX_RES))
        top.set_xticks([5.5, 11, 27.5, 55, 110, 275], ["5.5", "11", "27.5", "55", "110", "275 px"])
        top.set_xticks([], minor=True)
        top.tick_params(labelsize=6)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7)


def shape_marker(name, pixel=0.01):
    """Matplotlib marker whose outline is the dummy shape itself (holes kept, e.g. the ring channel)."""
    from matplotlib.path import Path as MplPath
    from skimage.measure import find_contours
    inside, extent, _ = ANALYTIC[name]
    contours = find_contours(np.pad(rasterise(inside, extent, 1.0, pixel, (0, 0)), 1).astype(float), 0.5)
    vertices, codes = [], []
    for c in contours:
        vertices += [(x, -y) for y, x in c] + [(0, 0)]
        codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(c) - 1) + [MplPath.CLOSEPOLY]
    vertices = np.array(vertices, float)
    real = np.array(codes) != MplPath.CLOSEPOLY
    vertices -= (vertices[real].min(0) + vertices[real].max(0)) / 2
    return MplPath(vertices, codes)


def draw_resolution_overview(ax, table):
    """All dummy shapes in one panel: measured / nominal width versus object size, marker = the shape."""
    from matplotlib.lines import Line2D
    for name in ANALYTIC:
        part = table[table["shape"] == name]
        marker = shape_marker(name)
        for key, color in (("HyPoPy", "black"), ("LT", "tab:blue")):
            ax.plot(part.nominal_um, part[f"{key}/nominal"], "-", color=color, lw=0.8, alpha=0.4)
            ax.plot(part.nominal_um, part[f"{key}/nominal"], ls="", color=color, marker=marker, ms=9,
                    mew=0.4, mec="white")
    ax.axhline(1, color="0.5", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 100)
    ax.set_ylim(0.75, 1.85)
    ax.set_xticks(SIZES_UM, [f"{s:g}" for s in SIZES_UM])
    ax.set_xticks([], minor=True)
    top = ax.secondary_xaxis("top", functions=(lambda u: u * DX_RES, lambda p: p / DX_RES))
    top.set_xticks([5.5, 11, 27.5, 55, 110, 275], ["5.5", "11", "27.5", "55", "110", "275"])
    top.set_xticks([], minor=True)
    top.tick_params(labelsize=7)
    top.set_xlabel("pixels across", fontsize=8)
    methods = [Line2D([], [], color=c, lw=2, label=l) for c, l in (("black", "HyPoPy"), ("tab:blue", "Local thickness"))]
    shapes = [Line2D([], [], ls="", marker=shape_marker(n), ms=8, color="0.35", label=n) for n in ANALYTIC]
    ax.legend(handles=methods + shapes, fontsize=6.5, ncol=3, loc="upper center", frameon=False,
              handletextpad=0.3, columnspacing=0.9, handlelength=1.5)


# ----------------------------------------------------------------- structure generators (pore = True)
def grf(n, rng, corr, porosity):
    field = ndi.gaussian_filter(rng.standard_normal((n, n)), corr, mode="wrap")
    return field < np.quantile(field, porosity)


def boolean_disks(n, rng, radius, solid, spread=0.0, cluster=0):
    """Overlapping disks. spread: lognormal sigma of the radii; cluster: disks per cluster (0 = Poisson)."""
    count = int(-np.log(1 - solid) * n * n / (np.pi * radius ** 2 * np.exp(2 * spread ** 2)))
    if cluster:
        parents = rng.uniform(0, n, (max(1, count // cluster), 2))
        centres = (parents[rng.integers(0, len(parents), count)] + rng.normal(0, 2.5 * radius, (count, 2))) % n
    else:
        centres = rng.uniform(0, n, (count, 2))
    radii = radius * rng.lognormal(0, spread, count) if spread else np.full(count, radius)
    solid_mask = np.zeros((n, n), bool)
    for (cy, cx), r in zip(centres, radii):
        solid_mask[draw_disk((cy, cx), r, shape=solid_mask.shape)] = True
    return ~solid_mask


def sticks(n, rng, count, length, half_width):
    """Straight fibres of finite length (length >= 2n: lines through the whole image)."""
    core = np.zeros((n, n), bool)
    centres, angles = rng.uniform(0, n, (count, 2)), rng.uniform(0, np.pi, count)
    for (cy, cx), a in zip(centres, angles):
        dy, dx = np.sin(a) * length / 2, np.cos(a) * length / 2
        rr, cc = draw_line(int(cy - dy), int(cx - dx), int(cy + dy), int(cx + dx))
        keep = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        core[rr[keep], cc[keep]] = True
    return ndi.distance_transform_edt(~core) > half_width


def voronoi_foam(n, rng, cells, half_width):
    seeds = rng.uniform(0, n, (cells, 2))
    grid = np.indices((n, n)).reshape(2, -1).T
    labels = cKDTree(seeds).query(grid)[1].reshape(n, n)
    wall = np.zeros((n, n), bool)
    wall[:-1] |= labels[:-1] != labels[1:]
    wall[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return ndi.distance_transform_edt(~wall) > half_width


AMORPHOUS = {  # family -> (generator, parameter sets); closed-cell and open structures
    "Random field, network": (grf, [dict(corr=c, porosity=p) for c in (4, 8) for p in (0.3, 0.4, 0.5)]),
    "Random field, open": (grf, [dict(corr=c, porosity=p) for c in (4, 8) for p in (0.65, 0.8)]),
    "Voronoi foam": (voronoi_foam, [dict(cells=c, half_width=1.5) for c in (150, 400, 1000)]),
    "Fibre network (lines)": (sticks, [dict(count=c, length=2000, half_width=1.5) for c in (40, 80, 160)]),
    "Needles (finite)": (sticks, [dict(count=c, length=60, half_width=1.5) for c in (200, 400)]),
    "Disks, random": (boolean_disks, [dict(radius=6, solid=s) for s in (0.2, 0.4, 0.6)]),
    "Disks, polydisperse": (boolean_disks, [dict(radius=6, solid=s, spread=0.5) for s in (0.2, 0.4)]),
    "Disks, clustered": (boolean_disks, [dict(radius=5, solid=s, cluster=12) for s in (0.2, 0.4)]),
}


def part_amorphous(n=512, seeds=3):
    rows = []
    for family, (generator, parameter_sets) in AMORPHOUS.items():
        for params in parameter_sets:
            for seed in range(seeds):
                mask = generator(n, np.random.default_rng(seed), **params)
                v = both(mask)
                rows.append({"family": family, "Parameter": str(params), "Seed": seed, **v,
                             "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"]})
        print(f"  {family}", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- D: noise
def part_noise(n=512, levels=(0, 0.001, 0.003, 0.01, 0.03), seeds=3):
    from Analysis_neu import _cleanup_binary
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        clean = grf(n, rng, 8, 0.4)
        reference = both(clean)
        for level in levels:
            noisy = clean ^ (rng.random(clean.shape) < level)
            for label, mask in (("without cleanup", noisy), ("with cleanup", _cleanup_binary(noisy.astype(np.uint8)).astype(bool))):
                v = both(mask)
                rows.append({"Seed": seed, "pixel_flips_%": 100 * level, "mask": label,
                             "HyPoPy_deviation_%": 100 * (v["HyPoPy"] / reference["HyPoPy"] - 1),
                             "LT_deviation_%": 100 * (v["LT_mean"] / reference["LT_mean"] - 1)})
    return pd.DataFrame(rows).groupby(["mask", "pixel_flips_%"], as_index=False).mean().drop(columns="Seed")


# ----------------------------------------------------------------- E: speed
def part_speed(sizes=(256, 512, 1024, 2048), corrs=(4, 16)):
    rows = []
    for corr in corrs:
        for n in sizes:
            mask = grf(n, np.random.default_rng(0), corr, 0.4)
            t_h, t_l = timed(hypopy, mask, 3), timed(lt.local_thickness, mask, 1 if n > 1024 else 2)
            rows.append({"edge_px": n, "correlation_length_px": corr, "Megapixel": n * n / 1e6,
                         "LT_mean_px": lt_values(mask).mean() if n <= 1024 else np.nan,
                         "HyPoPy_s": t_h, "LT_s": t_l, "factor": t_l / t_h})
            print(f"  {n:5d} px, corr {corr:2d}: HyPoPy {t_h * 1e3:7.1f} ms   LT {t_l:6.2f} s   x{t_l / t_h:5.0f}", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- F: diffusion
def spanning(accessible):
    """Part of the accessible region that connects the left and the right image edge."""
    labels, _ = ndi.label(accessible)
    common = np.intersect1d(labels[:, 0], labels[:, -1])
    return np.isin(labels, common[common > 0])


def conductance(accessible):
    """Effective conductivity (free field = 1) for a concentration drop from left to right."""
    cluster = spanning(accessible)
    if not cluster.any():
        return 0.0
    h, w = cluster.shape
    index = np.full(cluster.shape, -1)
    index[cluster] = np.arange(cluster.sum())
    pairs = np.concatenate([
        np.stack([index[:, :-1][cluster[:, :-1] & cluster[:, 1:]], index[:, 1:][cluster[:, :-1] & cluster[:, 1:]]]),
        np.stack([index[:-1][cluster[:-1] & cluster[1:]], index[1:][cluster[:-1] & cluster[1:]]])], axis=1)
    count = int(cluster.sum())
    adjacency = sparse.coo_matrix((np.ones(pairs.shape[1]), (pairs[0], pairs[1])), shape=(count, count)).tocsr()
    adjacency = adjacency + adjacency.T
    laplace = (sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency).tocsr()
    column = np.nonzero(cluster)[1]
    fixed, free = (column == 0) | (column == w - 1), (column > 0) & (column < w - 1)
    value = np.where(column == 0, 1.0, 0.0)
    solution = value.copy()
    solution[free] = spsolve(laplace[free][:, free].tocsc(), -laplace[free][:, fixed] @ value[fixed])
    conc = np.zeros(cluster.shape); conc[cluster] = solution
    link = cluster[:, 0] & cluster[:, 1]
    return float((conc[:, 0] - conc[:, 1])[link].sum() * (w - 1) / h)


OPEN_MEDIA = {  # pore space percolates in 2D
    "Disks, random": (boolean_disks, [dict(radius=r, solid=s) for r, s in ((5, 0.15), (5, 0.3), (9, 0.3))]),
    "Disks, polydisperse": (boolean_disks, [dict(radius=5, solid=s, spread=0.5) for s in (0.15, 0.3)]),
    "Disks, clustered": (boolean_disks, [dict(radius=4, solid=s, cluster=c) for s, c in ((0.15, 12), (0.3, 12), (0.3, 40))]),
    "Needles (finite)": (sticks, [dict(count=c, length=l, half_width=1.5) for c, l in ((350, 40), (150, 80), (250, 80))]),
    "Random field, open": (grf, [dict(corr=c, porosity=p) for c, p in ((5, 0.7), (5, 0.85), (10, 0.75))]),
}
FRACTIONS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97)


def diffusion_case(args):
    family, params, seed, n = args
    mask = OPEN_MEDIA[family][0](n, np.random.default_rng(1000 + seed), **params)
    edm = ndi.distance_transform_edt(mask)
    low, high = 0.0, float(edm.max())
    for _ in range(18):  # critical radius: largest tracer that still crosses the image
        mid = (low + high) / 2
        low, high = (mid, high) if spanning(edm > mid).any() else (low, mid)
    d_c = 2 * low
    curve = []
    for f in FRACTIONS:
        accessible = edm > f * d_c / 2 if f else mask
        curve.append(conductance(accessible) / accessible.mean())  # D/D0 as from the MSD of all tracers
    curve = np.array(curve)
    relative = curve / curve[0] if curve[0] > 0 else curve * np.nan
    below = np.nonzero(relative < 0.5)[0]
    if d_c > 0 and below.size:
        i = below[0]
        f50 = np.interp(0.5, [relative[i], relative[i - 1]], [FRACTIONS[i], FRACTIONS[i - 1]])
    else:
        f50 = np.nan
    thick = lt_values(mask)
    record = {"family": family, "Parameter": str(params), "Seed": seed, "porosity": mask.mean(),
              "HyPoPy": 6 * wall_distance(edm)[mask].mean(), "LT_mean": thick.mean(), "LT_median": np.median(thick),
              "inscribed_max": 2 * edm.max(), "d_c": d_c, "d_50": f50 * d_c, "D0_rel": curve[0]}
    record.update({f"D_rel_{f}": r for f, r in zip(FRACTIONS, relative)})
    return record


def part_diffusion(n=512, seeds=4):
    jobs = [(family, params, seed, n) for family, (_, sets) in OPEN_MEDIA.items() for params in sets for seed in range(seeds)]
    with Pool(min(12, os.cpu_count() or 1)) as pool:
        rows = []
        for record in pool.imap_unordered(diffusion_case, jobs):
            rows.append(record)
            print(f"  {len(rows)}/{len(jobs)} {record['family']}", flush=True)
    return pd.DataFrame(rows).sort_values(["family", "Parameter", "Seed"]).reset_index(drop=True)


METRICS = {"HyPoPy": "HyPoPy", "LT_mean": "Local thickness (mean)",
           "LT_median": "Local thickness (median)", "inscribed_max": "Largest inscribed circle (2 x max EDM)"}


def diffusion_summary(table):
    """How constant is metric / diffusion length across structures? Scatter of the log ratio (as %)."""
    rows = []
    for target in ("d_c", "d_50"):
        for key, name in METRICS.items():
            ratio = np.log((table[key] / table[target]).replace([np.inf, 0], np.nan).dropna())
            between = np.log(table.groupby("family").apply(lambda g: (g[key] / g[target]).median(), include_groups=False))
            rows.append({"target": target, "metric": name, "median_ratio": float(np.exp(ratio.median())),
                         "scatter_%": 100 * float(ratio.std()), "scatter_between_families_%": 100 * float(between.std()),
                         "Spearman": float(table[key].corr(table[target], method="spearman"))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- G: real SEM masks
def part_sem(result, source):
    from batch_unthresholded import prepare_processed, pore_mask, PORES_BRIGHT
    from hypopy_publication.calibration import read_calibration
    table = pd.read_csv(Path(result) / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    if "QC" in table:
        table = table[table.QC.fillna("ok") == "ok"]
    rows = []
    for _, row in table.sort_values("Bild").iterrows():
        path = Path(source) / row.Bild
        if not path.exists():
            continue
        image = prepare_processed(path, row)
        (px_um, _), _ = read_calibration(path)
        bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
        for label, threshold in (("loose", row.low), ("restrictive", row.high)):
            mask = pore_mask(image, threshold, bright)
            if not mask.any():
                continue
            t_h, t_l = timed(hypopy, mask, 3), timed(lt.local_thickness, mask)
            v = both(mask)
            rows.append({"image": row.Bild, "group": row.Gruppe, "threshold": label, "pixels": mask.size,
                         "pixel_size_nm": px_um * 1000, "porosity": v["porosity"], "HyPoPy_px": v["HyPoPy"],
                         "LT_px": v["LT_mean"], "HyPoPy_nm": v["HyPoPy"] * px_um * 1000, "LT_nm": v["LT_mean"] * px_um * 1000,
                         "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"],
                         "HyPoPy_s": t_h, "LT_s": t_l, "factor": t_l / t_h})
        print(f"  {row.Bild}: HyPoPy/LT {rows[-1]['HyPoPy/LT']:.2f}, LT {rows[-1]['LT_s']:.1f} s, x{rows[-1]['factor']:.0f}", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figure
def figure(tables):
    import matplotlib.pyplot as plt
    colors = {"HyPoPy": "black", "LT_mean": "tab:blue", "LT_median": "tab:cyan", "inscribed_max": "tab:red"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), layout="constrained")
    ax = axes[0, 0]
    if "A" in tables:
        t = tables["A"].dropna(subset=["nominal_px"])
        y = np.arange(len(t))
        ax.barh(y - .2, t["HyPoPy/nominal"], .4, color="black", label="HyPoPy")
        ax.barh(y + .2, t["LT/nominal"], .4, color="tab:blue", label="Local thickness")
        ax.axvline(1, color="0.5", ls="--", lw=1)
        ax.set_yticks(y, t["shape"]); ax.invert_yaxis(); ax.legend(fontsize=8)
        ax.set_xlabel("measured / diameter of largest inscribed circle"); ax.set_title("A  Dummy shapes")
    ax = axes[0, 1]
    if "B" in tables:
        draw_mpp(ax, tables["B"])
        ax.set_xlabel(f"pixel size [a.u. per pixel], object = {OBJECT_UM:g} a.u.   (coarse → fine)")
        ax.set_ylabel("measured / true value")
        ax.set_title("B  Sampling: pixel size", fontsize=11)
    ax = axes[0, 2]
    if "C" in tables:
        t = tables["C"]
        families = list(dict.fromkeys(t.family))
        for i, family in enumerate(families):
            part = t[t.family == family]
            jitter = np.full(len(part), i) + np.linspace(-.25, .25, len(part))
            ax.plot(part["HyPoPy/LT"], jitter, "o", ms=4, color="black", alpha=.6, label="synthetic" if i == 0 else None)
        if "G" in tables:
            g = tables["G"]
            jitter = np.full(len(g), len(families)) + np.linspace(-.3, .3, len(g))
            ax.plot(g["HyPoPy/LT"], jitter, "o", ms=4, color="tab:orange", alpha=.7)
            families = families + ["real SEM masks"]
        ax.axvline(1, color="0.5", ls="--", lw=1)
        ax.set_yticks(range(len(families)), families); ax.invert_yaxis()
        ax.legend(fontsize=8); ax.set_xlabel("HyPoPy / local thickness (mean)"); ax.set_title("C  Amorphous structures")
    ax = axes[1, 0]
    if "E" in tables:
        t = tables["E"]
        for corr, style in zip(sorted(t.correlation_length_px.unique()), ("o-", "s--")):
            part = t[t.correlation_length_px == corr]
            ax.loglog(part.Megapixel, part.HyPoPy_s, style, color="black", label=f"HyPoPy, structure {corr} px")
            ax.loglog(part.Megapixel, part.LT_s, style, color="tab:blue", label=f"Local thickness, structure {corr} px")
        if "G" in tables:
            g = tables["G"]
            ax.loglog(g.pixels / 1e6, g.HyPoPy_s, ".", color="0.4", label="HyPoPy, SEM")
            ax.loglog(g.pixels / 1e6, g.LT_s, ".", color="tab:orange", label="Local thickness, SEM")
        ax.legend(fontsize=7); ax.set_xlabel("image size [megapixels]"); ax.set_ylabel("run time [s]"); ax.set_title("E  Speed")
    if "F" in tables:
        t = tables["F"]
        markers = dict(zip(dict.fromkeys(t.family), "osD^v"))
        for ax, target, title in ((axes[1, 1], "d_c", "F  Critical tracer diameter d_c"),
                                  (axes[1, 2], "d_50", "F  Tracer diameter at D = D(0)/2")):
            for key in ("HyPoPy", "LT_mean", "inscribed_max"):
                for family, marker in markers.items():
                    part = t[t.family == family]
                    ax.loglog(part[target], part[key], marker, ms=4, color=colors[key], alpha=.6,
                              label=METRICS[key] if family == next(iter(markers)) else None)
            span = [t[target].min() * .8, t[target].max() * 1.2]
            ax.loglog(span, span, color="0.5", ls="--", lw=1)
            ax.set_xlabel(f"{target} from diffusion calculation [px]"); ax.set_ylabel("static pore size [px]")
            ax.set_title(title); ax.legend(fontsize=7)
    fig.savefig(OUT / "method_benchmark.png", dpi=150)


def main(parts="ABCDEFG", result=None, source=None):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
    runners = {"A": part_shapes, "B": part_resolution, "C": part_amorphous, "D": part_noise, "E": part_speed,
               "F": part_diffusion}
    tables = {}
    for part in "ABCDEFG":
        csv = OUT / f"part_{part}.csv"
        if part not in parts:
            if csv.exists():
                tables[part] = pd.read_csv(csv)
            continue
        print(f"=== {part} ===", flush=True)
        if part == "G":
            from batch_unthresholded import latest_result
            from manual_thresholds import resolve_source
            tables[part] = part_sem(result or latest_result(), resolve_source(source))
        else:
            tables[part] = runners[part]()
        tables[part].to_csv(csv, index=False, encoding="utf-8-sig")
    if "A" in tables:
        print("\nA  Dummy shapes\n", tables["A"].round(3).to_string(index=False))
    if "B" in tables:
        print("\nB  Sampling (pixel size) of a fixed object\n", tables["B"][["shape", "um_per_px", "pixels_across_s",
              "nominal_um", "HyPoPy_um", "LT_um", "HyPoPy/nominal", "LT/nominal"]].round(3).to_string(index=False))
    if "C" in tables:
        print("\nC  Amorphous: HyPoPy / LT\n", tables["C"].groupby("family", sort=False)["HyPoPy/LT"].agg(["mean", "min", "max"]).round(3).to_string())
    if "D" in tables:
        print("\nD  Noise\n", tables["D"].round(2).to_string(index=False))
    if "E" in tables:
        print("\nE  Speed\n", tables["E"].round(4).to_string(index=False))
    if "F" in tables:
        summary = diffusion_summary(tables["F"])
        summary.to_csv(OUT / "part_F_summary.csv", index=False, encoding="utf-8-sig")
        print("\nF  Diffusion\n", summary.round(3).to_string(index=False))
        ratios = tables["F"].assign(**{f"{k}/{t}": tables["F"][k] / tables["F"][t] for t in ("d_c", "d_50") for k in ("HyPoPy", "LT_mean")})
        print(ratios.groupby("family", sort=False)[[c for c in ratios if "/" in c]].median().round(2).to_string())
    if "G" in tables:
        g = tables["G"]
        print(f"\nG  SEM ({g.image.nunique()} images, {len(g)} masks)")
        print(g[["HyPoPy/LT", "HyPoPy_s", "LT_s", "factor", "HyPoPy_px", "LT_px"]].describe().loc[["mean", "50%", "min", "max"]].round(3).to_string())
        print(f"Total: HyPoPy {g.HyPoPy_s.sum():.2f} s, LT {g.LT_s.sum():.1f} s -> factor {g.LT_s.sum() / g.HyPoPy_s.sum():.0f}")
    figure(tables)
    print("Exported:", OUT)


if __name__ == "__main__":
    main(*sys.argv[1:4])
