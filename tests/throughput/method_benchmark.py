"""HyPoPy (6 x mean EDM) versus local thickness: agreement, accuracy, speed, diffusion.

Both methods are evaluated on identical binary pore masks, with the production code
(software/local_thickness.py; HyPoPy value as in pore_table.py: 6 x mean EDM of the pore pixels).
HyPoPy_korr is the edge-pixel corrected variant, 6 x mean(EDM - 0.5 px): scipy's EDM measures to the
centre of the nearest wall pixel, the wall itself lies half a pixel closer (= HyPoPy - 3 px).

  A  shapes      analytic dummy pores (circle, square, tubes, triangle, ring, dumbbell, ...)
  B  resolution  circle of known diameter, 3 ... 200 px: discretisation error of both methods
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

OUT = Path(__file__).resolve().parent / "outputs" / "method_benchmark"


# ----------------------------------------------------------------- the two methods
def hypopy(mask):
    """HyPoPy pore diameter in px: 6 x mean distance-to-wall of the pore pixels."""
    return 6 * ndi.distance_transform_edt(mask)[mask].mean()


def lt_values(mask):
    """Local-thickness diameters of the pore pixels in px."""
    return lt.local_thickness(mask)[mask].astype(float)


def both(mask):
    edm = ndi.distance_transform_edt(mask)
    thick = lt_values(mask)
    return {"HyPoPy": 6 * edm[mask].mean(), "HyPoPy_korr": 6 * (edm[mask] - 0.5).mean(), "LT_mean": thick.mean(), "LT_median": np.median(thick),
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
    shapes["Kreis"] = (m, s)
    m, o = canvas(s, s); m[o:o + s, o:o + s] = True
    shapes["Quadrat"] = (m, s)
    for aspect in (2, 5, 20):
        m, o = canvas(s, s * aspect); m[o:o + s, o:o + s * aspect] = True
        shapes[f"Rechteck 1:{aspect}"] = (m, s)
    side = s * np.sqrt(3)  # equilateral triangle with inscribed diameter s
    m, o = canvas(1.5 * s, side)
    m[draw_polygon([o, o + 1.5 * s, o + 1.5 * s], [o + side / 2, o, o + side], shape=m.shape)] = True
    shapes["Dreieck (gleichseitig)"] = (m, s)
    m, o = canvas(s, 3 * s)
    yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]
    m |= ((yy - o - s / 2 + .5) / (s / 2)) ** 2 + ((xx - o - 1.5 * s + .5) / (1.5 * s)) ** 2 <= 1
    shapes["Ellipse 1:3"] = (m, s)
    outer = 5 * s  # ring-shaped channel of width s
    m, o = canvas(outer, outer)
    rr = np.hypot(*np.ogrid[-outer / 2 + .5:outer / 2, -outer / 2 + .5:outer / 2])
    m[o:o + outer, o:o + outer] = (rr <= outer / 2) & (rr >= outer / 2 - s)
    shapes["Ringkanal"] = (m, s)
    m, o = canvas(3 * s, 3 * s); m[o + s:o + 2 * s, o:o + 3 * s] = True; m[o:o + 3 * s, o + s:o + 2 * s] = True
    shapes["Kreuz"] = (m, s * np.sqrt(2))
    neck = s // 5  # two chambers joined by a narrow neck
    m, o = canvas(s, 3 * s)
    for cx in (s / 2, 2.5 * s):
        m[draw_disk((o + s / 2 - .5, o + cx - .5), s / 2, shape=m.shape)] = True
    m[o + s // 2 - neck // 2:o + s // 2 + neck // 2, o + s // 2:o + int(2.5 * s)] = True
    shapes["Hantel (Hals s/5)"] = (m, s)
    m, o = canvas(s, 4 * s)  # bimodal circles: one of diameter s, nine of s/3 -> equal area
    m[draw_disk((o + s / 2 - .5, o + s / 2 - .5), s / 2, shape=m.shape)] = True
    for k in range(9):
        cy, cx = o + (k % 2) * s / 2 + s / 4, o + 1.3 * s + (k // 2) * s / 2
        m[draw_disk((cy - .5, cx - .5), s / 6, shape=m.shape)] = True
    shapes["Kreise bimodal (s, s/3)"] = (m, np.nan)
    m, o = canvas(s, s); m[draw_disk((o + s / 2 - .5, o + s / 2 - .5), s / 2, shape=m.shape)] = True
    m[o + s // 2 - 1:o + s // 2 + 1, o + s // 2 - 1:o + s // 2 + 1] = False
    shapes["Kreis mit 2-px-Störung"] = (m, s)
    return shapes


def part_shapes():
    rows = []
    for name, (mask, nominal) in shape_masks().items():
        v = both(mask)
        hydraulic = 4 * mask.sum() / perimeter_crofton(mask, directions=4)
        rows.append({"Form": name, "Nennweite_px": nominal, "hydraulisch_4A/P_px": hydraulic,
                     "HyPoPy_px": v["HyPoPy"], "HyPoPy_korr_px": v["HyPoPy_korr"], "LT_Mittel_px": v["LT_mean"],
                     "LT_Median_px": v["LT_median"], "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"],
                     "HyPoPy_korr/LT": v["HyPoPy_korr"] / v["LT_mean"], "HyPoPy/Nennweite": v["HyPoPy"] / nominal,
                     "HyPoPy_korr/Nennweite": v["HyPoPy_korr"] / nominal,
                     "LT/Nennweite": v["LT_mean"] / nominal})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- B: resolution
def part_resolution(diameters=(3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 150, 200), offsets=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in diameters:
        hp, th = [], []
        for _ in range(offsets):
            size = int(d) + 8
            cy, cx = size / 2 + rng.uniform(-.5, .5, 2)
            yy, xx = np.ogrid[:size, :size]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= (d / 2) ** 2
            hp.append(hypopy(mask)); th.append(lt_values(mask).mean())
        rows.append({"Durchmesser_px": d, "HyPoPy_px": np.mean(hp), "LT_px": np.mean(th),
                     "HyPoPy_Fehler_%": 100 * (np.mean(hp) / d - 1),
                     "HyPoPy_korr_Fehler_%": 100 * ((np.mean(hp) - 3) / d - 1), "HyPoPy_korr_Fehler_px": np.mean(hp) - 3 - d,
                     "LT_Fehler_%": 100 * (np.mean(th) / d - 1),
                     "HyPoPy_Fehler_px": np.mean(hp) - d, "LT_Fehler_px": np.mean(th) - d})
    return pd.DataFrame(rows)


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
    "Zufallsfeld, Netzwerk": (grf, [dict(corr=c, porosity=p) for c in (4, 8) for p in (0.3, 0.4, 0.5)]),
    "Zufallsfeld, offen": (grf, [dict(corr=c, porosity=p) for c in (4, 8) for p in (0.65, 0.8)]),
    "Voronoi-Schaum": (voronoi_foam, [dict(cells=c, half_width=1.5) for c in (150, 400, 1000)]),
    "Fasernetz (Linien)": (sticks, [dict(count=c, length=2000, half_width=1.5) for c in (40, 80, 160)]),
    "Nadeln (endlich)": (sticks, [dict(count=c, length=60, half_width=1.5) for c in (200, 400)]),
    "Scheiben, zufällig": (boolean_disks, [dict(radius=6, solid=s) for s in (0.2, 0.4, 0.6)]),
    "Scheiben, polydispers": (boolean_disks, [dict(radius=6, solid=s, spread=0.5) for s in (0.2, 0.4)]),
    "Scheiben, geclustert": (boolean_disks, [dict(radius=5, solid=s, cluster=12) for s in (0.2, 0.4)]),
}


def part_amorphous(n=512, seeds=3):
    rows = []
    for family, (generator, parameter_sets) in AMORPHOUS.items():
        for params in parameter_sets:
            for seed in range(seeds):
                mask = generator(n, np.random.default_rng(seed), **params)
                v = both(mask)
                rows.append({"Familie": family, "Parameter": str(params), "Seed": seed, **v,
                             "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"], "HyPoPy_korr/LT": v["HyPoPy_korr"] / v["LT_mean"]})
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
            for label, mask in (("ohne Cleanup", noisy), ("mit Cleanup", _cleanup_binary(noisy.astype(np.uint8)).astype(bool))):
                v = both(mask)
                rows.append({"Seed": seed, "Pixelfehler_%": 100 * level, "Maske": label,
                             "HyPoPy_Abw_%": 100 * (v["HyPoPy"] / reference["HyPoPy"] - 1),
                             "HyPoPy_korr_Abw_%": 100 * (v["HyPoPy_korr"] / reference["HyPoPy_korr"] - 1),
                             "LT_Abw_%": 100 * (v["LT_mean"] / reference["LT_mean"] - 1)})
    return pd.DataFrame(rows).groupby(["Maske", "Pixelfehler_%"], as_index=False).mean().drop(columns="Seed")


# ----------------------------------------------------------------- E: speed
def part_speed(sizes=(256, 512, 1024, 2048), corrs=(4, 16)):
    rows = []
    for corr in corrs:
        for n in sizes:
            mask = grf(n, np.random.default_rng(0), corr, 0.4)
            t_h, t_l = timed(hypopy, mask, 3), timed(lt.local_thickness, mask, 1 if n > 1024 else 2)
            rows.append({"Kantenlaenge_px": n, "Korrelationslaenge_px": corr, "Megapixel": n * n / 1e6,
                         "LT_Mittel_px": lt_values(mask).mean() if n <= 1024 else np.nan,
                         "HyPoPy_s": t_h, "LT_s": t_l, "Faktor": t_l / t_h})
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
    "Scheiben, zufällig": (boolean_disks, [dict(radius=r, solid=s) for r, s in ((5, 0.15), (5, 0.3), (9, 0.3))]),
    "Scheiben, polydispers": (boolean_disks, [dict(radius=5, solid=s, spread=0.5) for s in (0.15, 0.3)]),
    "Scheiben, geclustert": (boolean_disks, [dict(radius=4, solid=s, cluster=c) for s, c in ((0.15, 12), (0.3, 12), (0.3, 40))]),
    "Nadeln (endlich)": (sticks, [dict(count=c, length=l, half_width=1.5) for c, l in ((350, 40), (150, 80), (250, 80))]),
    "Zufallsfeld, offen": (grf, [dict(corr=c, porosity=p) for c, p in ((5, 0.7), (5, 0.85), (10, 0.75))]),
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
    record = {"Familie": family, "Parameter": str(params), "Seed": seed, "porosity": mask.mean(),
              "HyPoPy": 6 * edm[mask].mean(), "HyPoPy_korr": 6 * (edm[mask] - 0.5).mean(), "LT_mean": thick.mean(), "LT_median": np.median(thick),
              "inscribed_max": 2 * edm.max(), "d_c": d_c, "d_50": f50 * d_c, "D0_rel": curve[0]}
    record.update({f"D_rel_{f}": r for f, r in zip(FRACTIONS, relative)})
    return record


def part_diffusion(n=512, seeds=4):
    jobs = [(family, params, seed, n) for family, (_, sets) in OPEN_MEDIA.items() for params in sets for seed in range(seeds)]
    with Pool(min(12, os.cpu_count() or 1)) as pool:
        rows = []
        for record in pool.imap_unordered(diffusion_case, jobs):
            rows.append(record)
            print(f"  {len(rows)}/{len(jobs)} {record['Familie']}", flush=True)
    return pd.DataFrame(rows).sort_values(["Familie", "Parameter", "Seed"]).reset_index(drop=True)


METRICS = {"HyPoPy": "HyPoPy (6 x EDM-Mittel)", "HyPoPy_korr": "HyPoPy randpixelkorrigiert", "LT_mean": "Local Thickness (Mittel)",
           "LT_median": "Local Thickness (Median)", "inscribed_max": "größter Inkreis (2 x EDM-Max)"}


def diffusion_summary(table):
    """How constant is metric / diffusion length across structures? Scatter of the log ratio (as %)."""
    rows = []
    for target in ("d_c", "d_50"):
        for key, name in METRICS.items():
            ratio = np.log((table[key] / table[target]).replace([np.inf, 0], np.nan).dropna())
            between = np.log(table.groupby("Familie").apply(lambda g: (g[key] / g[target]).median(), include_groups=False))
            rows.append({"Zielgroesse": target, "Kennzahl": name, "Verhaeltnis_Median": float(np.exp(ratio.median())),
                         "Streuung_%": 100 * float(ratio.std()), "Streuung_zwischen_Familien_%": 100 * float(between.std()),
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
        for label, threshold in (("lose", row.low), ("restriktiv", row.high)):
            mask = pore_mask(image, threshold, bright)
            if not mask.any():
                continue
            t_h, t_l = timed(hypopy, mask, 3), timed(lt.local_thickness, mask)
            v = both(mask)
            rows.append({"Bild": row.Bild, "Gruppe": row.Gruppe, "Schwelle": label, "Pixel": mask.size,
                         "pixel_size_nm": px_um * 1000, "porosity": v["porosity"], "HyPoPy_px": v["HyPoPy"],
                         "LT_px": v["LT_mean"], "HyPoPy_nm": v["HyPoPy"] * px_um * 1000, "LT_nm": v["LT_mean"] * px_um * 1000,
                         "HyPoPy/LT": v["HyPoPy"] / v["LT_mean"], "HyPoPy_korr_px": v["HyPoPy_korr"],
                         "HyPoPy_korr/LT": v["HyPoPy_korr"] / v["LT_mean"], "HyPoPy_s": t_h, "LT_s": t_l, "Faktor": t_l / t_h})
        print(f"  {row.Bild}: HyPoPy/LT {rows[-1]['HyPoPy/LT']:.2f}, LT {rows[-1]['LT_s']:.1f} s, x{rows[-1]['Faktor']:.0f}", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figure
def figure(tables):
    import matplotlib.pyplot as plt
    colors = {"HyPoPy": "black", "LT_mean": "tab:blue", "LT_median": "tab:cyan", "inscribed_max": "tab:red"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    ax = axes[0, 0]
    if "A" in tables:
        t = tables["A"].dropna(subset=["Nennweite_px"])
        y = np.arange(len(t))
        ax.barh(y - .27, t["HyPoPy/Nennweite"], .27, color="black", label="HyPoPy")
        ax.barh(y, t["HyPoPy_korr/Nennweite"], .27, color="0.6", label="HyPoPy randpixelkorrigiert")
        ax.barh(y + .27, t["LT/Nennweite"], .27, color="tab:blue", label="Local Thickness")
        ax.axvline(1, color="0.5", ls="--", lw=1)
        ax.set_yticks(y, t.Form); ax.invert_yaxis(); ax.legend(fontsize=8)
        ax.set_xlabel("Messwert / Durchmesser des größten Inkreises"); ax.set_title("A  Dummy-Formen")
    ax = axes[0, 1]
    if "B" in tables:
        t = tables["B"]
        ax.semilogx(t.Durchmesser_px, t["HyPoPy_Fehler_%"], "o-", color="black", label="HyPoPy")
        ax.semilogx(t.Durchmesser_px, t["HyPoPy_korr_Fehler_%"], "^-", color="0.6", label="HyPoPy randpixelkorrigiert")
        ax.semilogx(t.Durchmesser_px, t["LT_Fehler_%"], "s-", color="tab:blue", label="Local Thickness")
        ax.set_ylim(-25, 40)
        ax.axhline(0, color="0.5", ls="--", lw=1); ax.legend(fontsize=8)
        ax.set_xlabel("wahrer Kreisdurchmesser [px]"); ax.set_ylabel("Fehler [%]"); ax.set_title("B  Auflösung (Kreis)")
    ax = axes[0, 2]
    if "C" in tables:
        t = tables["C"]
        families = list(dict.fromkeys(t.Familie))
        for i, family in enumerate(families):
            part = t[t.Familie == family]
            jitter = np.full(len(part), i) + np.linspace(-.25, .25, len(part))
            ax.plot(part["HyPoPy/LT"], jitter, "o", ms=4, color="black", alpha=.6, label="HyPoPy" if i == 0 else None)
            ax.plot(part["HyPoPy_korr/LT"], jitter, "^", ms=4, color="0.6", alpha=.8, label="randpixelkorrigiert" if i == 0 else None)
        if "G" in tables:
            g = tables["G"]
            jitter = np.full(len(g), len(families)) + np.linspace(-.3, .3, len(g))
            ax.plot(g["HyPoPy/LT"], jitter, "o", ms=4, color="black", alpha=.6)
            ax.plot(g["HyPoPy_korr/LT"], jitter, "^", ms=4, color="0.6", alpha=.8)
            families = families + ["reale SEM-Masken"]
        ax.axvline(1, color="0.5", ls="--", lw=1)
        ax.set_yticks(range(len(families)), families); ax.invert_yaxis()
        ax.legend(fontsize=8); ax.set_xlabel("HyPoPy / Local Thickness (Mittel)"); ax.set_title("C  Amorphe Strukturen")
    ax = axes[1, 0]
    if "E" in tables:
        t = tables["E"]
        for corr, style in zip(sorted(t.Korrelationslaenge_px.unique()), ("o-", "s--")):
            part = t[t.Korrelationslaenge_px == corr]
            ax.loglog(part.Megapixel, part.HyPoPy_s, style, color="black", label=f"HyPoPy, Struktur {corr} px")
            ax.loglog(part.Megapixel, part.LT_s, style, color="tab:blue", label=f"Local Thickness, Struktur {corr} px")
        if "G" in tables:
            g = tables["G"]
            ax.loglog(g.Pixel / 1e6, g.HyPoPy_s, ".", color="0.4", label="HyPoPy, SEM")
            ax.loglog(g.Pixel / 1e6, g.LT_s, ".", color="tab:orange", label="Local Thickness, SEM")
        ax.legend(fontsize=7); ax.set_xlabel("Bildgröße [Megapixel]"); ax.set_ylabel("Rechenzeit [s]"); ax.set_title("E  Geschwindigkeit")
    if "F" in tables:
        t = tables["F"]
        markers = dict(zip(dict.fromkeys(t.Familie), "osD^v"))
        for ax, target, title in ((axes[1, 1], "d_c", "F  kritischer Tracer-Durchmesser d_c"),
                                  (axes[1, 2], "d_50", "F  Tracer-Durchmesser für D = D(0)/2")):
            for key in ("HyPoPy", "LT_mean", "inscribed_max"):
                for family, marker in markers.items():
                    part = t[t.Familie == family]
                    ax.loglog(part[target], part[key], marker, ms=4, color=colors[key], alpha=.6,
                              label=METRICS[key] if family == next(iter(markers)) else None)
            span = [t[target].min() * .8, t[target].max() * 1.2]
            ax.loglog(span, span, color="0.5", ls="--", lw=1)
            ax.set_xlabel(f"{target} aus Diffusionsrechnung [px]"); ax.set_ylabel("statische Porengröße [px]")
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
        print("\nA  Dummy-Formen\n", tables["A"].round(3).to_string(index=False))
    if "B" in tables:
        print("\nB  Auflösung\n", tables["B"].round(2).to_string(index=False))
    if "C" in tables:
        print("\nC  Amorph: HyPoPy / LT\n", tables["C"].groupby("Familie", sort=False)[["HyPoPy/LT", "HyPoPy_korr/LT"]].agg(["mean", "min", "max"]).round(3).to_string())
    if "D" in tables:
        print("\nD  Rauschen\n", tables["D"].round(2).to_string(index=False))
    if "E" in tables:
        print("\nE  Geschwindigkeit\n", tables["E"].round(4).to_string(index=False))
    if "F" in tables:
        summary = diffusion_summary(tables["F"])
        summary.to_csv(OUT / "part_F_summary.csv", index=False, encoding="utf-8-sig")
        print("\nF  Diffusion\n", summary.round(3).to_string(index=False))
        ratios = tables["F"].assign(**{f"{k}/{t}": tables["F"][k] / tables["F"][t] for t in ("d_c", "d_50") for k in ("HyPoPy", "HyPoPy_korr", "LT_mean")})
        print(ratios.groupby("Familie", sort=False)[[c for c in ratios if "/" in c]].median().round(2).to_string())
    if "G" in tables:
        g = tables["G"]
        print(f"\nG  SEM ({g.Bild.nunique()} Bilder, {len(g)} Masken)")
        print(g[["HyPoPy/LT", "HyPoPy_korr/LT", "HyPoPy_s", "LT_s", "Faktor", "HyPoPy_px", "LT_px"]].describe().loc[["mean", "50%", "min", "max"]].round(3).to_string())
        print(f"Summe: HyPoPy {g.HyPoPy_s.sum():.2f} s, LT {g.LT_s.sum():.1f} s -> Faktor {g.LT_s.sum() / g.HyPoPy_s.sum():.0f}")
    figure(tables)
    print("Exported:", OUT)


if __name__ == "__main__":
    main(*sys.argv[1:4])
