"""Overview figures and two follow-up analyses to method_benchmark.py.

  1  overview    black-and-white thumbnails of the dummy shapes (part A) and of one example per
                 amorphous family (part C), so the reader sees what the test structures look like
  2  sweep       SEM images of the newest Porenanalyse_* run: STEPS thresholds evenly spaced between
                 the stored loose and restrictive threshold (stored preprocessing, legacy cleanup);
                 mean pore size at every threshold for both methods, and the average over the
                 whole threshold range compared with the reported mean of the two end points
  3  resolution  dummy pores of known physical size rasterised at 1/5.5 um per pixel
                 (dx_res = 5.5 px/um); HyPoPy checked against Analysis_neu's own dummy-image path

Methods (pixel values; times pixel size for physical units):
  HyPoPy           6 x mean(EDM - 0.5 px) of the pore pixels (standard, as pore_table.py)
  Local thickness  mean local-thickness diameter (software/local_thickness.py)

Outputs: tests/throughput/outputs/method_benchmark/
Run:     .venv\\Scripts\\python.exe tests\\throughput\\method_figures.py [parts, e.g. 123] [RESULT] [SOURCE]
"""
from multiprocessing import Pool
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "software"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import local_thickness as lt
import method_benchmark as mb
from hypopy_publication.edge_correction import wall_distance

OUT = mb.OUT
METHODS = {"HyPoPy": ("HyPoPy", "black"), "LT": ("Local thickness", "tab:blue")}


def values(mask):
    """Mean pore size in px for both methods, plus the EDM."""
    edm = ndi.distance_transform_edt(mask)
    thick = lt.local_thickness(mask)
    return {"HyPoPy": 6 * wall_distance(edm)[mask].mean(), "LT": float(thick[mask].mean())}, edm


# ----------------------------------------------------------------- 1: overview thumbnails
def thumbnail(ax, mask, name):
    ax.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(name, fontsize=8, pad=3)


def overview_shapes():
    shapes = mb.shape_masks()
    layout = [["Circle", "Square", "Equilateral triangle", "Cross"],
              ["Rectangle 1:2", "Ellipse 1:3", "Ring channel", "Dumbbell (neck s/5)"],
              ["Rectangle 1:5", "Rectangle 1:5", "Bimodal circles (s, s/3)", "Circle with 2-px defect"],
              ["Rectangle 1:20"] * 4]
    assert sorted({n for row in layout for n in row}) == sorted(shapes)
    fig, axes = plt.subplot_mosaic(layout, figsize=(7.2, 6.4), layout="constrained", height_ratios=[1, 1, 1, 0.3])
    for name, (mask, _) in shapes.items():
        thumbnail(axes[name], mask, name)
    fig.savefig(OUT / "overview_dummy_shapes.png", dpi=200)
    plt.close(fig)


def overview_amorphous(n=512, crop=256):
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.1), layout="constrained")
    for ax, (family, (generator, parameter_sets)) in zip(axes.flat, mb.AMORPHOUS.items()):
        params = parameter_sets[len(parameter_sets) // 2]
        thumbnail(ax, generator(n, np.random.default_rng(0), **params)[:crop, :crop], family)
    fig.savefig(OUT / "overview_amorphous.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------- 2: threshold sweep on SEM images
STEPS = 21


def sweep_job(job):
    path, row, px_um, position, threshold = job
    from batch_unthresholded import prepare_processed, pore_mask, PORES_BRIGHT
    bright = bool(row["pores_bright"]) if pd.notna(row.get("pores_bright", np.nan)) else PORES_BRIGHT
    start = time.perf_counter()
    mask = pore_mask(prepare_processed(path, pd.Series(row)), threshold, bright)
    record = {"image": row["Bild"], "group": row["Gruppe"], "position": position, "threshold": threshold,
              "porosity": mask.mean(), "pixel_size_nm": px_um * 1000, "pixels": mask.size,
              "preprocessing_s": time.perf_counter() - start}
    if mask.any():
        start = time.perf_counter()
        hypopy = 6 * wall_distance(ndi.distance_transform_edt(mask))[mask].mean()
        record["HyPoPy_s"] = time.perf_counter() - start
        start = time.perf_counter()
        thick = float(lt.local_thickness(mask)[mask].mean())
        record["LT_s"] = time.perf_counter() - start
        record.update({"HyPoPy_nm": hypopy * px_um * 1000, "LT_nm": thick * px_um * 1000})
    return record


def sweep_timing(curves):
    """Run time per image (all thresholds) and in total; each mask is timed on its own worker."""
    per_image = curves.groupby("image", sort=True).agg(masks=("threshold", "size"), megapixels=("pixels", "first"),
                                                       HyPoPy_s=("HyPoPy_s", "sum"), LT_s=("LT_s", "sum"),
                                                       preprocessing_s=("preprocessing_s", "sum"))
    per_image["megapixels"] /= 1e6
    per_image["factor"] = per_image.LT_s / per_image.HyPoPy_s
    total = per_image[["masks", "HyPoPy_s", "LT_s", "preprocessing_s"]].sum()
    return per_image.reset_index(), total


def sweep(result, source, steps=STEPS):
    from hypopy_publication.calibration import read_calibration
    table = pd.read_csv(Path(result) / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    if "QC" in table:
        table = table[table.QC.fillna("ok") == "ok"]
    jobs = []
    for _, row in table.sort_values("Bild").iterrows():
        path = Path(source) / row.Bild
        if not path.exists():
            continue
        (px_um, _), _ = read_calibration(path)
        for position in np.linspace(0, 1, steps):  # 0 = loose (row.low), 1 = restrictive (row.high)
            jobs.append((path, row.to_dict(), px_um, position, row.low + position * (row.high - row.low)))
    with Pool(min(12, os.cpu_count() or 1)) as pool:
        records = []
        for record in pool.imap_unordered(sweep_job, jobs, chunksize=2):
            records.append(record)
            if len(records) % 50 == 0:
                print(f"  {len(records)}/{len(jobs)}", flush=True)
    return pd.DataFrame(records).sort_values(["image", "position"]).reset_index(drop=True)


def sweep_summary(curves):
    rows = []
    for image, part in curves.groupby("image", sort=True):
        record = {"image": image, "group": part.group.iloc[0]}
        for key in METHODS:
            y = part[f"{key}_nm"].to_numpy()
            ends = (y[0] + y[-1]) / 2
            record.update({f"{key}_loose_nm": y[0], f"{key}_restrictive_nm": y[-1], f"{key}_endpoints_nm": ends,
                           f"{key}_sweep_nm": y.mean(), f"{key}_sweep_SD_nm": y.std(ddof=1),
                           f"{key}_sweep/endpoints": y.mean() / ends})
        rows.append(record)
    return pd.DataFrame(rows)


def sweep_figure(curves, summary):
    images = list(summary.image)
    cols = 5
    rows = int(np.ceil((len(images) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), layout="constrained", squeeze=False)
    for ax, image in zip(axes.flat, images):
        part = curves[curves.image == image]
        for key, (name, color) in METHODS.items():
            ax.plot(part.position, part[f"{key}_nm"], "-", color=color, lw=1.5, label=name)
            ax.axhline(part[f"{key}_nm"].mean(), color=color, lw=0.8, ls=":")
        ax.set_title(Path(image).stem, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xticks([0, 0.5, 1], ["loose", "mid", "restrictive"])
    ax = axes.flat[len(images)]
    for i, (key, (name, color)) in enumerate(METHODS.items()):
        r = 100 * (summary[f"{key}_sweep/endpoints"] - 1)
        ax.plot(np.full(len(r), i) + np.linspace(-.2, .2, len(r)), r, "o", ms=3, color=color, alpha=.7)
    ax.axhline(0, color="0.5", ls="--", lw=0.8)
    ax.set_xticks(range(len(METHODS)), ["HyPoPy", "Local thickness"], fontsize=8)
    ax.set_title("Sweep mean vs. mean of the\ntwo end thresholds [%]", fontsize=8)
    ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(images) + 1:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="best")
    fig.supxlabel("Threshold between the loose and the restrictive setting (dotted: mean over the range)")
    fig.supylabel("Mean pore size [nm]")
    fig.savefig(OUT / "threshold_sweep.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- 3: dummy pores at 1/5.5 um per pixel
DX_RES = mb.DX_RES  # the computation is part B of method_benchmark.py; this writes the standalone figure
resolution = mb.object_size_series


def resolution_figure(table):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5), layout="constrained", sharex=True)
    mb.draw_resolution(axes, table)
    fig.supxlabel("Nominal width (diameter of the largest inscribed circle) [µm]   —   top axis: in pixels")
    fig.supylabel("Measured mean pore size / nominal width")
    fig.suptitle(f"Dummy pores at 1/{DX_RES:g} µm per pixel ({1000 / DX_RES:.0f} nm/px), "
                 "mean of 8 sub-pixel positions (error bars: SD)", fontsize=12)
    fig.savefig(OUT / "dummy_5p5_px_per_um.png", dpi=150)
    plt.close(fig)


def main(parts="123", result=None, source=None):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    if "1" in parts:
        print("=== 1 overview ===", flush=True)
        overview_shapes()
        overview_amorphous()
    if "2" in parts:
        print("=== 2 threshold sweep ===", flush=True)
        from batch_unthresholded import latest_result
        from manual_thresholds import resolve_source
        curves = sweep(result or latest_result(), resolve_source(source))
        summary = sweep_summary(curves)
        curves.to_csv(OUT / "threshold_sweep_curves.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(OUT / "threshold_sweep_per_image.csv", index=False, encoding="utf-8-sig")
        sweep_figure(curves, summary)
        timing, total = sweep_timing(curves)
        timing.to_csv(OUT / "threshold_sweep_timing.csv", index=False, encoding="utf-8-sig")
        print(timing.round(3).to_string(index=False))
        print(f"Total over {int(total.masks)} masks: HyPoPy {total.HyPoPy_s:.1f} s, local thickness {total.LT_s:.1f} s "
              f"(factor {total.LT_s / total.HyPoPy_s:.0f}), preprocessing + threshold {total.preprocessing_s:.1f} s")
        columns = [c for c in summary if c.endswith(("_endpoints_nm", "_sweep_nm", "sweep/endpoints"))]
        print(summary[["image"] + columns].round(3).to_string(index=False))
        print(summary[[c for c in columns if c.endswith("sweep/endpoints")]].describe().round(4).to_string())
    if "3" in parts:
        print("=== 3 dummy pores at 1/5.5 um per pixel ===", flush=True)
        table = resolution()
        table.to_csv(OUT / "dummy_5p5_px_per_um.csv", index=False, encoding="utf-8-sig")
        resolution_figure(table)
        print(table[["shape", "nominal_um", "nominal_px", "Analysis_neu_um_centred", "HyPoPy_um",
                     "LT_um", "HyPoPy/nominal", "LT/nominal"]].round(3).to_string(index=False))
    print("Exported:", OUT)


if __name__ == "__main__":
    main(*sys.argv[1:4])
