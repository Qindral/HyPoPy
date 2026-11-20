"""Within-image variability from random sub-windows (optional pipeline step).

For every usable image of a batch_unthresholded.py run, the segmentation of the
analysis is reproduced exactly (stored preprocessing, loose and restrictive
threshold, legacy cleanup) and two per-pixel maps are computed ONCE on the whole
image: the EDM (as in HyPoPy, distance_transform_edt of the cleaned mask) and the
local-thickness map. N windows covering FRACTION of the image area (same aspect
ratio) are placed uniformly at random; per window, over the pore pixels inside it:
  HyPoPy          = 6 x mean(EDM - 0.5 px) (edge-corrected wall distance)
  Local Thickness = mean local-thickness diameter
each as the mean of loose and restrictive threshold, like the reported image value.
Because the maps come from the whole image, pores cut by a window edge keep their
true size. Window sums use summed-area tables (O(1) per window).

Outputs in RESULT/Zufallsausschnitte/:
  Zufallsausschnitte_Statistik.csv   per image: full-image value, window mean, SD, CV, 2.5/97.5 %
  Zufallsausschnitte_Fenster.csv     every window value (image, window, position, both methods)
  Zufallsausschnitte.png/pdf/svg     window distributions per image relative to the full-image value

Run: start the file directly (VS Code "Run", double-click) -> newest Porenanalyse_* result folder
     and the default image folder (manual_thresholds.DEFAULT_SOURCE), 1000 windows of 10 % area;
     or .venv\\Scripts\\python.exe software\\random_crops.py RESULT_FOLDER SOURCE_FOLDER [N] [FRACTION]
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
from hypopy_publication.plotting import STYLE, save_figure
from hypopy_publication.calibration import read_calibration
from batch_unthresholded import prepare_processed, pore_mask, PORES_BRIGHT
from batch_figure import CASE_LABELS, AXIS_LW, concentration
import local_thickness as lt
from hypopy_publication.edge_correction import wall_distance

SEED = 0


def summed_area(a):
    """Summed-area table with a zero first row/column."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


def window_sums(table, y, x, h, w):
    return table[y + h, x + w] - table[y, x + w] - table[y + h, x] + table[y, x]


def window_values(mask, value_map, y, x, h, w):
    """Mean of value_map over the pore pixels of each window (nan if a window has no pores)."""
    count = window_sums(summed_area(mask.astype(float)), y, x, h, w)
    total = window_sums(summed_area(np.where(mask, value_map, 0.0)), y, x, h, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan), count / (h * w)


def analyse_image(image, row, px_um, n, fraction, rng):
    bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
    H, W = image.shape
    h, w = max(1, round(H * np.sqrt(fraction))), max(1, round(W * np.sqrt(fraction)))
    y = rng.integers(0, H - h + 1, n)
    x = rng.integers(0, W - w + 1, n)
    out = {"y": y, "x": x}
    full = {}
    for label, threshold in (("lose", row.low), ("restriktiv", row.high)):
        mask = pore_mask(image, threshold, bright)
        wall = wall_distance(ndi.distance_transform_edt(mask))       # HyPoPy standard: EDM - 0.5 px
        thick = lt.local_thickness(mask)
        out[f"hypopy_{label}"], out[f"porenanteil_{label}"] = window_values(mask, 6 * wall, y, x, h, w)
        out[f"lt_{label}"], _ = window_values(mask, thick, y, x, h, w)
        full[f"hypopy_{label}"] = 6 * wall[mask].mean() if mask.any() else np.nan
        full[f"lt_{label}"] = thick[mask].mean() if mask.any() else np.nan
    to_nm = px_um * 1000
    windows = pd.DataFrame({
        "Fenster": np.arange(n), "y_px": y, "x_px": x, "Hoehe_px": h, "Breite_px": w,
        "HyPoPy_nm": (out["hypopy_lose"] + out["hypopy_restriktiv"]) / 2 * to_nm,
        "LocalThickness_nm": (out["lt_lose"] + out["lt_restriktiv"]) / 2 * to_nm,
        "Porenanteil_lose": out["porenanteil_lose"], "Porenanteil_restriktiv": out["porenanteil_restriktiv"]})
    image_value = {"HyPoPy_nm": (full["hypopy_lose"] + full["hypopy_restriktiv"]) / 2 * to_nm,
                   "LocalThickness_nm": (full["lt_lose"] + full["lt_restriktiv"]) / 2 * to_nm}
    return windows, image_value, (h, w)


def plot(stats, windows, out):
    cases = [c for c in CASE_LABELS if c in set(stats.Fall_key)]
    methods = {"HyPoPy_nm": ("HyPoPy", "black", -0.17), "LocalThickness_nm": ("Local Thickness", "0.55", +0.17)}
    counts = [max(1, (stats.Fall_key == c).sum()) for c in cases]
    with mpl.rc_context({**STYLE, "axes.linewidth": AXIS_LW}):
        fig = Figure(figsize=(7.15, 3.9), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, len(cases), sharey=True, width_ratios=counts, squeeze=False)[0]
        for ax, case in zip(axes, cases):
            part = stats[stats.Fall_key == case].sort_values("Bild")
            for j, (_, s) in enumerate(part.iterrows()):
                win = windows[windows.Bild == s.Bild]
                for col, (name, color, offset) in methods.items():
                    rel = 100 * (win[col].dropna() / s[f"{col}_Gesamtbild"] - 1)
                    vp = ax.violinplot(rel, positions=[j + offset], widths=0.3, showextrema=False)
                    for body in vp["bodies"]:
                        body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(0.35)
                    lo, hi = np.percentile(rel, [2.5, 97.5])
                    ax.plot([j + offset] * 2, [lo, hi], color=color, lw=1)
                    ax.plot(j + offset, rel.mean(), marker="o" if col == "HyPoPy_nm" else "D", color=color, ms=3.5)
            ax.axhline(0, color="0.3", lw=0.8, ls="--")
            ax.set_xticks(range(len(part)), part.Messung, rotation=90, fontsize=6)
            ax.set_xlim(-0.6, len(part) - 0.4)
            ax.set_title(CASE_LABELS[case].replace("\n", " "), fontsize=8)
            ax.minorticks_off()
            ax.tick_params(which="major", width=AXIS_LW, length=3, labelsize=7)
            ax.tick_params(axis="x", top=False)
        axes[0].set_ylabel("Abweichung vom Gesamtbild [%]")
        handles = [Line2D([], [], color=c, marker="o" if k == "HyPoPy_nm" else "D", ms=4, lw=1, label=n)
                   for k, (n, c, _) in methods.items()]
        fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=7, frameon=False)
        save_figure(fig, out / "Zufallsausschnitte")


def main(result, source, n=1000, fraction=0.1, seed=SEED):
    import re
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    if "QC" in table:
        table = table[table.QC.fillna("ok") == "ok"]
    out = result / "Zufallsausschnitte"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    stats, windows = [], []
    for _, row in table.sort_values("Bild").iterrows():
        path = source / row.Bild
        if not path.exists():
            print(f"übersprungen (nicht mehr im Auswertungsordner): {row.Bild}", flush=True)
            continue
        image = prepare_processed(path, row)
        (px_um, _), _ = read_calibration(path)
        win, full, (h, w) = analyse_image(image, row, px_um, n, fraction, rng)
        win.insert(0, "Bild", row.Bild)
        windows.append(win)
        key = f"{row.Gruppe} {concentration(path.name)}"
        rec = {"Fall": CASE_LABELS.get(key, key).replace("\n", " "), "Fall_key": key, "Bild": row.Bild,
               "Messung": re.sub(r"^\d+mg_\d+nm_", "", path.stem), "pixel_size_nm": px_um * 1000,
               "Fenster_px": f"{w}x{h}", "n_Fenster": n, "Flaechenanteil": fraction, "Seed": seed}
        for col in ("HyPoPy_nm", "LocalThickness_nm"):
            v = win[col].dropna()
            rec.update({f"{col}_Gesamtbild": full[col], f"{col}_Bericht": (row.pore_diameter_um * 1000
                        if col == "HyPoPy_nm" else row.get("lt_mean_nm", np.nan)),
                        f"{col}_Mittel": v.mean(), f"{col}_SD": v.std(ddof=1), f"{col}_VK_%": 100 * v.std(ddof=1) / v.mean(),
                        f"{col}_P2.5": v.quantile(0.025), f"{col}_P97.5": v.quantile(0.975),
                        f"{col}_n_ohne_Poren": int(win[col].isna().sum())})
        stats.append(rec)
        print(f"{rec['Fall']:24s} {path.name:32s} VK HyPoPy {rec['HyPoPy_nm_VK_%']:5.1f} %   "
              f"VK LT {rec['LocalThickness_nm_VK_%']:5.1f} %", flush=True)
    stats, windows = pd.DataFrame(stats), pd.concat(windows, ignore_index=True)
    stats.drop(columns="Fall_key").to_csv(out / "Zufallsausschnitte_Statistik.csv", index=False, encoding="utf-8-sig")
    windows.to_csv(out / "Zufallsausschnitte_Fenster.csv", index=False, encoding="utf-8-sig")
    plot(stats, windows, out)
    summary = stats.groupby("Fall", sort=False)[["HyPoPy_nm_VK_%", "LocalThickness_nm_VK_%"]].agg(["mean", "min", "max"])
    print(summary.round(1).to_string())
    print("Exported:", out)
    return stats


if __name__ == "__main__":
    from batch_unthresholded import latest_result
    from manual_thresholds import resolve_source
    args = sys.argv[1:]
    result = Path(args[0]) if args else latest_result()
    source = resolve_source(args[1] if len(args) > 1 else None)
    print(f"Ergebnisordner: {result}\nBildordner:     {source}", flush=True)
    main(result, source, *(int(args[2]),) if len(args) > 2 else (),
         *(float(args[3]),) if len(args) > 3 else ())
