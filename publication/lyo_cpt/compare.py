"""Lyo vs. CPT figures and summary table from a finished lyo_cpt_analysis run.

Run: .venv\\Scripts\\python.exe publication\\lyo_cpt\\compare.py [HyPoPy_Run folder]
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "software"), str(ROOT)]  # package moved to software/ in the repo reorganisation

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from hypopy_publication.plotting import STYLE, save_figure
from hypopy_publication.calibration import read_calibration

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\HyPoPy Results")
SOURCE = Path(r"H:\Daten Promotion Sicherung\SEM")
COLORS = {"Lyo": "#D55E00", "CPT 80k": "#0072B2", "CPT 350k": "#56B4E9"}


def short(group):
    return "Lyo" if group.startswith("Lyo") else "CPT 80k" if "80k" in group else "CPT 350k"


def figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def show_sem(ax, relative, title, crop_rows=None, width_um=None):
    """Grayscale SEM crop with a calibrated scale bar; data bar removed."""
    path = SOURCE / relative
    raw = np.array(Image.open(path)).astype(float)[:1024]
    (px, _), _ = read_calibration(path)
    if width_um:  # centred crop of a fixed physical width (same aspect ratio)
        w = min(raw.shape[1], int(round(width_um / px)))
        h = int(round(w * raw.shape[0] / raw.shape[1]))
        y0, x0 = (raw.shape[0] - h) // 2, (raw.shape[1] - w) // 2
        raw = raw[y0:y0 + h, x0:x0 + w]
    lo, hi = np.percentile(raw, [1, 99])
    ax.imshow(raw, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    ax.set_axis_off()
    fov = raw.shape[1] * px
    target = fov * 0.25
    power = 10 ** np.floor(np.log10(target))
    bar = max(v * power for v in (1, 2, 5) if v * power <= target)
    x1 = raw.shape[1] * 0.95
    y = raw.shape[0] * 0.92
    ax.plot([x1 - bar / px, x1], [y, y], color="white", lw=3, solid_capstyle="butt")
    ax.text(x1 - bar / px / 2, y - raw.shape[0] * 0.03, f"{bar * 1000:g} nm" if bar < 1 else f"{bar:g} µm",
            color="white", ha="center", va="bottom", fontsize=8,
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1})
    ax.set_title(title, fontsize=8, loc="left")


def fig_micrographs(out):
    with mpl.rc_context(STYLE):
        fig = figure(7.15, 6.2)
        axes = fig.subplots(2, 2)
        show_sem(axes[0, 0], "Lyophilisation/20mg_50nm_bulk_10kx_002.tif",
                 "A  Lyo, 10k× (27 nm/px) – Bildfeld 20 µm", width_um=20.7)
        show_sem(axes[0, 1], "CPT/2026_02-02/20mg_50nm_20kx_018.tif",
                 "B  CPT, 20k× (13,5 nm/px) – Bildfeld 20 µm")
        show_sem(axes[1, 0], "Lyophilisation/20mg_50nm_bulk_1500x_012.tif",
                 "C  Lyo, 1,5k× – Porenebene der Lyo-Probe")
        show_sem(axes[1, 1], "CPT/2026_02-02/20mg_50nm_80kx_001.tif",
                 "D  CPT, 80k× – Porenebene der CPT-Probe")
        fig.supxlabel("A/B: gleiche physikalische Bildbreite (20,7 µm). C/D: jeweils ausgewertete Vergrößerung; "
                      "Maßstab beachten (Faktor ≈ 50 im Bildfeld).", fontsize=7.5)
        save_figure(fig, out / "Fig1_Mikrographien_Lyo_vs_CPT")


def fig_granulometry(curves, out):
    with mpl.rc_context(STYLE):
        fig = figure(7.15, 4.2)
        ax = fig.subplots()
        seen = set()
        for (file, group), c in curves.groupby(["file", "group"], sort=False):
            key = short(group)
            ax.plot(c.diameter_nm, c.cumulative_area_fraction, color=COLORS[key], lw=1.4,
                    label=None if key in seen else key)
            seen.add(key)
        ax.set_xscale("log")
        ax.set_xlim(5, 60000)
        ax.set_ylim(0, 1.01)
        ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
        ax.set_xlabel("Porenweite (Durchmesser des größten einbeschriebenen Kreises) [nm]")
        ax.set_ylabel("Kumulativer Flächenanteil der Poren")
        ax.legend(loc="lower right")
        fig.supxlabel("Jede Linie = ein SEM-Bildfeld; flächengewichtete Öffnungs-Granulometrie der Otsu-Porenmaske "
                      "\n(watershed-unabhängig). Gestrichelt: d50.", fontsize=7.5)
        save_figure(fig, out / "Fig2_Porenweiten_Granulometrie")


def fig_metrics(per_image, out):
    metrics = [("d50_nm", "Porenweite d50 [nm]\n(Granulometrie)", True),
               ("aw_median_equivalent_diameter_nm", "Äquivalentdurchm. [nm]\nflächengew. Median", True),
               ("median_equivalent_diameter_nm", "Äquivalentdurchm. [nm]\nMedian pro Pore", True),
               ("pore_density_um2", "Porendichte [µm$^{-2}$]", True),
               ("void_fraction", "Porenflächenanteil 2D\n(Otsu-Maske)", False)]
    order = ["Lyo", "CPT 80k", "CPT 350k"]
    rng = np.random.default_rng(0)
    with mpl.rc_context(STYLE):
        fig = figure(7.15, 3.2)
        axes = fig.subplots(1, len(metrics))
        for ax, (col, label, log) in zip(axes, metrics):
            for i, key in enumerate(order):
                v = per_image.loc[per_image.key == key, col].to_numpy(float)
                v = v[np.isfinite(v)]
                marker = ["o" if s == "Lyo_bulk" else "s" if s == "Lyo_inj" else "D"
                          for s in per_image.loc[per_image.key == key, "sample"].fillna("")]
                for x, y, m in zip(i + rng.uniform(-0.12, 0.12, len(v)), v, marker):
                    ax.scatter(x, y, color=COLORS[key], s=22, marker=m, alpha=0.85, zorder=3, linewidths=0)
                if len(v):
                    ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="black", lw=1.4, zorder=4)
            ax.set_xticks(range(len(order)), ["Lyo", "CPT\n80k×", "CPT\n350k×"], fontsize=7)
            ax.set_xlim(-0.6, len(order) - 0.4)
            if log:
                ax.set_yscale("log")
            ax.set_title(label, fontsize=7.5)
            ax.tick_params(labelsize=7)
        fig.supxlabel("Punkte = SEM-Bildfelder (Lyo: ● bulk, ■ inj; CPT: ◆ Probe unbekannt); Strich = Median. "
                      "\nKeine Inferenzstatistik (n = 2–4 Bildfelder je Gruppe, Proben nicht unabhängig belegt).", fontsize=7)
        save_figure(fig, out / "Fig3_Kennwerte_pro_Bild")


def summarise(per_image):
    rows = []
    for key, g in per_image.groupby("key", sort=False):
        row = {"Gruppe": key, "Pixelgroesse_nm": f"{g.pixel_size_nm.min():.3g}-{g.pixel_size_nm.max():.3g}",
               "n_Bildfelder": len(g), "Proben": ", ".join(sorted(set(g["sample"].dropna()))) or "unbekannt",
               "N_Poren_gesamt": int(g.N_pores.sum())}
        for col, name in [("d50_nm", "d50_nm"), ("aw_median_equivalent_diameter_nm", "Aequivalentdurchmesser_flaechengew_Median_nm"), ("d10_nm", "d10_nm"), ("d90_nm", "d90_nm"),
                          ("median_equivalent_diameter_nm", "Aequivalentdurchmesser_Median_nm"),
                          ("pore_density_um2", "Porendichte_um-2"), ("void_fraction", "Porenflaechenanteil"),
                          ("median_circularity", "Zirkularitaet_Median"), ("median_aspect_ratio", "Aspektverhaeltnis_Median")]:
            v = g[col].astype(float)
            row[f"{name} (Median)"] = v.median()
            row[f"{name} (Min-Max)"] = f"{v.min():.3g}-{v.max():.3g}"
        rows.append(row)
    return pd.DataFrame(rows)


def weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)]) if len(values) else np.nan


def main(run):
    run = Path(run)
    out = OUTPUT_ROOT / "Alternative_Comparison_Figures"
    selection = pd.read_csv(OUTPUT_ROOT / "Image_Selection.csv")
    curves = pd.read_csv(OUTPUT_ROOT / "Granulometry_Curves.csv")
    images = pd.read_csv(run / "Summary/HyPoPy_Image_Summary.csv")
    per_image = images.merge(selection[selection.decision == "analysiert"].rename(columns={"file": "Image"})
                             [["Image", "group", "pixel_size_nm", "void_fraction", "d10_nm", "d50_nm", "d90_nm",
                               "peak_footprint_px", "threshold_otsu"]], on="Image", validate="one_to_one")
    per_image["key"] = per_image.group.map(short)
    pores = pd.read_csv(run / "Raw_Data/HyPoPy_Pore_Data.csv")
    pores = pores[pores.retained]
    aw = {i: weighted_median(g.equivalent_diameter_nm.to_numpy(), g.area_um2.to_numpy())
          for i, g in pores.groupby("Image")}
    per_image["aw_median_equivalent_diameter_nm"] = per_image.Image.map(aw)
    per_image = per_image.rename(columns={"Sample": "sample"})
    keep = ["key", "Image", "sample", "pixel_size_nm", "threshold_otsu", "peak_footprint_px", "void_fraction",
            "d10_nm", "d50_nm", "d90_nm", "N_detected", "N_pores", "pore_density_um2",
            "median_equivalent_diameter_nm", "aw_median_equivalent_diameter_nm", "median_circularity", "median_aspect_ratio", "QC_flags"]
    per_image[keep].to_csv(OUTPUT_ROOT / "Lyo_vs_CPT_pro_Bild.csv", index=False, encoding="utf-8-sig")
    summary = summarise(per_image)
    summary.to_csv(OUTPUT_ROOT / "Lyo_vs_CPT_Zusammenfassung.csv", index=False, encoding="utf-8-sig")
    sens = pd.read_csv(run / "Threshold_Sensitivity/HyPoPy_Threshold_Sensitivity.csv")
    sens["key"] = sens.Condition.map(short)
    sens_table = (sens.pivot_table(index=["key", "Image"], columns="threshold_variation_percent",
                                   values="median_equivalent_diameter_nm"))
    sens_table.to_csv(OUTPUT_ROOT / "Schwellen_Sensitivitaet_Aequivalentdurchmesser.csv", encoding="utf-8-sig")
    fig_micrographs(out)
    fig_granulometry(curves, out)
    fig_metrics(per_image, out)
    pd.set_option("display.width", 250)
    print(per_image[keep].round(3).to_string(index=False))
    print(summary.T.to_string())
    print((sens_table.div(sens_table[0.0], axis=0) - 1).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT / "Alternative_HyPoPy_Run")
