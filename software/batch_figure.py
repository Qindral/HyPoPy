"""Final pore-size figure across batches from a batch_unthresholded.py folder run.

Duplicate scans of the same field (same pixel size, FFT cross-correlation >= 0.7
at the best shift) are merged into one field so that a field is not counted
twice. Images listed in EXCLUDE (visual QC of the segmentation figures) are
shown as open grey markers but are left out of the batch medians.

Run: .venv\\Scripts\\python.exe software\\batch_figure.py RESULT_FOLDER SOURCE_FOLDER
"""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage as ndi
from hypopy_publication.plotting import STYLE, save_figure

# Visual inspection of each "Watershed Pore segmented" figure (Auswertungsbilder, 2026-09-30).
_FOV = "Bildfeld kleiner als die Poren; Wandflächen als Pore gezählt"
EXCLUDE = {
    "20mg_50nm_bulk_10kx_002.tif": _FOV,
    "20mg_50nm_bulk_10kx_006.tif": _FOV,
    "20mg_50nm_bulk_10kx_010.tif": _FOV,
    "20mg_50nm_bulk_8kx_004.tif": _FOV,
    "20mg_50nm_bulk_8kx_013.tif": "nur Stege im Bild; Poren angeschnitten",
    "20mg_50nm_bulk_5kx_005.tif": "graue Wandflächen als Pore; wenige, angeschnittene Poren",
    "20mg_50nm_bulk_6500kx_007.tif": "kollabierte Fragmente/Bakterien, kein Porennetz",
    "20mg_50nm_inj_10kx_003.tif": "Bakterienhaufen; " + _FOV,
    "20mg_50nm_inj_10kx_004.tif": "Bakterienhaufen; " + _FOV,
    "20mg_50nm_inj_6500x_002.tif": "Bakterienhaufen; " + _FOV,
    "20mg_50nm_bulk_1500x_003.tif": "kollabierte Lamellen; tiefe Wandflächen als Riesenporen",
    "20mg_50nm_bulk_2500x_011.tif": "großflächige Wand: Pseudo-Poren auf Oberfläche, tiefe Wand als Riesenpore",
}
# Groups are drying method x concentration; the particle size in the file name is not used.
CONC_COLORS = {"20 mg": "#0072B2", "42 mg": "#D55E00"}
MARKERS = {"Lyo": "s", "CPT": "o"}


def concentration(name):
    match = re.search(r"(\d+)mg", name)
    return f"{match.group(1)} mg" if match else "unbekannt"


def thumbnail(path):
    a = np.array(Image.open(path)).astype(float)[:1024]
    lo, hi = np.percentile(a, [1, 99])
    a = ndi.zoom(np.clip((a - lo) / (hi - lo), 0, 1), 0.25, order=1)
    return (a - a.mean()) / a.std()


def field_ids(table, source):
    """Union duplicate scans (same pixel size, r >= 0.7) into one field id."""
    parent = list(range(len(table)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    thumbs = {i: thumbnail(source / table.Bild.iloc[i]) for i in range(len(table))}
    for i in range(len(table)):
        for j in range(i + 1, len(table)):
            if not np.isclose(table.pixel_size_nm.iloc[i], table.pixel_size_nm.iloc[j], rtol=1e-3):
                continue
            a, b = thumbs[i], thumbs[j]
            if a.shape != b.shape:
                continue
            r = (np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real / a.size).max()
            if r >= 0.7:
                parent[root(j)] = root(i)
    return [root(i) for i in range(len(table))]


# column prefix, figure file, caption. Per field: EDM value and local-thickness mean;
# group summaries are medians over fields of these per-field values.
METHODS = {
    "EDM": ("d", "Porengroesse_EDM",
            "HyPoPy (EDM): 6 × mittlere Distanz zur Porenwand, Mittel beider Schwellen"),
    "Local Thickness": ("lt", "Porengroesse_LocalThickness",
                        "Local Thickness (maximal inscribed sphere): flächengewichteter mittlerer Durchmesser des größten "
                        "einbeschriebenen Kreises je Porenpixel, Mittel beider Schwellen"),
}


def fmt(nm):
    return f"{nm / 1000:.1f} µm".replace(".", ",") if nm >= 1000 else f"{nm:.0f} nm"


def plot_method(fields, groups, key, result):
    prefix, filename, caption = METHODS[key]
    value, loose, strict = f"{prefix}_nm", f"{prefix}_lose_nm", f"{prefix}_restriktiv_nm"
    data = fields[np.isfinite(fields[value])]
    rng = np.random.default_rng(1)
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(7.15, 3.6), layout="constrained")
        FigureCanvasAgg(fig)
        ax_a, ax_b = fig.subplots(1, 2, width_ratios=[1, 1.25])
        for i, group in enumerate(groups):
            part = data[data.Gruppe == group]
            for _, f in part.iterrows():
                ok = f.QC == "ok"
                color = CONC_COLORS.get(f.Konzentration, "0.3") if ok else "0.6"
                kw = dict(color=color, ms=5, marker=MARKERS.get(f.Batch, "o"), mfc=color if ok else "none", zorder=3)
                lo, hi = sorted((f[loose], f[strict]))
                yerr = [[f[value] - lo], [hi - f[value]]]
                ax_a.errorbar(i + rng.uniform(-0.18, 0.18), f[value], yerr=yerr, elinewidth=0.8, ls="none", **kw)
                ax_b.errorbar(f.pixel_size_nm, f[value], yerr=yerr, elinewidth=0.8, ls="none", **kw)
            good = part[part.QC == "ok"][value]
            if len(good):
                ax_a.plot([i - 0.3, i + 0.3], [good.median()] * 2, color="black", lw=1.6, zorder=4)
                ax_a.text(i, good.max() * 1.6, f"n = {len(good)}\nMedian {fmt(good.median())}",
                          ha="center", va="bottom", fontsize=7)
        ax_a.set_xticks(range(len(groups)), [g.replace(" ", "\n", 1) for g in groups])
        ax_a.set_xlim(-0.6, len(groups) - 0.4)
        for ax in (ax_a, ax_b):
            ax.set_yscale("log")
            ax.set_ylabel(f"Porendurchmesser [nm] – {key}")
        ax_a.set_ylim(top=ax_a.get_ylim()[1] * 4)
        ax_a.set_title("A  Porengröße pro Gruppe", loc="left", fontsize=9)
        ax_b.set_xscale("log")
        ax_b.set_xlabel("Pixelgröße [nm/px]")
        ax_b.set_title("B  Abhängigkeit von der Vergrößerung", loc="left", fontsize=9)
        handles = [Line2D([], [], color=c, marker="o", ls="none", ms=5, label=k)
                   for k, c in CONC_COLORS.items() if k in set(fields.Konzentration)]
        handles += [Line2D([], [], color="0.3", marker=m, ls="none", ms=5, label=b)
                    for b, m in MARKERS.items() if b in set(fields.Batch)]
        if (fields.QC != "ok").any():
            handles.append(Line2D([], [], color="0.6", marker="o", mfc="none", ls="none", ms=5,
                                  label="nicht belastbar (QC)"))
        ax_b.legend(handles=handles, fontsize=6.5, loc="upper left")
        fig.supxlabel(f"{caption}.\nPunkt = unabhängiges Bildfeld (Doppelaufnahmen gemittelt); Fehlerbalken = lose vs. "
                      "restriktive Schwelle; Strich = Median der belastbaren Felder.", fontsize=7)
        save_figure(fig, result / filename)


def main(result, source):
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv", keep_default_na=True)
    table = table[table.Gruppe != "ausgeschlossen"].reset_index(drop=True)
    table["Konzentration"] = table.Bild.map(lambda n: concentration(Path(n).name))
    table["Feld"] = field_ids(table, source)
    if "QC" in table:  # manual decision from manual_thresholds.py
        table["QC"] = table.QC.fillna("ok")
    else:  # older runs: visual QC list above
        table["QC"] = table.Bild.map(lambda n: EXCLUDE.get(Path(n).name, "ok"))
    # EDM: loose / restrictive diameters, mean_mid +- std reproduces the two threshold estimates.
    table["d_nm"] = table.pore_diameter_um * 1000
    table["d_lose_nm"] = table.d_nm + table.pore_diameter_std_um * 1000
    table["d_restriktiv_nm"] = table.d_nm - table.pore_diameter_std_um * 1000
    # Local thickness: area-weighted mean per threshold (lt_mean_*), median kept for the tables.
    for suffix in ("", "_lose", "_restriktiv"):
        table[f"lt{suffix}_nm"] = table[f"lt_mean{suffix}_nm"] if f"lt_mean{suffix}_nm" in table else np.nan
    table["lt_median_nm"] = table["lt_median_nm"] if "lt_median_nm" in table else np.nan
    fields = (table.groupby("Feld")
              .agg(Batch=("Gruppe", "first"), Konzentration=("Konzentration", "first"), QC=("QC", "first"),
                   Bilder=("Bild", lambda s: " + ".join(Path(n).name for n in s)),
                   pixel_size_nm=("pixel_size_nm", "first"),
                   **{c: (c, "mean") for c in ("d_nm", "d_lose_nm", "d_restriktiv_nm",
                                              "lt_nm", "lt_lose_nm", "lt_restriktiv_nm", "lt_median_nm")},
                   Porositaet=("porosity_percent", "mean"), n_scans=("Bild", "size"))
              .reset_index())
    fields["Gruppe"] = fields.Batch + " " + fields.Konzentration
    fields.to_csv(result / "Porengroesse_pro_Bildfeld.csv", index=False, encoding="utf-8-sig")
    groups = sorted(fields.Gruppe.unique(), key=lambda g: (not g.startswith("Lyo"), g))
    summary = (fields[fields.QC == "ok"].groupby("Gruppe")
               .agg(n_Bildfelder=("d_nm", "size"),
                    EDM_Median_nm=("d_nm", "median"), EDM_Min_nm=("d_nm", "min"), EDM_Max_nm=("d_nm", "max"),
                    LT_Median_nm=("lt_nm", "median"), LT_Min_nm=("lt_nm", "min"), LT_Max_nm=("lt_nm", "max"),
                    Pixel_nm_min=("pixel_size_nm", "min"), Pixel_nm_max=("pixel_size_nm", "max")))
    summary.to_csv(result / "Porengroesse_pro_Gruppe.csv", encoding="utf-8-sig")
    for key, (prefix, _, _) in METHODS.items():
        if np.isfinite(fields[f"{prefix}_nm"]).any():
            plot_method(fields, groups, key, result)
    pd.set_option("display.width", 250)
    print(fields.round(2).to_string(index=False))
    print(summary.round(2).to_string())
    return fields, summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
