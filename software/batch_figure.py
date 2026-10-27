"""Final pore-size figure across batches from a batch_unthresholded.py folder run.

Duplicate scans of the same field (same pixel size, FFT cross-correlation >= 0.7
at the best shift) are merged into one field so that a field is not counted
twice. Images listed in EXCLUDE (visual QC of the segmentation figures) are
shown as open grey markers but are left out of the batch medians.

Run: .venv\\Scripts\\python.exe software\\batch_figure.py RESULT_FOLDER SOURCE_FOLDER

Dissertation figure (Abb41; user, 2026-10-14): run without arguments. Reads only
Porengroesse_pro_Bildfeld.csv of DISSERTATION_RUN (no recalculation of pore sizes) and
draws plot_comparison_dissertation(): English labels, "CPD" (critical point drying)
instead of "CPT", per image field the loose and the restrictive threshold value as two
points joined by a line, mean +- SD over fields as before, broken y axis. Writes
pore_size_comparison.pdf (width class narrow) and pore_size_comparison.csv to
DISSERTATION_OUT.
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
# Run shown in the dissertation (Abb41, user selection SPT_ausgewaehlt_Abbildungen.docx) and output folder
DISSERTATION_RUN = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data"
                        r"\HyPoPy Results\Porenanalyse_Auswertungsbilder_20261008_205336")
DISSERTATION_OUT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data"
                        r"\SEM_Pore_Analysis")
DISSERTATION_SIZE_IN = (4.72, 4.0)   # width class "narrow"; taller than 1.42:1 for the broken axis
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


# Same sample region imaged several times (other exposure, shift or magnification), found by an
# exposure-invariant, shift- and scale-tolerant template match (ZNCC) of all image pairs and
# checked visually (2026-10-08). Each group counts as ONE field in the overall view.
# Typical unrelated pairs reach r = 0.2-0.5; listed groups r = 0.74-0.99.
DUPLICATE_GROUPS = [
    # 20mg_100nm 80kx: 005/006 and 007/008 are the same region zoomed (1.4x), 009/010 shifted with overlap
    ["20mg_100nm_80kx_005.tif", "20mg_100nm_80kx_006.tif", "20mg_100nm_80kx_007.tif",
     "20mg_100nm_80kx_008.tif", "20mg_100nm_80kx_009.tif", "20mg_100nm_80kx_010.tif"],
    ["20mg_100nm_80kx_011.tif", "20mg_100nm_80kx_012.tif"],
    # 20mg_50nm: 500kx images are 1.43x zooms into the 350kx fields
    ["20mg_50nm_350kx_007.tif", "20mg_50nm_350kx_008.tif", "20mg_50nm_500kx_009.tif", "20mg_50nm_500kx_010.tif"],
    ["20mg_50nm_350kx_011.tif", "20mg_50nm_350kx_012.tif", "20mg_50nm_500kx_013.tif", "20mg_50nm_500kx_014.tif"],
    ["42mg_100nm_200kx_005.tif", "42mg_100nm_200kx_006.tif"],
    ["42mg_50nm_100kx_001.tif", "42mg_50nm_100kx_002.tif"],
    ["42mg_50nm_200kx_005.tif", "42mg_50nm_200kx_006.tif"],
    ["20mg_50nm_bulk_5kx_005.tif", "20mg_50nm_bulk_10kx_006.tif"],  # 10kx zoom into 5kx (both QC-excluded)
]
# Not confirmed (r = 0.70-0.78, visually ambiguous) – enable to treat as duplicates:
UNCERTAIN_GROUPS = [
    ["42mg_100nm_100kx_004.tif", "42mg_100nm_200kx_005.tif", "42mg_100nm_200kx_006.tif"],  # r = 0.70
    ["20mg_50nm_inj_1500x_001.tif", "20mg_50nm_inj_2kx_005.tif"],                         # r = 0.78
]


def field_ids(table, source, groups=DUPLICATE_GROUPS):
    """Union duplicate scans into one field id: listed groups, plus same-pixel-size pairs with r >= 0.7."""
    parent = list(range(len(table)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    names = [Path(n).name for n in table.Bild]
    for group in groups:
        members = [i for i, n in enumerate(names) if n in group]
        for j in members[1:]:
            parent[root(j)] = root(members[0])

    thumbs = {i: thumbnail(source / table.Bild.iloc[i]) if (source / table.Bild.iloc[i]).exists() else None
              for i in range(len(table))}
    for i in range(len(table)):
        for j in range(i + 1, len(table)):
            if not np.isclose(table.pixel_size_nm.iloc[i], table.pixel_size_nm.iloc[j], rtol=1e-3):
                continue
            a, b = thumbs[i], thumbs[j]
            if a is None or b is None or a.shape != b.shape:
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


CASE_LABELS = {"Lyo 20 mg": "Lyophilisation\n20 mg/ml", "CPT 20 mg": "CPT\n20 mg/ml", "CPT 42 mg": "CPT\n42 mg/ml"}
# Grey scale only: HyPoPy black, local thickness grey.
METHOD_STYLE = {"d_nm": ("HyPoPy", "black", "o", -0.15),
                "lt_nm": ("Local Thickness", "0.55", "D", +0.15)}
AXIS_LW = 1.0


def plot_comparison(fields, result):
    """Both methods per case: individual fields + mean ± SD, linear nm axis broken between CPT and Lyo."""
    data = fields[fields.QC == "ok"]
    cases = [c for c in CASE_LABELS if c in set(data.Gruppe)] + sorted(set(data.Gruppe) - set(CASE_LABELS))
    rows = []
    for case in cases:
        part = data[data.Gruppe == case]
        for column, (name, _, _, _) in METHOD_STYLE.items():
            v = part[column].dropna()
            rows.append({"Fall": CASE_LABELS.get(case, case).replace("\n", " "), "Methode": name,
                         "n_Bildfelder": len(v), "Mittelwert_nm": v.mean(),
                         "SD_nm": v.std(ddof=1) if len(v) > 1 else np.nan,
                         "Median_nm": v.median(), "Min_nm": v.min(), "Max_nm": v.max()})
    stats = pd.DataFrame(rows)
    stats.to_csv(result / "Porengroesse_Vergleich.csv", index=False, encoding="utf-8-sig")

    columns = list(METHOD_STYLE)
    upper_cases = [c for c in cases if c.startswith("Lyo")]
    lower_cases = [c for c in cases if not c.startswith("Lyo")]

    def span(case_list):
        part = data[data.Gruppe.isin(case_list)]
        values = part[columns].to_numpy(dtype=float)
        means = part.groupby("Gruppe")[columns].mean().to_numpy()
        sds = part.groupby("Gruppe")[columns].std(ddof=1).fillna(0).to_numpy()
        return min(np.nanmin(values), np.nanmin(means - sds)), max(np.nanmax(values), np.nanmax(means + sds))

    broken = bool(upper_cases and lower_cases)
    rng = np.random.default_rng(3)
    with mpl.rc_context({**STYLE, "axes.linewidth": AXIS_LW}):
        fig = Figure(figsize=(4.8, 4.2), layout="constrained")
        FigureCanvasAgg(fig)
        if broken:
            ax_top, ax_bot = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1.35],
                                          gridspec_kw={"hspace": 0.04})
            axes = (ax_top, ax_bot)
        else:
            ax_bot = fig.subplots()
            axes = (ax_bot,)
        for i, case in enumerate(cases):
            part = data[data.Gruppe == case]
            for column, (name, color, marker, offset) in METHOD_STYLE.items():
                v = part[column].dropna().to_numpy()
                if not len(v):
                    continue
                mean, sd = v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
                for ax in axes:
                    ax.scatter(i + offset - 0.07 + rng.uniform(-0.04, 0.04, len(v)), v, s=11, marker=marker,
                               facecolors="none", edgecolors=color, linewidths=0.6, zorder=2)
                    ax.errorbar(i + offset + 0.05, mean, yerr=sd, fmt=marker, color=color, mfc=color, mec=color,
                                ms=6, capsize=3, elinewidth=1.1, capthick=1.1, zorder=3)
        ax_bot.set_xticks(range(len(cases)), [CASE_LABELS.get(c, c) for c in cases])
        ax_bot.set_xlim(-0.6, len(cases) - 0.4)
        for ax in axes:
            # identical spines and ticks on x and y; no minor ticks
            for spine in ax.spines.values():
                spine.set_linewidth(AXIS_LW)
            ax.minorticks_off()
            ax.tick_params(which="major", width=AXIS_LW, length=4)
        ax_bot.tick_params(axis="x", which="both", top=False)
        if broken:
            lo, hi = span(lower_cases)
            ax_bot.set_ylim(0, hi * 1.12)
            lo, hi = span(upper_cases)
            pad = 0.12 * (hi - lo)
            ax_top.set_ylim(max(0, lo - pad), hi + pad)
            ax_top.spines["bottom"].set_visible(False)
            ax_bot.spines["top"].set_visible(False)
            ax_top.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            d = 0.012
            for ax, y in ((ax_top, 0), (ax_bot, 1)):
                kw = dict(transform=ax.transAxes, color="black", clip_on=False, lw=AXIS_LW)
                ax.plot((-d, +d), (y - 2 * d, y + 2 * d), **kw)
                ax.plot((1 - d, 1 + d), (y - 2 * d, y + 2 * d), **kw)
            fig.supylabel("Porendurchmesser [nm]", fontsize=10)
        else:
            ax_bot.set_ylim(bottom=0)
            ax_bot.set_ylabel("Porendurchmesser [nm]")
        handles = [Line2D([], [], color=color, mfc=color, mec=color, marker=marker, ls="none", ms=6, label=name)
                   for name, color, marker, _ in METHOD_STYLE.values()]
        axes[0].legend(handles=handles, fontsize=7.5, loc="upper right")
        save_figure(fig, result / "Porengroesse_Vergleich")
    return stats


CASE_LABELS_EN = {"Lyo 20 mg": "Lyophilisation\n20 mg mL$^{-1}$", "CPT 20 mg": "CPD\n20 mg mL$^{-1}$",
                  "CPT 42 mg": "CPD\n42 mg mL$^{-1}$"}
# per method: field-value columns (loose, restrictive), mean column, colour, mean marker, x offset
METHODS_EN = {"HyPoPy": ("d_lose_nm", "d_restriktiv_nm", "d_nm", "black", "o", -0.15),
              "Local Thickness": ("lt_lose_nm", "lt_restriktiv_nm", "lt_nm", "0.55", "D", +0.15)}


def plot_comparison_dissertation(fields, out_dir):
    """Abb41: per field loose (^) and restrictive (v) value joined by a line, mean +- SD of the field
    values (mean of both thresholds) per case and method; broken linear axis between CPD and Lyo."""
    data = fields[fields.QC == "ok"]
    cases = [c for c in CASE_LABELS_EN if c in set(data.Gruppe)] + sorted(set(data.Gruppe) - set(CASE_LABELS_EN))
    rows = []
    for case in cases:
        part = data[data.Gruppe == case]
        for name, (loose, strict, value, _, _, _) in METHODS_EN.items():
            v = part[value].dropna()
            rows.append({"case": CASE_LABELS_EN.get(case, case).replace("\n", " ").replace("$^{-1}$", "^-1"),
                         "method": name, "n_fields": len(v), "mean_nm": v.mean(),
                         "sd_nm": v.std(ddof=1) if len(v) > 1 else np.nan, "median_nm": v.median(),
                         "loose_min_nm": part[loose].min(), "loose_max_nm": part[loose].max(),
                         "restrictive_min_nm": part[strict].min(), "restrictive_max_nm": part[strict].max()})
    stats = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "pore_size_comparison.csv", index=False, encoding="utf-8-sig")

    columns = [c for name, spec in METHODS_EN.items() for c in spec[:3]]
    upper = [c for c in cases if c.startswith("Lyo")]
    lower = [c for c in cases if not c.startswith("Lyo")]

    def span(case_list):
        part = data[data.Gruppe.isin(case_list)]
        values = part[columns].to_numpy(dtype=float)
        means = part.groupby("Gruppe")[[s[2] for s in METHODS_EN.values()]].mean().to_numpy()
        sds = part.groupby("Gruppe")[[s[2] for s in METHODS_EN.values()]].std(ddof=1).fillna(0).to_numpy()
        return min(np.nanmin(values), np.nanmin(means - sds)), max(np.nanmax(values), np.nanmax(means + sds))

    broken = bool(upper and lower)
    rng = np.random.default_rng(3)
    with mpl.rc_context({**STYLE, "axes.linewidth": 0.8, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8,
                         "font.sans-serif": ["Open Sans", "Arial", "DejaVu Sans"], "mathtext.fontset": "custom",
                         "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic"}):
        fig = Figure(figsize=DISSERTATION_SIZE_IN, layout="constrained")
        FigureCanvasAgg(fig)
        if broken:
            ax_top, ax_bot = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1.35], gridspec_kw={"hspace": 0.04})
            axes = (ax_top, ax_bot)
        else:
            ax_bot = fig.subplots()
            axes = (ax_bot,)
        for i, case in enumerate(cases):
            part = data[data.Gruppe == case]
            for name, (loose, strict, value, color, marker, offset) in METHODS_EN.items():
                x = i + offset - 0.1 + rng.uniform(-0.07, 0.07, len(part))   # field positions spread for visibility
                v = part[value].dropna().to_numpy()
                for ax in axes:
                    for xi, lo, hi in zip(x, part[strict], part[loose]):
                        ax.plot([xi, xi], [lo, hi], color=color, lw=0.6, zorder=2)
                    ax.scatter(x, part[loose], s=12, marker="^", facecolors="none", edgecolors=color,
                               linewidths=0.6, zorder=2)
                    ax.scatter(x, part[strict], s=12, marker="v", facecolors="none", edgecolors=color,
                               linewidths=0.6, zorder=2)
                    if len(v):
                        ax.errorbar(i + offset + 0.07, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0.0,
                                    fmt=marker, color=color, mfc=color, mec=color, ms=5, capsize=2.0,
                                    elinewidth=0.8, capthick=0.8, zorder=3)
        ax_bot.set_xticks(range(len(cases)), [CASE_LABELS_EN.get(c, c) for c in cases])
        ax_bot.set_xlim(-0.6, len(cases) - 0.4)
        for ax in axes:
            ax.minorticks_off()
            ax.tick_params(which="major", width=0.8, length=3.5)
        ax_bot.tick_params(axis="x", which="both", top=False)
        if broken:
            lo, hi = span(lower)
            ax_bot.set_ylim(0, hi * 1.12)
            lo, hi = span(upper)
            pad = 0.12 * (hi - lo)
            ax_top.set_ylim(max(0, lo - pad), hi + pad)
            ax_top.spines["bottom"].set_visible(False)
            ax_bot.spines["top"].set_visible(False)
            ax_top.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
            d = 0.012
            for ax, y in ((ax_top, 0), (ax_bot, 1)):
                kw = dict(transform=ax.transAxes, color="black", clip_on=False, lw=0.8)
                ax.plot((-d, +d), (y - 2 * d, y + 2 * d), **kw)
                ax.plot((1 - d, 1 + d), (y - 2 * d, y + 2 * d), **kw)
            fig.supylabel("Pore diameter (nm)", fontsize=9)
        else:
            ax_bot.set_ylim(bottom=0)
            ax_bot.set_ylabel("Pore diameter (nm)")
        handles = [Line2D([], [], color=c, mfc=c, mec=c, marker=m, ls="none", ms=5, label=f"{n} (mean ± SD)")
                   for n, (_, _, _, c, m, _) in METHODS_EN.items()]
        handles += [Line2D([], [], color="0.3", marker="^", mfc="none", ls="none", ms=4, label="Loose threshold"),
                    Line2D([], [], color="0.3", marker="v", mfc="none", ls="none", ms=4, label="Restrictive threshold")]
        axes[0].legend(handles=handles, loc="upper right")
        fig.savefig(out_dir / "pore_size_comparison.pdf")
    return stats


def dissertation_figure():
    fields = pd.read_csv(DISSERTATION_RUN / "Porengroesse_pro_Bildfeld.csv")
    stats = plot_comparison_dissertation(fields, DISSERTATION_OUT)
    pd.set_option("display.width", 250)
    print(stats.round(1).to_string(index=False))
    print(f"Written to {DISSERTATION_OUT}")


def short_field(bilder):
    """'20mg_100nm_80kx_005.tif + 20mg_100nm_80kx_006.tif' -> '80kx_005/006'."""
    names = [re.sub(r"^\d+mg_\d+nm_", "", Path(n.strip()).stem) for n in bilder.split("+")]
    if len(names) > 1 and all(n.rsplit("_", 1)[0] == names[0].rsplit("_", 1)[0] for n in names):
        return names[0] + "/" + "/".join(n.rsplit("_", 1)[1] for n in names[1:])
    return " + ".join(names)


def plot_threshold_spread(fields, result):
    """Per measurement (field): pore size at the loose and the restrictive threshold, both methods.

    Top: one panel per case, each field as a vertical bar from restrictive (▼) to loose (▲)
    value, HyPoPy black and local thickness grey; the mean (reported value) as a tick.
    Bottom: relative spread (loose - restrictive) / mean in % per field.
    """
    data = fields[fields.QC == "ok"].copy()
    cases = [c for c in CASE_LABELS if c in set(data.Gruppe)] + sorted(set(data.Gruppe) - set(CASE_LABELS))
    methods = {"d": ("HyPoPy", "black", -0.12), "lt": ("Local Thickness", "0.55", +0.12)}
    rows = []
    for _, f in data.iterrows():
        row = {"Fall": CASE_LABELS.get(f.Gruppe, f.Gruppe).replace("\n", " "), "Messung": short_field(f.Bilder),
               "Bilder": f.Bilder}
        for key, (name, _, _) in methods.items():
            lo, hi, mean = f[f"{key}_restriktiv_nm"], f[f"{key}_lose_nm"], f[f"{key}_nm"]
            row.update({f"{name} restriktiv [nm]": lo, f"{name} lose [nm]": hi, f"{name} Mittel [nm]": mean,
                        f"{name} Differenz [nm]": hi - lo, f"{name} Differenz [% vom Mittel]": 100 * (hi - lo) / mean})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(result / "Schwellen_Spannweite.csv", index=False, encoding="utf-8-sig")

    with mpl.rc_context({**STYLE, "axes.linewidth": AXIS_LW}):
        fig = Figure(figsize=(7.15, 5.6), layout="constrained")
        FigureCanvasAgg(fig)
        counts = [max(1, (data.Gruppe == c).sum()) for c in cases]
        grid = fig.add_gridspec(2, len(cases), width_ratios=counts, height_ratios=[1.25, 1])
        top_axes = [fig.add_subplot(grid[0, i]) for i in range(len(cases))]
        ax_rel = fig.add_subplot(grid[1, :])
        position, ticks, labels, bounds = 0, [], [], []
        for ax, case in zip(top_axes, cases):
            part = data[data.Gruppe == case].sort_values("Bilder")
            start = position
            for j, (_, f) in enumerate(part.iterrows()):
                for key, (name, color, offset) in methods.items():
                    lo, hi, mean = f[f"{key}_restriktiv_nm"], f[f"{key}_lose_nm"], f[f"{key}_nm"]
                    ax.plot([j + offset] * 2, [lo, hi], color=color, lw=1.2, zorder=2)
                    ax.plot(j + offset, hi, marker="^", color=color, ms=4, ls="none", zorder=3)
                    ax.plot(j + offset, lo, marker="v", color=color, ms=4, ls="none", zorder=3)
                    ax.plot(j + offset, mean, marker="_", color=color, ms=7, mew=1.2, ls="none", zorder=3)
                    ax_rel.plot(position + offset, 100 * (hi - lo) / mean, marker="o" if key == "d" else "D",
                                color=color, ms=4, ls="none")
                ticks.append(position); labels.append(short_field(f.Bilder))
                position += 1
            bounds.append((start, position - 1))
            ax.set_xticks(range(len(part)), [short_field(b) for b in part.Bilder], rotation=90, fontsize=6)
            ax.set_xlim(-0.6, len(part) - 0.4)
            ax.set_ylim(bottom=0)
            ax.set_title(CASE_LABELS.get(case, case).replace("\n", " "), fontsize=8)
            ax.minorticks_off()
            ax.tick_params(which="major", width=AXIS_LW, length=3, labelsize=7)
            ax.tick_params(axis="x", top=False)
        top_axes[0].set_ylabel("Porendurchmesser [nm]")
        for start, end in bounds[:-1]:
            ax_rel.axvline(end + 0.5, color="0.75", lw=0.8)
        for (start, end), case in zip(bounds, cases):
            ax_rel.text((start + end) / 2, 1.0, CASE_LABELS.get(case, case).replace("\n", " "),
                        transform=ax_rel.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        ax_rel.set_xticks(ticks, labels, rotation=90, fontsize=6)
        ax_rel.set_xlim(-0.6, position - 0.4)
        ax_rel.set_ylim(bottom=0)
        ax_rel.set_ylabel("(lose − restriktiv) / Mittel [%]")
        ax_rel.minorticks_off()
        ax_rel.tick_params(which="major", width=AXIS_LW, length=3, labelsize=7)
        ax_rel.tick_params(axis="x", top=False)
        handles = [Line2D([], [], color=c, lw=1.2, label=n) for n, c, _ in methods.values()]
        handles += [Line2D([], [], color="0.3", marker="^", ls="none", ms=4, label="lose Schwelle"),
                    Line2D([], [], color="0.3", marker="v", ls="none", ms=4, label="restriktive Schwelle"),
                    Line2D([], [], color="0.3", marker="_", ls="none", ms=7, mew=1.2, label="Mittel (berichteter Wert)")]
        fig.legend(handles=handles, loc="outside upper center", ncol=5, fontsize=6.5, frameon=False)
        save_figure(fig, result / "Schwellen_Spannweite")
    return table


def plot_duplicates(table, result):
    """Individual images of every duplicate group (same region imaged repeatedly), both methods.

    Each image: bar from restrictive to loose value, mean as marker (HyPoPy black, local thickness
    grey); the dashed line is the group value used in the overall view (mean of usable images).
    """
    counts = table.groupby("Feld").Bild.transform("size")
    dup = table[counts > 1].copy()
    if dup.empty:
        return None
    dup["Messung"] = dup.Bild.map(lambda n: re.sub(r"^\d+mg_\d+nm_", "", Path(n).stem))
    cols = ["Feld", "Gruppe", "Konzentration", "Bild", "pixel_size_nm", "QC", "d_nm", "d_lose_nm",
            "d_restriktiv_nm", "lt_nm", "lt_lose_nm", "lt_restriktiv_nm"]
    dup[cols].to_csv(result / "Doppelaufnahmen_Einzelwerte.csv", index=False, encoding="utf-8-sig")
    groups = list(dup.groupby("Feld", sort=False))
    groups.sort(key=lambda g: (not g[1].Gruppe.iloc[0].startswith("Lyo"), g[1].Bild.iloc[0]))
    methods = {"d": ("HyPoPy", "black", -0.12), "lt": ("Local Thickness", "0.55", +0.12)}
    ncol = min(4, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    with mpl.rc_context({**STYLE, "axes.linewidth": AXIS_LW}):
        fig = Figure(figsize=(7.15, 2.6 * nrow + 0.4), layout="constrained")
        FigureCanvasAgg(fig)
        axes = np.atleast_1d(fig.subplots(nrow, ncol, squeeze=False)).ravel()
        for ax, (_, part) in zip(axes, groups):
            part = part.sort_values("pixel_size_nm", ascending=False)
            ok = part.QC == "ok"
            for j, (_, r) in enumerate(part.iterrows()):
                for key, (name, color, offset) in methods.items():
                    lo, hi, mean = r[f"{key}_restriktiv_nm"], r[f"{key}_lose_nm"], r[f"{key}_nm"]
                    face = color if r.QC == "ok" else "none"
                    ax.plot([j + offset] * 2, sorted((lo, hi)), color=color, lw=1.1)
                    ax.plot(j + offset, mean, marker="o" if key == "d" else "D", ms=4.5, color=color,
                            mfc=face, ls="none")
            for key, (name, color, _) in methods.items():
                base = part[ok] if ok.any() else part
                ax.axhline(base[f"{key}_nm"].mean(), color=color, lw=0.8, ls="--")
            ax.set_xticks(range(len(part)), [f"{m}\n{p:.2g} nm/px" for m, p in zip(part.Messung, part.pixel_size_nm)],
                          rotation=90, fontsize=6)
            ax.set_xlim(-0.6, len(part) - 0.4)
            ax.set_ylim(bottom=0)
            ax.set_title(CASE_LABELS.get(part.Gruppe.iloc[0] + " " + part.Konzentration.iloc[0],
                                         part.Gruppe.iloc[0]).replace("\n", " "), fontsize=7.5)
            ax.minorticks_off()
            ax.tick_params(which="major", width=AXIS_LW, length=3, labelsize=6.5)
            ax.tick_params(axis="x", top=False)
        for ax in axes[len(groups):]:
            ax.set_visible(False)
        for row in range(nrow):
            axes[row * ncol].set_ylabel("Porendurchmesser [nm]", fontsize=8)
        handles = [Line2D([], [], color=c, marker="o" if k == "d" else "D", ms=4.5, lw=1.1, label=n)
                   for k, (n, c, _) in methods.items()]
        handles += [Line2D([], [], color="0.3", ls="--", lw=0.8, label="Wert in der Gesamtschau"),
                    Line2D([], [], color="0.3", marker="o", mfc="none", ls="none", ms=4.5, label="nicht belastbar")]
        fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=6.5, frameon=False)
        save_figure(fig, result / "Doppelaufnahmen_Einzelwerte")
    return dup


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
    # Within a field, only usable images are averaged; a field is usable if at least one image is.
    has_ok = table.groupby("Feld").QC.transform(lambda q: (q == "ok").any())
    used = table[(table.QC == "ok") | ~has_ok]
    plot_duplicates(table, result)
    fields = (used.groupby("Feld")
              .agg(Batch=("Gruppe", "first"), Konzentration=("Konzentration", "first"), QC=("QC", "first"),
                   Bilder=("Bild", lambda s: " + ".join(Path(n).name for n in s)),
                   pixel_size_nm=("pixel_size_nm", "mean"),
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
    # Only the linear comparison figure is produced (plot_method kept for optional use).
    if np.isfinite(fields["lt_nm"]).any():
        plot_comparison(fields, result)
        plot_threshold_spread(fields, result)
    pd.set_option("display.width", 250)
    print(fields.round(2).to_string(index=False))
    print(summary.round(2).to_string())
    return fields, summary


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        dissertation_figure()
