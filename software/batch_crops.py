"""Detail crop per image of a batch_unthresholded.py run: SEM | EDM | local thickness.

Shown is the central third of the analysed field at the midpoint threshold
((low + high) / 2), on the same cleaned mask HyPoPy computes its EDM on:
  * EDM: 2 x distance of each pore pixel to the nearest wall; HyPoPy's average
    pore is 6 x the mean distance over all pore pixels (no watershed)
  * Local thickness (maximal inscribed sphere): diameter of the largest disk in
    the pore space that contains the pixel
Both maps share one colour scale (diameter). The reported values in the title
are the image results (mean of loose and restrictive threshold).

Run: .venv\\Scripts\\python.exe software\\batch_crops.py RESULT_FOLDER SOURCE_FOLDER
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy import ndimage as ndi
from hypopy_publication.plotting import STYLE, save_figure
from hypopy_publication.calibration import read_calibration
from batch_unthresholded import prepare, pore_mask, PORES_BRIGHT
from batch_figure import EXCLUDE, concentration
import local_thickness as lt


def scale_bar(ax, width_px, px_um):
    target = width_px * px_um * 0.25
    power = 10 ** np.floor(np.log10(target))
    bar = max(v * power for v in (1, 2, 5) if v * power <= target)
    x1, y = width_px * 0.96, ax.get_ylim()[0] * 0.93
    ax.plot([x1 - bar / px_um, x1], [y, y], color="white", lw=3, solid_capstyle="butt")
    ax.text(x1 - bar / px_um / 2, y * 0.97, f"{bar * 1000:g} nm" if bar < 1 else f"{bar:g} µm",
            color="white", ha="center", va="bottom", fontsize=7,
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1})


def fmt(nm):
    return f"{nm / 1000:.1f} µm".replace(".", ",") if nm >= 1000 else f"{nm:.0f} nm"


def fmt_pm(value, spread):
    if value >= 1000:
        return f"{value / 1000:.1f} ± {spread / 1000:.1f} µm".replace(".", ",")
    return f"{value:.0f} ± {spread:.0f} nm"


def main(result, source):
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    out = result / "Ausschnitte_Poren"
    for _, row in table.iterrows():
        path = source / row.Bild
        image, _ = prepare(path)
        (px_um, _), _ = read_calibration(path)
        bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
        mask = pore_mask(image, (row.low + row.high) / 2.0, bright)
        h, w = image.shape
        sl = (slice(h // 3, h // 3 + h // 3), slice(w // 3, w // 3 + w // 3))
        to_nm = px_um * 1000
        edm_d = 2 * ndi.distance_transform_edt(mask)[sl] * to_nm       # same EDM convention as HyPoPy
        thick = lt.local_thickness(mask)[sl] * to_nm                     # full mask: disks may cross the crop edge
        pores = mask[sl]
        micro = np.nanpercentile(thick[pores], 99) >= 1000 if pores.any() else False
        unit, div = ("µm", 1000.0) if micro else ("nm", 1.0)
        vmax = (np.percentile(thick[pores], 99) if pores.any() else 1.0) / div
        crop = image[sl].astype(float)
        lo, hi = np.percentile(crop, [1, 99])
        gray = np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1)
        qc = row.QC if "QC" in row and pd.notna(row.QC) else EXCLUDE.get(path.name, "ok")
        status = "belastbar" if qc == "ok" else f"nicht belastbar: {qc}"
        group = f"{row.Gruppe} {concentration(path.name)}"
        edm_value = fmt_pm(row.pore_diameter_um * 1000, row.pore_diameter_std_um * 1000)
        if "lt_mean_nm" in row and pd.notna(row.lt_mean_nm):
            lt_value = fmt_pm(row.lt_mean_nm, abs(row.lt_mean_lose_nm - row.lt_mean_restriktiv_nm) / 2)
            lt_text = f"   |   Local Thickness {lt_value} (Median {fmt(row.lt_median_nm)})"
        else:
            lt_text = ""
        with mpl.rc_context(STYLE):
            fig = Figure(figsize=(7.15, 2.45), layout="constrained")
            FigureCanvasAgg(fig)
            axes = fig.subplots(1, 3)
            axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[0].set_title("SEM-Ausschnitt", fontsize=7.5, loc="left")
            for ax, data, title in ((axes[1], edm_d, "EDM: 2 × Abstand zur Wand"),
                                    (axes[2], thick, "Local Thickness (max. Kreis)")):
                ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                im = ax.imshow(np.ma.masked_where(~pores, data / div), cmap="viridis", vmin=0, vmax=vmax,
                               interpolation="nearest")
                ax.set_title(title, fontsize=7.5, loc="left")
            for ax in axes:
                ax.set_axis_off()
                scale_bar(ax, gray.shape[1], px_um)
            fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.85, pad=0.01, label=f"Durchmesser [{unit}]")
            fig.suptitle(f"{group} – {path.stem}   |   EDM {edm_value}{lt_text}   |   {status}", fontsize=7)
            save_figure(fig, out / group.replace(" ", "_") / path.stem)
        print(f"{group:12s} {path.name}", flush=True)
    print("Exported:", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
