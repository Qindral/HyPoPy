"""Lyophilisation vs. critical-point drying (CPT): HyPoPy comparison of 20mg_50nm.

Reads the SEM archive read-only, documents per-image selection decisions and
runs the HyPoPy publication workflow on the evaluable images only.

Run: .venv\\Scripts\\python.exe publication\\lyo_cpt\\lyo_cpt_analysis.py [output_folder]
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "software"), str(ROOT)]  # package moved to software/ in the repo reorganisation

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from hypopy_publication.workflow import run_batch
from hypopy_publication.calibration import read_calibration
sys.path.insert(0, str(Path(__file__).resolve().parent))
from granulometry import opening_curve, quantile_width

SOURCE = Path(r"H:\Daten Promotion Sicherung\SEM")
HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\HyPoPy Results")
DATA_BAR_ROWS = 70  # FEI data bar: rows 1024-1093 in the 1536x1094 Lyo images
SIGMA_PX = 1.0      # light denoising before thresholding, identical for all images

# Scale groups: pores are only comparable within a pixel-size class, because the
# smallest resolvable void and the field of view both scale with magnification.
GROUPS = {
    "Lyo 1.5-2.5k x (108-180 nm/px)": "Lyo_overview",
    "CPT 80k x (3.4 nm/px)": "CPT_80kx",
    "CPT 350k x (0.77 nm/px)": "CPT_350kx",
}

# Every archive image of 20mg_50nm; decision and reason documented per file.
# Duplicate fields were identified by FFT cross-correlation (r >= 0.80 at zero
# shift) and the scan with the better noise-robust SNR was kept.
SELECTION = [
    # --- Lyophilisation -------------------------------------------------------
    ("Lyophilisation/20mg_50nm_bulk_1500kx_001.tif", None, "bulk", "Duplikat von bulk_1500x_003 (r=0,85); Feld ausgeschlossen, s. dort"),
    ("Lyophilisation/20mg_50nm_bulk_1500x_003.tif", None, "bulk", "kollabierte Lamellen statt offenem Porennetz; Otsu-Maske verschmilzt Wandflächen zu Riesenpore (QC large_connected_region)"),
    ("Lyophilisation/20mg_50nm_bulk_1500x_012.tif", "Lyo_overview", "bulk", "Übersicht, offenes Porennetz, Segmentierung visuell geprüft"),
    ("Lyophilisation/20mg_50nm_bulk_2500x_009.tif", "Lyo_overview", "bulk", "Übersicht, offenes Porennetz; Einschränkung: glatte Wand rechts teilweise als Pore (< QC-Grenze)"),
    ("Lyophilisation/20mg_50nm_bulk_2500x_011.tif", None, "bulk", "großflächige Wand: Oberflächenrauheit erzeugt Pseudo-Poren, tiefe Wand als Riesenpore (QC large_connected_region)"),
    ("Lyophilisation/20mg_50nm_inj_1500x_001.tif", "Lyo_overview", "inj", "Übersicht, offenes Porennetz, Segmentierung visuell geprüft"),
    ("Lyophilisation/20mg_50nm_inj_2kx_005.tif", "Lyo_overview", "inj", "Übersicht, offenes Porennetz, Segmentierung visuell geprüft"),
    ("Lyophilisation/20mg_50nm_bulk_5kx_005.tif", None, "bulk", "Bildfeld 83 µm: nur wenige, großteils angeschnittene Poren"),
    ("Lyophilisation/20mg_50nm_bulk_6500kx_007.tif", None, "bulk", "kollabierte Wandfragmente/Bakterien, kein Porennetz"),
    ("Lyophilisation/20mg_50nm_bulk_8kx_004.tif", None, "bulk", "Bildfeld 52 µm < Porengröße; einzelne Wände"),
    ("Lyophilisation/20mg_50nm_bulk_8kx_008.tif", None, "bulk", "Bakterienhaufen dominiert; Bildfeld < Porengröße"),
    ("Lyophilisation/20mg_50nm_bulk_8kx_013.tif", None, "bulk", "Bildfeld 52 µm: nur Stege, Poren angeschnitten"),
    ("Lyophilisation/20mg_50nm_bulk_10kx_002.tif", None, "bulk", "Bildfeld 41 µm < Porengröße; Wände/Bakterien"),
    ("Lyophilisation/20mg_50nm_bulk_10kx_006.tif", None, "bulk", "Bildfeld 41 µm < Porengröße; Wände/Bakterien"),
    ("Lyophilisation/20mg_50nm_bulk_10kx_010.tif", None, "bulk", "Bildfeld 41 µm < Porengröße; Aufladung (1,2 % gesättigt)"),
    ("Lyophilisation/20mg_50nm_inj_10kx_003.tif", None, "inj", "Bakterienhaufen in Pore; Bildfeld < Porengröße"),
    ("Lyophilisation/20mg_50nm_inj_10kx_004.tif", None, "inj", "Bakterienhaufen dominiert; Bildfeld < Porengröße"),
    ("Lyophilisation/20mg_50nm_inj_6500x_002.tif", None, "inj", "Bakterienhaufen dominiert; Aufladung (1,6 % gesättigt)"),
    ("Lyophilisation/20mg_50nm_bulk_8kx_013_lyo.png", None, "bulk", "abgeleitete Datei (PNG, eingebrannte Skala, unkalibriert)"),
    ("Lyophilisation/20mg_50nm_bulk_1500kx_001_lyo.png", None, "bulk", "abgeleitete Datei (PNG, eingebrannte Skala, unkalibriert)"),
    ("Lyophilisation/20mg_50nm_bulk_1500x_012_lyo.png", None, "bulk", "abgeleitete Datei (PNG, eingebrannte Skala, unkalibriert)"),
    ("Lyophilisation/20mg_50nm_inj_1500x_001_Cutout.png", None, "inj", "abgeleiteter Ausschnitt, unkalibriert"),
    ("Lyophilisation/20mg_50nm_inj_1500x_001_Cutout.tif", None, "inj", "abgeleiteter Ausschnitt, unkalibriert"),
    # --- CPT ------------------------------------------------------------------
    ("CPT/2026_02-02/20mg_50nm_80kx_001.tif", "CPT_80kx", None, "Netzwerk aufgelöst, Bildfeld 5,2 µm"),
    ("CPT/2026_02-02/20mg_50nm_80kx_002.tif", None, None, "Duplikat von 80kx_001 (r=0,86); geringeres SNR"),
    ("CPT/2026_02-02/20mg_50nm_80kx_015.tif", "CPT_80kx", None, "Netzwerk aufgelöst, Bildfeld 5,2 µm"),
    ("CPT/2026_02-02/20mg_50nm_80kx_016.tif", None, None, "Duplikat von 80kx_015 (r=0,91); geringeres SNR"),
    ("CPT/2026_02-02/20mg_50nm_350kx_007.tif", "CPT_350kx", None, "Einzelfasern aufgelöst"),
    ("CPT/2026_02-02/20mg_50nm_350kx_008.tif", None, None, "Duplikat von 350kx_007 (r=0,94); geringeres SNR"),
    ("CPT/2026_02-02/20mg_50nm_350kx_011.tif", "CPT_350kx", None, "Einzelfasern aufgelöst"),
    ("CPT/2026_02-02/20mg_50nm_350kx_012.tif", None, None, "Duplikat von 350kx_011 (r=0,95); geringeres SNR"),
    ("CPT/2026_02-02/20mg_50nm_500kx_009.tif", None, None, "unscharf (geringster Strukturkontrast, SNR 0,49)"),
    ("CPT/2026_02-02/20mg_50nm_500kx_010.tif", None, None, "Duplikat von 500kx_009; unscharf"),
    ("CPT/2026_02-02/20mg_50nm_500kx_013.tif", None, None, "unscharf (SNR 0,59)"),
    ("CPT/2026_02-02/20mg_50nm_500kx_014.tif", None, None, "Duplikat von 500kx_013; unscharf"),
    ("CPT/2026_02-02/20mg_50nm_40kx_020.tif", None, None, "5,4 nm/px: Fasern nur 2-3 px; Aggregate und Kanten"),
    ("CPT/2026_02-02/20mg_50nm_50kx_019.tif", None, None, "Duplikat von 40kx_020 (r=0,82)"),
    ("CPT/2026_02-02/20mg_50nm_20kx_017.tif", None, None, "13,5 nm/px: Fasern nicht aufgelöst; SNR 0,42"),
    ("CPT/2026_02-02/20mg_50nm_20kx_018.tif", None, None, "Duplikat von 20kx_017; Fasern nicht aufgelöst"),
]


def void_mask(path, crop):
    """Same crop, smoothing and Otsu threshold (dark = void) that HyPoPy applies."""
    raw = np.array(Image.open(path)).astype(float)
    if crop:
        raw = raw[:-crop]
    smooth = ndi.gaussian_filter(raw, SIGMA_PX)
    tmin, tmax = float(raw.min()), float(threshold_otsu(smooth))
    return (smooth >= tmin) & (smooth <= tmax), tmin, tmax


def build_entries():
    """Pass 1: threshold + granulometry; pass 2 settings with a data-derived footprint.

    The automatic knee footprint (15 px) cut large pores into straight-edged
    tiles. The peak footprint is therefore fixed per scale group to the odd
    integer nearest the group's median granulometric d50 in pixels, i.e. peaks
    closer than about one typical pore width are merged.
    """
    rows, analysed = [], []
    label = {v: k for k, v in GROUPS.items()}
    for relative, group, sample, reason in SELECTION:
        path = SOURCE / relative
        method = "Lyo" if relative.startswith("Lyophilisation") else "CPT"
        row = {"method": method, "file": path.name, "relative_path": relative,
               "decision": "analysiert" if group else "ausgeschlossen", "group": label.get(group, ""),
               "sample": f"Lyo_{sample}" if sample else "", "reason": reason}
        if group:
            with Image.open(path) as image:
                crop = DATA_BAR_ROWS if image.size[1] == 1094 else 0
            pixel_size, _ = read_calibration(path)
            void, tmin, tmax = void_mask(path, crop)
            d, f = opening_curve(void, pixel_size[0])
            row.update(threshold_min=tmin, threshold_otsu=tmax, crop_bottom_px=crop,
                       pixel_size_nm=pixel_size[0] * 1000, void_fraction=float(void.mean()),
                       **{f"d{int(q * 100)}_nm": quantile_width(d, f, q) for q in (0.1, 0.5, 0.9)})
            row["d50_px"] = row["d50_nm"] / row["pixel_size_nm"]
            analysed.append((row, d, f))
        rows.append(row)
    selection = pd.DataFrame(rows)
    footprints = {}
    for group, part in selection[selection.decision == "analysiert"].groupby("group"):
        footprints[group] = int(2 * round((part.d50_px.median() - 1) / 2) + 1)
    selection["peak_footprint_px"] = selection.group.map(footprints)
    entries = []
    for row, _, _ in analysed:
        settings = {"threshold_min": row["threshold_min"], "threshold_max": row["threshold_otsu"],
                    "threshold_mode": "range", "gaussian_sigma_px": SIGMA_PX, "min_area_px": 9,
                    "exclude_border": True, "cleanup": False, "crop_bottom_px": row["crop_bottom_px"],
                    "peak_footprint_px": footprints[row["group"]],
                    "sensitivity_percent": [-10, -5, 0, 5, 10]}
        entries.append({"path": str(SOURCE / row["relative_path"]), "condition": row["group"],
                        "sample": row["sample"] or None, "settings": settings})
    curves = pd.concat([pd.DataFrame({"file": r["file"], "group": r["group"], "diameter_nm": d,
                                      "cumulative_area_fraction": f}) for r, d, f in analysed])
    return entries, selection, curves


def main(output):
    entries, selection, curves = build_entries()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    selection.to_csv(OUTPUT_ROOT / "Image_Selection.csv", index=False, encoding="utf-8-sig")
    curves.to_csv(OUTPUT_ROOT / "Granulometry_Curves.csv", index=False, encoding="utf-8-sig")
    result = run_batch(entries, output, figures=True, progress=lambda m: print(m, flush=True))
    cols = ["Condition", "Sample", "Image", "N_detected", "N_pores", "pore_density_um2",
            "median_equivalent_diameter_nm", "area_fraction_retained", "resolved_peak_footprint_px", "QC_flags"]
    print(result["images"][cols].to_string(index=False))
    return result


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT_ROOT / "Alternative_HyPoPy_Run")
