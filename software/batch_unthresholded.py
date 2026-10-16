"""Batch version of UI2's "unthresholded analysis" (Analysis_neu.process_unthresholded_file).

Two pore-size methods are computed on the same cleaned loose and restrictive masks;
both use the Euclidean distance map (EDM) directly, without watershed:
  * HyPoPy (EDM): average pore = 6 x mean distance-to-wall of all pore pixels
    (exact 2R for circular pores), mean of both thresholds (legacy result)
  * Local thickness / maximal inscribed sphere (Hildebrand & Rüegsegger 1997,
    local_thickness.py): area-weighted mean and median diameter of the largest
    disk containing each pore pixel, mean of both thresholds
HyPoPy's watershed is only used by the legacy code for its pore count and figures.

Thresholds: manual per image (manual_thresholds.py -> thresholds=...), as used by
run_pore_pipeline.py. Without them, the earlier rule transfers one manually tuned
reference image as ratios to each image's Otsu threshold. Reference:
20mg_50nm_350kx_011.tif, low (loose) = 30416, high (restrictive) = 22930,
Otsu = 24360 -> loose = 1.249 x Otsu, restrictive = 0.941 x Otsu.

Before the unchanged legacy analysis runs, each image is converted to grayscale
(RGB luminance) and the FEI data bar (rows >= 1024 in 1536x1094 frames) is
removed. Calibration is read from the original TIFF with the legacy reader and
checked against hypopy_publication.calibration before it is passed on.

Run: .venv\\Scripts\\python.exe software\\batch_unthresholded.py          (curated SEM Dis_images list)
     .venv\\Scripts\\python.exe software\\batch_unthresholded.py FOLDER   (every TIFF below FOLDER;
                                                                      batch = first subfolder)
"""
from datetime import datetime
from pathlib import Path
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")  # legacy code calls plt.show(); keep it non-blocking
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from PIL import Image
from skimage.filters import threshold_otsu
import Analysis_neu
from hypopy_publication.results_path import DEFAULT_RESULTS_ROOT
from hypopy_publication.calibration import read_calibration
import local_thickness as lt
import preprocessing

extract_scale_info = Analysis_neu.extract_scale_info

SOURCE = Path(r"E:\PhD Data Analysis\SPT 2025 II\SEM Dis_images")
REF_LOW, REF_HIGH, REF_OTSU = 30416, 22930, 24360
LOOSE_RATIO, STRICT_RATIO = REF_LOW / REF_OTSU, REF_HIGH / REF_OTSU
PORES_BRIGHT = False  # dark pores, as in the reference analysis

# Image type and decision per file (documented in the summary table).
IMAGES = {
    "20mg_50nm_350kx_011.tif": ("Netzwerk", "Referenzbild der manuellen Schwellen"),
    "20mg_350nm_80kx_006.tif": ("Netzwerk", ""),
    "20mg_50nm_80kx_001.tif": ("Netzwerk", ""),
    "42mg_50nm_100kx_001.tif": ("Netzwerk", ""),
    "42mg_50nm_100kx_008.tif": ("Netzwerk", ""),
    "40_0_50000x_05.tif": ("Netzwerk", "heterogen: dichte Aggregate neben offenem Netz"),
    "40_0_100000x_06.tif": (None, "unscharf; Netzstruktur nicht aufgelöst"),
    "1000nm_20kx_003.tif": ("Partikelpackung", "Poren = Zwischenräume zwischen Kugeln"),
    "500nm_T1_02.tif": ("Partikelpackung", "Poren = Zwischenräume zwischen Kugeln"),
    "100nm_T1_03.tif": ("Partikelpackung", "Poren = Zwischenräume zwischen Kugeln"),
    "50nm_T2_02.tif": ("Partikelpackung", "Poren = Zwischenräume zwischen Kugeln"),
    "Latex particle_Cpad_T2_200nm_001.tif": ("Partikelpackung", "RGB -> Graustufen"),
    "Latex particle_T2_20nm_006.tif": ("Partikelpackung", "RGB -> Graustufen"),
    "20_0_250x_01.tif": (None, "Übersicht 250x (1,08 µm/px): Bruchfläche, keine Poren auflösbar"),
    "20_0_250x_02.tif": (None, "2500x (108 nm/px): Oberflächentextur, Netz nicht aufgelöst"),
    "42mg_100nm_150x_001.tif": (None, "Übersicht 150x (1,79 µm/px): Bruchfläche, keine Poren auflösbar"),
}


def prepare(path):
    """Grayscale, data bar removed; same intensity units as the file."""
    with Image.open(path) as img:
        raw = np.array(img)
    if raw.ndim == 3:
        raw = np.dot(raw[..., :3].astype(float), [0.2126, 0.7152, 0.0722]).round().astype(np.uint8)
    crop = raw.shape[0] - 1024 if raw.shape == (1094, 1536) else 0
    return (raw[:-crop] if crop else raw), crop


class _PreparedImages:
    """Stand-in for PIL.Image inside Analysis_neu: open() returns the prepared array."""

    def __init__(self, arrays):
        self.arrays = arrays

    def open(self, path):
        return Image.fromarray(self.arrays[os.path.normcase(os.path.abspath(path))])

    def __getattr__(self, name):
        return getattr(Image, name)


IGNORED_FOLDERS = {"obsolete"}


def discover(folder):
    """Every TIFF below folder; group = first subfolder. Uncalibrated files are skipped.
    Folders named "obsolete" or starting with "_" (repeated exposures, zooms kept for
    reference) stay on disk but are ignored by the analysis."""
    images = {}
    for path in sorted(Path(folder).rglob("*.tif*")):
        relative = path.relative_to(folder)
        if any(part.startswith("_") or part.lower() in IGNORED_FOLDERS for part in relative.parts[:-1]):
            continue
        group = relative.parts[0] if len(relative.parts) > 1 else "Ordner"
        scale, _ = read_calibration(path)
        images[str(relative)] = (group, "") if scale else (None, "keine Kalibrierung (abgeleitete Datei?)")
    return images


def prepare_processed(path, row):
    """Prepared image with the preprocessing recorded in a summary row (none for older runs)."""
    image, _ = prepare(path)
    params = preprocessing.params_from(row)
    return preprocessing.apply(image, **params) if preprocessing.is_active(params) else image


def pore_mask(image, threshold, bright):
    """The cleaned mask HyPoPy computes its EDM on for this threshold."""
    return Analysis_neu._cleanup_binary(Analysis_neu.threshold_single_mask(image, threshold, bright)).astype(bool)


def local_thickness_columns(image, low, high, bright, px_um):
    """Local thickness (maximal inscribed sphere) at both thresholds; reported value = mean of both."""
    values = {}
    for label, threshold in (("lose", low), ("restriktiv", high)):
        mask = pore_mask(image, threshold, bright)
        values[f"lt_mean_{label}_nm"], values[f"lt_median_{label}_nm"] = lt.summary(lt.local_thickness(mask), mask, px_um)
    values["lt_mean_nm"] = (values["lt_mean_lose_nm"] + values["lt_mean_restriktiv_nm"]) / 2
    values["lt_median_nm"] = (values["lt_median_lose_nm"] + values["lt_median_restriktiv_nm"]) / 2
    return values


def add_local_thickness(result, source):
    """Add local-thickness columns to an existing run (same stored thresholds, no legacy rerun)."""
    result, source = Path(result), Path(source)
    summary_csv = result / "Zusammenfassung_unthresholded.csv"
    table = pd.read_csv(summary_csv)
    for i, row in table[table.Gruppe != "ausgeschlossen"].iterrows():
        path = source / row.Bild
        image = prepare_processed(path, row)
        (px_um, _), _ = read_calibration(path)
        bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
        for key, value in local_thickness_columns(image, row.low, row.high, bright, px_um).items():
            table.loc[i, key] = value
        print(f"Local Thickness: {row.Bild}", flush=True)
    table.to_csv(summary_csv, index=False, encoding="utf-8-sig")


def latest_result(prefix="Porenanalyse_", root=DEFAULT_RESULTS_ROOT):
    """Newest result folder (timestamp at the end of its name) that has a summary table."""
    runs = [p for p in Path(root).glob(f"{prefix}*") if (p / "Zusammenfassung_unthresholded.csv").exists()]
    if not runs:
        raise FileNotFoundError(f"Kein Ergebnisordner {prefix}* mit Zusammenfassung_unthresholded.csv in {root}")
    return max(runs, key=lambda p: p.name[-15:])


def main(source=SOURCE, images=IMAGES, prefix="Unthresholded_Batch", thresholds=None):
    """thresholds: {image: {low, high, pores_bright, Status, Grund}} from manual_thresholds.py.
    Without it, the earlier Otsu-ratio rule is used (curated SEM Dis_images list)."""
    source = Path(source)
    if thresholds is not None:
        missing = [n for n, (g, _) in images.items() if g and n not in thresholds]
        if missing:
            raise ValueError(f"Keine manuellen Schwellen für {len(missing)} Bilder, z. B. {missing[:3]}")
    out = DEFAULT_RESULTS_ROOT / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    rows, prepared = [], {}
    for name, (group, note) in images.items():
        path = source / name
        row = {"Bild": name, "Gruppe": group or "ausgeschlossen", "Hinweis": note}
        if group:
            image, crop = prepare(path)
            if thresholds is not None:
                # Preprocessing stored with the thresholds; thresholds refer to the processed image.
                params = preprocessing.params_from(thresholds[name])
                image = preprocessing.apply(image, **params) if preprocessing.is_active(params) else image
                row.update(**params, vv_reihenfolge=preprocessing.ORDER if preprocessing.is_active(params) else "")
            otsu = float(threshold_otsu(image.astype(float)))
            if thresholds is not None:
                t = thresholds[name]
                low, high, bright = t["low"], t["high"], t["pores_bright"]
                qc = "ok" if t["Status"] == "belastbar" else (t["Grund"] or "manuell als nicht belastbar markiert")
                row.update(Schwellen="manuell", QC=qc)
            else:
                low, high, bright = int(round(LOOSE_RATIO * otsu)), int(round(STRICT_RATIO * otsu)), PORES_BRIGHT
                row.update(Schwellen="Otsu-Verhältnis")
            # Calibration must come from the ORIGINAL file: the legacy FEI reader also
            # uses Image.open, and without FEI tags it silently falls back to display DPI.
            scale = extract_scale_info(str(path))
            (px_um, _), cal_source = read_calibration(path)
            if not np.isclose(1 / scale[0], px_um, rtol=1e-6) or scale[0] != scale[1]:
                raise ValueError(f"{name}: legacy calibration {1 / scale[0]} µm/px != {px_um} µm/px ({cal_source})")
            prepared[os.path.normcase(os.path.abspath(path))] = image
            Analysis_neu.Image = _PreparedImages(prepared)
            Analysis_neu.extract_scale_info = lambda _path, _scale=scale: _scale
            print(f"{name}: otsu={otsu:.0f} low={low} high={high} crop={crop} px={px_um * 1000:.4g} nm", flush=True)
            save = out / path.stem
            save.mkdir()
            try:
                result = Analysis_neu.process_unthresholded_file(
                    str(path), str(save), True, {"low": low, "high": high, "pores_bright": bright})
            finally:
                Analysis_neu.Image, Analysis_neu.extract_scale_info = Image, extract_scale_info
            row.update(otsu=otsu, low=low, high=high, pores_bright=bright, crop_bottom_px=crop,
                       pixel_size_nm=px_um * 1000,
                       Porenanteil_lose=float(Analysis_neu.threshold_single_mask(image, low, bright).mean()),
                       Porenanteil_restriktiv=float(Analysis_neu.threshold_single_mask(image, high, bright).mean()),
                       **local_thickness_columns(image, low, high, bright, px_um), **result)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "Zusammenfassung_unthresholded.csv", index=False, encoding="utf-8-sig")
    cols = ["Bild", "Gruppe", "low", "high", "pore_diameter_value", "pore_diameter_std_value",
            "pore_diameter_unit", "lt_mean_nm", "porosity_percent", "QC"]
    pd.set_option("display.width", 250)
    print(table[[c for c in cols if c in table]].to_string(index=False))
    print("Exported:", out)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        main(folder, discover(folder), f"Unthresholded_{folder.name}")
    else:
        main()
