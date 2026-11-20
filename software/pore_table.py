"""Pore size per image as an Excel table: mean, median and maximum, HyPoPy and local thickness.

For every image of a batch_unthresholded.py run the stored segmentation is reproduced (stored
preprocessing, loose and restrictive threshold, legacy cleanup), as in random_crops.py. Over the
pore pixels of each mask:
  HyPoPy (EDM)     mean   = 6 x mean(EDM - 0.5 px) (edge-corrected wall distance, exact 2R for
                            circular pores; hypopy_publication/edge_correction.py)
                   median = 6 x median(EDM - 0.5 px) (same factor; exact only for the mean)
                   max    = 2 x max EDM = diameter of the largest inscribed circle
                            (legacy max_pore_diameter)
  Local thickness  mean / median / max of the local-thickness diameter (area-weighted);
                   its max is the largest inscribed circle as well, i.e. equal to HyPoPy max
Each value is given per threshold and as the mean of both thresholds (as the reported image value).

Output: RESULT/Porengroesse_pro_Bild.xlsx
  Sheet "Pro Bild"      mean of both thresholds, both methods
  Sheet "Pro Schwelle"  loose and restrictive separately, porosity per threshold
  Sheet "Methodik"      definitions above

Run: start the file directly (VS Code "Run", double-click) -> newest Porenanalyse_* result folder
     and the default image folder (manual_thresholds.DEFAULT_SOURCE);
     or .venv\\Scripts\\python.exe software\\pore_table.py RESULT_FOLDER SOURCE_FOLDER
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from hypopy_publication.calibration import read_calibration
from batch_unthresholded import prepare_processed, pore_mask, PORES_BRIGHT
from batch_figure import CASE_LABELS, EXCLUDE, concentration
import local_thickness as lt
from hypopy_publication.edge_correction import wall_distance

THRESHOLDS = (("lose", "low"), ("restriktiv", "high"))
STATS = ("Mittelwert", "Median", "Max")
METHODS = ("HyPoPy", "LocalThickness")


def image_values(image, row, px_um):
    """{(method, stat, threshold): nm} and porosity per threshold."""
    bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
    to_nm = px_um * 1000
    values, porosity = {}, {}
    for label, column in THRESHOLDS:
        mask = pore_mask(image, row[column], bright)
        porosity[label] = mask.mean()
        if not mask.any():
            values.update({(m, s, label): np.nan for m in METHODS for s in STATS})
            continue
        edm = ndi.distance_transform_edt(mask)[mask]
        wall = wall_distance(edm)  # HyPoPy standard: EDM - 0.5 px
        thick = lt.local_thickness(mask)[mask].astype(float)  # float32 map; float64 for clean rounding
        values.update({("HyPoPy", "Mittelwert", label): 6 * wall.mean() * to_nm,
                       ("HyPoPy", "Median", label): 6 * np.median(wall) * to_nm,
                       ("HyPoPy", "Max", label): 2 * edm.max() * to_nm,
                       ("LocalThickness", "Mittelwert", label): thick.mean() * to_nm,
                       ("LocalThickness", "Median", label): np.median(thick) * to_nm,
                       ("LocalThickness", "Max", label): thick.max() * to_nm})
    return values, porosity


def main(result, source):
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    per_image, per_threshold = [], []
    for _, row in table.sort_values("Bild").iterrows():
        path = source / row.Bild
        if not path.exists():
            print(f"übersprungen (nicht mehr im Auswertungsordner): {row.Bild}", flush=True)
            continue
        (px_um, _), _ = read_calibration(path)
        values, porosity = image_values(prepare_processed(path, row), row, px_um)
        key = f"{row.Gruppe} {concentration(path.name)}"
        qc = row.QC if "QC" in row and pd.notna(row.QC) else EXCLUDE.get(path.name, "ok")
        info = {"Bild": path.name, "Fall": CASE_LABELS.get(key, key).replace("\n", " "),
                "QC": qc, "Pixelgroesse_nm": px_um * 1000}
        rec = dict(info)
        for m in METHODS:
            for s in STATS:
                rec[f"{m}_{s}_nm"] = (values[(m, s, "lose")] + values[(m, s, "restriktiv")]) / 2
        rec["Porenanteil_%"] = 100 * (porosity["lose"] + porosity["restriktiv"]) / 2
        per_image.append(rec)
        for label, column in THRESHOLDS:
            rec = {**info, "Schwelle": label, "Schwellenwert": row[column], "Porenanteil_%": 100 * porosity[label]}
            rec.update({f"{m}_{s}_nm": values[(m, s, label)] for m in METHODS for s in STATS})
            per_threshold.append(rec)
        check = per_image[-1]["HyPoPy_Mittelwert_nm"] / (row.pore_diameter_um * 1000) - 1
        print(f"{per_image[-1]['Fall']:24s} {path.name:32s} HyPoPy {per_image[-1]['HyPoPy_Mittelwert_nm']:7.1f} nm "
              f"(Bericht {row.pore_diameter_um * 1000:7.1f})   LT {per_image[-1]['LocalThickness_Mittelwert_nm']:7.1f} nm",
              flush=True)
        if abs(check) > 0.01:
            print(f"      Achtung: HyPoPy-Mittelwert weicht {100 * check:+.1f} % vom gespeicherten Wert ab", flush=True)
    per_image, per_threshold = pd.DataFrame(per_image), pd.DataFrame(per_threshold)
    methods = pd.DataFrame({"Spalte": ["HyPoPy_Mittelwert_nm", "HyPoPy_Median_nm", "HyPoPy_Max_nm",
                                       "LocalThickness_Mittelwert_nm", "LocalThickness_Median_nm",
                                       "LocalThickness_Max_nm", "Pro Bild", "Grundlage"],
                            "Definition": [
                                "6 x mittlerer Wandabstand (EDM - 0,5 px) der Porenpixel (HyPoPy-Wert; exakt 2R für Kreisporen)",
                                "6 x Median des Wandabstands (EDM - 0,5 px) (gleicher Faktor; nur für den Mittelwert exakt)",
                                "2 x maximale EDM = Durchmesser des größten einbeschriebenen Kreises",
                                "Mittelwert des Local-Thickness-Durchmessers der Porenpixel (flächengewichtet)",
                                "Median des Local-Thickness-Durchmessers",
                                "Maximum des Local-Thickness-Durchmessers = größter einbeschriebener Kreis "
                                "(daher gleich HyPoPy_Max)",
                                "Mittelwert aus loser und restriktiver Schwelle (wie der berichtete Bildwert)",
                                "gespeicherte Schwellen und Vorverarbeitung aus Zusammenfassung_unthresholded.csv; "
                                "QC != ok: Bildfeld nicht belastbar"]})
    out = result / "Porengroesse_pro_Bild.xlsx"
    with pd.ExcelWriter(out) as writer:
        for name, frame in (("Pro Bild", per_image), ("Pro Schwelle", per_threshold), ("Methodik", methods)):
            frame.round(2).to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            for col in sheet.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                sheet.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 90)
    print("Exported:", out)
    return per_image


if __name__ == "__main__":
    from batch_unthresholded import latest_result
    from manual_thresholds import resolve_source
    args = sys.argv[1:]
    result = Path(args[0]) if args else latest_result()
    source = resolve_source(args[1] if len(args) > 1 else None)
    print(f"Ergebnisordner: {result}\nBildordner:     {source}", flush=True)
    main(result, source)
