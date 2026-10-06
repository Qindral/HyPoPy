"""Complete pore-size pipeline for a folder of SEM TIFFs in one call.

Steps
  0. manual_thresholds.py    manual loose/restrictive threshold and usability per image
                             (window opens only for images without stored thresholds)
  1. batch_unthresholded.py  per image, on the same masks, both from the EDM (no watershed):
                             HyPoPy (EDM)    = average pore, 6 x mean distance-to-wall (legacy)
                             Local thickness = maximal inscribed sphere per pore pixel,
                                               area-weighted mean (and median)
  2. batch_figure.py         pore size per field and per group (drying x concentration),
                             one final figure per method (PDF/SVG/PNG)
  3. batch_crops.py          detail crop per image: SEM | EDM map | local-thickness map

Usage
  .venv\\Scripts\\python.exe software\\run_pore_pipeline.py "E:\\Daten Promotion Sicherung\\SEM\\Auswertungsbilder"
  --edit-thresholds   revisit every image in the threshold window (not only new ones)
  --thresholds FILE   threshold CSV (default: HyPoPy Results\\Schwellen_<Ordner>.csv)
  --result FOLDER     skip steps 0-1 and rebuild figures, tables and crops of an earlier run
                      (local thickness is added with the stored thresholds if it is missing)
  --no-crops          skip step 3
"""
from pathlib import Path
import argparse
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_unthresholded  # sets the non-interactive matplotlib backend first
import batch_figure
import batch_crops
import manual_thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?",
                        help=f"Folder with SEM TIFFs, subfolders = batches (default: {manual_thresholds.DEFAULT_SOURCE})")
    parser.add_argument("--thresholds", type=Path, help="Threshold CSV from manual_thresholds.py")
    parser.add_argument("--edit-thresholds", action="store_true", help="Revisit all images in the threshold window")
    parser.add_argument("--result", type=Path, help="Existing result folder: skip thresholds and analysis")
    parser.add_argument("--no-crops", action="store_true", help="Do not create the pore crops")
    args = parser.parse_args()
    args.source = manual_thresholds.resolve_source(args.source)
    if not args.source.is_dir():
        parser.error(f"Source folder not found: {args.source}")
    start = time.time()

    if args.result:
        result = args.result
        if not (result / "Zusammenfassung_unthresholded.csv").exists():
            parser.error(f"No Zusammenfassung_unthresholded.csv in {result}")
        print(f"[0-1/3] Schwellen und Analyse übersprungen, verwende {result}", flush=True)
        if "lt_mean_nm" not in batch_unthresholded.pd.read_csv(result / "Zusammenfassung_unthresholded.csv"):
            print("      Local Thickness fehlt in diesem Lauf, wird mit den gespeicherten Schwellen ergänzt ...",
                  flush=True)
            batch_unthresholded.add_local_thickness(result, args.source)
    else:
        print("[0/3] Manuelle Schwellen ...", flush=True)
        thresholds, store = manual_thresholds.edit(args.source, args.thresholds, args.edit_thresholds,
                                                   batch_figure.EXCLUDE)
        images = batch_unthresholded.discover(args.source)
        missing = [n for n, (g, _) in images.items() if g and n not in thresholds]
        if missing:
            sys.exit(f"Abbruch: {len(missing)} Bilder ohne bestätigte Schwellen (z. B. {missing[0]}). "
                     f"Skript erneut starten, um fortzufahren; bisherige Eingaben sind in {store} gespeichert.")
        print(f"      {len(thresholds)} Bilder mit Schwellen aus {store}", flush=True)
        print("[1/3] Analyse: HyPoPy (EDM) und Local Thickness ...", flush=True)
        result = batch_unthresholded.main(args.source, images, f"Porenanalyse_{args.source.name}", thresholds)
        shutil.copy2(store, result / "Schwellen_verwendet.csv")

    print("[2/3] Porengröße pro Bildfeld/Gruppe und finale Grafiken ...", flush=True)
    fields, summary = batch_figure.main(result, args.source)

    if args.no_crops:
        print("[3/3] Ausschnitte übersprungen", flush=True)
    else:
        print("[3/3] Ausschnitte mit eingezeichneten Poren ...", flush=True)
        batch_crops.main(result, args.source)

    fmt = batch_figure.fmt
    print("\n=== Porengröße (belastbare Bildfelder) ===")
    print("(je Bildfeld: EDM-Durchschnittspore bzw. mittlere Local Thickness; Gruppe: Median über Bildfelder)")
    print(f"{'Gruppe':12s} {'n':>3s}   {'HyPoPy (EDM)':>12s}   {'Local Thickness':>15s}")
    for group, row in summary.iterrows():
        lt_value = fmt(row.LT_Median_nm) if row.LT_Median_nm == row.LT_Median_nm else "–"
        print(f"{group:12s} {int(row.n_Bildfelder):3d}   {fmt(row.EDM_Median_nm):>12s}   {lt_value:>15s}"
              f"   (Pixel {row.Pixel_nm_min:.3g}–{row.Pixel_nm_max:.3g} nm/px)")
    excluded = int((fields.QC != "ok").sum())
    if excluded:
        print(f"({excluded} Bildfelder nicht belastbar und nicht in den Medianen; Gründe in Porengroesse_pro_Bildfeld.csv)")
    print(f"\nErgebnisse: {result}")
    print("  Porengroesse_EDM.pdf/.svg/.png             finale Grafik HyPoPy (EDM)")
    print("  Porengroesse_LocalThickness.pdf/.svg/.png  finale Grafik Local Thickness")
    print("  Porengroesse_pro_Gruppe.csv / _pro_Bildfeld.csv")
    if not args.no_crops:
        print("  Ausschnitte_Poren\\<Gruppe>\\                 Ausschnitte: SEM | EDM | Local Thickness")
    print(f"Dauer: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
