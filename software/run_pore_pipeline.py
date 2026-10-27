"""Complete pore-size pipeline for a folder of SEM TIFFs in one call.

Steps
  0. manual_thresholds.py    manual loose/restrictive threshold and usability per image
                             (window opens only for images without stored thresholds)
  1. batch_unthresholded.py  per image, on the same masks, both from the EDM (no watershed):
                             HyPoPy (EDM)    = average pore, 6 x mean distance-to-wall (legacy)
                             Local thickness = maximal inscribed sphere per pore pixel,
                                               area-weighted mean (and median)
  2. batch_figure.py         pore size per field and per group; final figure Porengroesse_Vergleich:
                             Lyophilisation / CPT 20 mg/ml / CPT 42 mg/ml, HyPoPy and local thickness
                             (mean ± SD), linear nm axis with a break
  3. batch_crops.py          one example per case (batch_crops.EXAMPLES), 4 PNGs each: without and
                             with preprocessing, both threshold contours, contours + circle of
                             the image's HyPoPy pore diameter
     pore_table.py           Porengroesse_pro_Bild.xlsx: per image mean, median and max pore size,
                             HyPoPy and local thickness (per threshold and mean of both)
  4. random_crops.py         OPTIONAL (--random-crops): within-image variability, N random windows of
                             a fixed area fraction per image on the same segmentation; statistics
                             (mean, SD, CV, 95 % range) per image, both methods

Usage
  .venv\\Scripts\\python.exe software\\run_pore_pipeline.py "E:\\Daten Promotion Sicherung\\SEM Hydrogel\\Quantitative Auswertung"
  --edit-thresholds   revisit every image in the threshold window (not only new ones)
  --thresholds FILE   threshold CSV (default: HyPoPy Results\\Schwellen_<Ordner>.csv)
  --result FOLDER     skip steps 0-1 and rebuild figures, tables and crops of an earlier run
                      (local thickness is added with the stored thresholds if it is missing)
  --no-crops          skip step 3
  --no-table          skip the Excel table per image
  --random-crops      run step 4 (default 1000 windows of 10 % image area; ~10 s per image)
  --crop-n N          number of random windows per image (default 1000)
  --crop-fraction F   window area as fraction of the image area (default 0.1)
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
import random_crops
import pore_table


def fmt_pm(mean, sd):
    sd = 0.0 if sd != sd else sd
    if mean >= 1000:
        return f"{mean / 1000:.1f} ± {sd / 1000:.1f} µm".replace(".", ",")
    return f"{mean:.0f} ± {sd:.0f} nm"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?",
                        help=f"Folder with SEM TIFFs, subfolders = batches (default: {manual_thresholds.DEFAULT_SOURCE})")
    parser.add_argument("--thresholds", type=Path, help="Threshold CSV from manual_thresholds.py")
    parser.add_argument("--edit-thresholds", action="store_true", help="Revisit all images in the threshold window")
    parser.add_argument("--result", type=Path, help="Existing result folder: skip thresholds and analysis")
    parser.add_argument("--no-crops", action="store_true", help="Do not create the pore crops")
    parser.add_argument("--no-table", action="store_true", help="Do not write the Excel table per image")
    parser.add_argument("--random-crops", action="store_true", help="Within-image variability from random windows")
    parser.add_argument("--crop-n", type=int, default=1000, help="Random windows per image (default 1000)")
    parser.add_argument("--crop-fraction", type=float, default=0.1, help="Window area fraction (default 0.1)")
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
        print("[3/3] Beispielbilder (Lyophilisation, CPT 20, CPT 42: je 4 PNG) ...", flush=True)
        batch_crops.examples(result, args.source)

    if not args.no_table:
        print("      Excel-Tabelle pro Bild (Mittelwert, Median, Max; HyPoPy und Local Thickness) ...", flush=True)
        pore_table.main(result, args.source)

    if args.random_crops:
        print(f"[4] Zufallsausschnitte: {args.crop_n} Fenster à {args.crop_fraction:.0%} der Bildfläche pro Bild ...",
              flush=True)
        random_crops.main(result, args.source, args.crop_n, args.crop_fraction)

    print("\n=== Porengröße (belastbare Bildfelder, Mittelwert ± SD über Bildfelder) ===")
    comparison = batch_unthresholded.pd.read_csv(result / "Porengroesse_Vergleich.csv")
    for case, part in comparison.groupby("Fall", sort=False):
        values = "   ".join(f"{r.Methode.split(' (')[0]}: {fmt_pm(r.Mittelwert_nm, r.SD_nm)}"
                           for r in part.itertuples())
        print(f"{case:15s} n = {int(part.n_Bildfelder.iloc[0]):2d}   {values}")
    excluded = int((fields.QC != "ok").sum())
    if excluded:
        print(f"({excluded} Bildfelder nicht belastbar und nicht in den Mittelwerten; Gründe in Porengroesse_pro_Bildfeld.csv)")
    print(f"\nErgebnisse: {result}")
    print("  Porengroesse_Vergleich.pdf/.svg/.png       finale Grafik: beide Methoden, unterbrochene y-Achse")
    print("  Porengroesse_Vergleich.csv                 Mittelwert ± SD pro Fall und Methode")
    print("  Porengroesse_pro_Gruppe.csv / _pro_Bildfeld.csv")
    if not args.no_crops:
        print("  Beispiele/<Fall>/                          je 4 PNG: ohne/mit Vorverarbeitung, Konturen, Konturen + Porengröße")
    if not args.no_table:
        print("  Porengroesse_pro_Bild.xlsx                 pro Bild: Mittelwert, Median, Max beider Methoden")
    if args.random_crops:
        print("  Zufallsausschnitte/                        Statistik pro Bild, alle Fensterwerte, Grafik")
    print(f"Dauer: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
