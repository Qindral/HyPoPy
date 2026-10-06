"""Reproducible, curated Lyo/CPT analysis for the user's SEM folder."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\HyPoPy Results")
MANIFEST = ROOT / "publication" / "lyo_cpt" / "analysis_manifest.json"
OUTPUT = PACKAGE / "Results"
DIAMETER_FLOOR_UM = 0.135
PEAK_SUPPRESSION_UM = 0.405
SMOOTHING_UM = 0.027
SENSITIVITY_PERCENT = [-10, -5, 0, 5, 10]


def main():
    sys.path.insert(0, str(ROOT / "software"))
    from hypopy_publication.calibration import read_calibration
    from hypopy_publication.workflow import load_image, run_batch

    PACKAGE.mkdir(parents=True, exist_ok=True)
    config = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries, audit = [], []
    for item in config["images"]:
        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing original image: {path}")
        pixel_size, source = read_calibration(path)
        if pixel_size is None:
            raise ValueError(f"Cannot calibrate selected comparison image: {path}")
        px_x, px_y = pixel_size
        crop = 70 if "Lyophilisation" in path.parts else 50
        image, original_shape, grayscale_method = load_image(path, crop)
        spacing_yx = (px_y, px_x)
        sigma_px = round(SMOOTHING_UM / math.sqrt(px_x * px_y), 3)
        smooth = gaussian_filter(image.astype(float), sigma=sigma_px)
        threshold = float(threshold_otsu(smooth))
        min_area = math.ceil(math.pi * (DIAMETER_FLOOR_UM / 2) ** 2 / (px_x * px_y))
        footprint = max(3, int(round(PEAK_SUPPRESSION_UM / math.sqrt(px_x * px_y))))
        if footprint % 2 == 0:
            footprint += 1
        settings = {
            "threshold_min": threshold, "threshold_max": threshold,
            "threshold_mode": "midpoint", "pores_bright": False,
            "gaussian_sigma_px": sigma_px, "min_area_px": min_area,
            "max_area_px": None, "exclude_border": True, "cleanup": False,
            "crop_bottom_px": crop, "peak_footprint_px": footprint,
            "sensitivity_percent": SENSITIVITY_PERCENT,
        }
        entries.append({"path": str(path), "condition": item["condition"], "sample": None, "settings": settings})
        audit.append({
            **{k: item[k] for k in ("review_id", "condition")}, "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "selection": "visually reviewed, native calibrated TIFF; common 20mg_50nm nominal material",
            "selection_note": "bulk, injection and CPT are retained as separate image groups; sample identity is unprovided",
            "pixel_size_x_um": px_x, "pixel_size_y_um": px_y,
            "calibration_source": source, "original_shape_px": original_shape,
            "analyzed_shape_px": image.shape, "scale_bar_crop_px": crop,
            "width_um": image.shape[1] * px_x, "height_um": image.shape[0] * px_y,
            "grayscale_method": grayscale_method, "threshold_method": "Otsu on Gaussian-smoothed native grayscale",
            "threshold_native_intensity": threshold, "gaussian_sigma_px": sigma_px,
            "equivalent_diameter_floor_um": DIAMETER_FLOOR_UM,
            "minimum_area_px": min_area, "peak_suppression_scale_um": PEAK_SUPPRESSION_UM,
            "peak_footprint_px": footprint,
        })

    selection = pd.DataFrame(audit)
    selection.to_csv(PACKAGE / "Selected_Images.csv", index=False, encoding="utf-8-sig")
    inventory = pd.read_csv(PACKAGE / "Image_Inventory.csv")
    selected_paths = {Path(path).resolve().as_posix().casefold() for path in selection.path}

    def exclusion_reason(row):
        if Path(str(row.path)).resolve().as_posix().casefold() in selected_paths:
            return "selected; common 20mg_50nm material; visually reviewed native TIFF; matched scale/FOV stratum"
        if str(row.extension).lower() in (".png", ".jpg", ".jpeg"):
            return "excluded from quantitative analysis; PNG/JPEG derivative or embedded scale/annotation; original calibrated TIFF preferred"
        if bool(row.get("derived_name", False)):
            return "excluded from quantitative analysis; cutout/derived image and no independent native calibration"
        if str(row.method) == "CPT" and str(row.material) != "20mg_50nm":
            return "excluded from primary Lyo comparison; nominal material differs or CPT specimen identity is unknown"
        if str(row.method) == "Lyo" and str(row.material) != "20mg_50nm":
            return "excluded from primary CPT comparison; nominal material does not match 20mg_50nm"
        if str(row.material) == "20mg_50nm":
            return "same nominal material, reviewed in contact sheets; outside prespecified overview pixel-size/FOV band"
        return "outside primary comparison; reviewable in full inventory and contact sheets"

    inventory["selection_status"] = inventory.apply(exclusion_reason, axis=1)
    inventory.to_csv(PACKAGE / "Image_Selection_Audit.csv", index=False, encoding="utf-8-sig")
    provenance = {
        "comparison": config["method"], "analysis_date_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source_root": config["source_root"], "image_selection": audit,
        "image_selection_rule": "common 20mg_50nm material; native TIFF with valid instrument calibration; manually reviewed overview fields",
        "method_grouping": "Lyo bulk, Lyo inj and CPT remain separate; no sample IDs supplied and no inferential statistics",
        "resolution_floor": {"equivalent_diameter_min_um": DIAMETER_FLOOR_UM, "interpretation": "shared minimum feature size derived from 5 pixels in the coarsest retained images"},
        "threshold_method": {"algorithm": "scikit-image threshold_otsu", "input": "native grayscale after Gaussian filter", "foreground": "dark pixels at/below threshold", "sensitivity_percent": SENSITIVITY_PERCENT},
        "preprocessing": {"Gaussian_sigma_um": SMOOTHING_UM, "bottom_annotation_crop_per_image_px": {a["review_id"]: a["scale_bar_crop_px"] for a in audit}, "morphological_cleanup": False},
        "replication": {"n_images": len(audit), "n_independent_samples": None, "pore_as_independent_replicate": False},
        "excluded_images": {
            "all_images_not_listed_in_analysis_manifest": "review only; omitted from this curated quantitative subset",
            "reason_categories": ["different nominal polymer/particle concentration or unknown sample label", "outside matched physical pixel-size and field-of-view band", "PNG/contact-sheet derivative without independent specimen calibration", "cutout/derivative/duplicate view", "unclear specimen identity or acquisition context"],
        },
    }
    (PACKAGE / "Comparison_Provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    result = run_batch(entries, OUTPUT, figures=True, progress=lambda message: print(message, flush=True))
    image_table = result["images"]
    rows = []
    for condition, group in image_table.groupby("Condition", sort=True):
        row = {"Condition": condition, "n_images": len(group), "n_samples": "unknown",
               "N_pores": int(group.N_pores.sum()), "N_detected": int(group.N_detected.sum()),
               "mean_image_pore_density_per_um2": group.pore_density_um2.mean(),
               "sd_image_pore_density_per_um2": group.pore_density_um2.std(ddof=1),
               "mean_image_median_diameter_um": group.median_equivalent_diameter_nm.mean() / 1000,
               "sd_image_median_diameter_um": group.median_equivalent_diameter_nm.std(ddof=1) / 1000,
               "median_image_median_diameter_um": group.median_equivalent_diameter_nm.median() / 1000,
               "images_and_samples_note": "SD is across SEM images; images have unknown sample identity and are not verified independent."}
        rows.append(row)
    grouped = pd.DataFrame(rows)
    grouped.to_csv(OUTPUT / "Summary" / "Lyo_CPT_Comparison_Summary.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Lyo–CPT SEM comparison", "",
        "## Scope and selection", "",
        "The input contains 80 image files (74 TIFF, 6 PNG). The comparison retains the shared nominal 20mg_50nm designation: three lyo bulk overviews, two lyo injection overviews, and two CPT overviews. TIFFs with valid instrument calibration and a readable overview field were selected after contact-sheet inspection. The lyo overview images have 27 nm/px sampling and a 41.44 µm field; CPT overview images have 13.5 nm/px sampling and a 20.72 µm field. The factor of two in linear sampling is retained in the interpretation. See `Selected_Images.csv` for exact filenames, calibration, native-image hashes, Otsu thresholds, crops, pixel sizes and FOVs.", "",
        "The other 73 images and derivatives are listed, with a reason, in `Image_Selection_Audit.csv`. Different particle/loading labels, unidentified CPT files, screenshot/cutout PNGs, and matched-material images at detail magnifications outside the primary overview stratum were excluded from the quantitative subset. Their filenames, thumbnails and metadata remain in `Image_Inventory.csv` and `Review/`; these exclusions mean ‘not used for this comparison’, not necessarily ‘bad quality’.", "",
        "## Method", "",
        "The 7 images are analyzed separately with their FEI pixel calibration. The bottom acquisition strip is cropped per image. A native-intensity Otsu threshold is applied after a Gaussian filter of 0.027 µm. Both comparison groups use an equivalent-diameter cutoff of 0.135 µm, corresponding to a 25 px² minimum for the 27 nm/px lyo images and approximately 100 px² for the 13.5 nm/px CPT images. EDT peak suppression is held at approximately 0.405 µm. All settings, exclusions, individual pores, image summaries and threshold variants are exported.", "",
        "## Image-level results", "", grouped.to_string(index=False), "",
        "Each point in the comparison figures represents one SEM image. `N_pores` counts pore objects nested within images. Sample IDs were not present, so the number of independent samples is unknown. Pore counts are not treated as experimental replicates, and no inferential test is performed.", "",
        "## Visual comparison and limits", "",
        "The selected lyo overview fields show coarser, heterogeneous sheet/fibre structure with broad dark openings and local particle-rich regions. The two CPT overviews show a finer, denser, more uniformly entangled mesh. Lyo bulk and injection fields share similar nominal acquisition settings, while the selected CPT FOV is roughly half as wide and the pixels are roughly twice as fine. A 0.135 µm common feature cutoff and calibrated areas make the image summaries more comparable, but preparation, contrast and surface relief remain confounders. The grouped description is descriptive and does not establish a causal treatment effect.", "",
        "The overlays are the acceptance check: reject a selected field if its cyan pore boundaries follow the SEM texture rather than visible voids. Otsu is a reproducible starting threshold, not a guarantee that SEM contrast separates true pores from fibres or charging. Sensitivity exports show whether this segmentation changes under ±5% and ±10% threshold variations. The Lyo and CPT image groups have unknown, potentially shared samples; report `n_images` separately from unknown `n_samples`.", "",
        "## Outputs", "",
        "See `Raw_Data/HyPoPy_Pore_Data.csv`, `Summary/HyPoPy_Image_Summary.csv`, `Summary/HyPoPy_Condition_Summary.csv`, `Segmentation/`, `Figures/`, `Threshold_Sensitivity/`, `analysis_settings.json`, `Data_Dictionary.json` and `Figure_Captions.txt`.",
    ]
    (PACKAGE / "Comparison_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Comparison report:", PACKAGE / "Comparison_Report.md", flush=True)


if __name__ == "__main__":
    main()
