"""Auditable tables, masks, figures, captions and a replayable JSON manifest."""

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from hashlib import sha256
from uuid import uuid4
import json
import platform
import re
import numpy as np
from PIL import Image
from tifffile import imwrite
from . import __version__


def _versions():
    result = {"HyPoPy_publication": __version__, "Python": platform.python_version()}
    for name in ("numpy", "scipy", "pandas", "scikit-image", "matplotlib", "Pillow", "tifffile", "opencv-python", "kneed"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def export_results(results, pores, images, samples, conditions, sensitivity, output, figures):
    from .plotting import comparison_figures, segmentation_figure, sensitivity_figures

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / (output.name + ".incomplete-" + uuid4().hex[:8])
    for name in ("Raw_Data", "Summary", "Segmentation", "Figures", "Threshold_Sensitivity"):
        (staging / name).mkdir(parents=True, exist_ok=True)
    tables = {"Raw_Data/HyPoPy_Pore_Data.csv": pores,
              "Summary/HyPoPy_Image_Summary.csv": images,
              "Summary/HyPoPy_Sample_Summary.csv": samples,
              "Summary/HyPoPy_Condition_Summary.csv": conditions}
    for filename, table in tables.items():
        table.to_csv(staging / filename, index=False, encoding="utf-8-sig")
    if not sensitivity.empty:
        sensitivity.to_csv(staging / "Threshold_Sensitivity/HyPoPy_Threshold_Sensitivity.csv", index=False, encoding="utf-8-sig")
    software_root = Path(__file__).resolve().parent.parent
    sources = [software_root / "Analysis_neu.py", software_root / "UI2.py", software_root / "publication_analysis.py"]
    sources += sorted(Path(__file__).resolve().parent.glob("*.py"))
    config = {"schema_version": 1, "analysis_date_utc": datetime.now(timezone.utc).isoformat(),
              "software_versions": _versions(),
              "source_sha256": {str(p.relative_to(software_root)): sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()},
              "images": [r.provenance for r in results],
              "statistics": {"sd_ddof": 1, "primary_size": "equivalent_diameter_nm",
                             "condition_aggregation_unit": "SEM image", "sample_aggregation": "equal image weighting within sample",
                             "sample_condition_aggregation": "equal weighting of known sample means; partial sample IDs reported",
                             "pore_distribution": "pooled retained pores; descriptive only", "inference": "none"},
              "segmentation": {"method": "EDT peaks and watershed", "outside_crop": "background padding for EDT",
                               "connectivity": 1, "automatic_peak_selection": "HyPoPy knee heuristic; resolved per image",
                               "cleanup": "optional legacy 3x3 close/open then remove objects <2 pixels; default off"},
              "sensitivity": {"mode": "relative scaling of both threshold bounds", "clip_thresholds": False,
                              "footprint": "fixed at primary resolved footprint", "manual_exclusions": "primary/0% only; variant IDs are not stable"},
              "figures_generated": bool(figures)}
    (staging / "analysis_settings.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    captions = ["A: original analyzed grayscale crop. B: threshold mask. C: retained binary pore mask. "
                "D: all detected boundaries overlaid on grayscale; cyan retained, orange excluded. "
                "Scale bars use specimen calibration. Images lacking calibration say Uncalibrated.",
                "N_detected is the number of watershed objects before object-level QC, after optional preprocessing. "
                "Each object is retained in raw CSV. Exclusion reason counts may overlap; N_excluded counts unique objects. "
                "Preprocessing changes and connected-component counts are recorded separately.",
                "Density is retained pore count divided by the complete analyzed crop area. Border exclusion causes edge bias; "
                "this is not an unbiased stereological counting frame. SD is sample SD (ddof=1), undefined for n<2. "
                "Nonfinite descriptors are excluded only from that descriptor's statistics; valid n is exported."]
    for result in results:
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(result.summary["Image"]).stem)[:80]
        base = staging / "Segmentation" / (stem + "_" + result.summary["Image_ID"])
        retained_ids = result.pores.loc[result.pores.retained, "Pore_ID"]
        for suffix, mask in (("threshold_mask", result.threshold_mask), ("cleaned_mask", result.pore_mask),
                             ("mask", np.isin(result.labels, retained_ids))):
            Image.fromarray(mask.astype(np.uint8) * 255).save(str(base) + "_" + suffix + ".png")
        imwrite(str(base) + "_labels.tif", result.labels.astype(np.uint32), metadata=None)
        if figures:
            representative = bool(images.loc[images.Image_ID == result.summary["Image_ID"], "Representative_image"].iloc[0])
            segmentation_figure(result, str(base) + "_overlay", representative, overlay_only=True)
            if representative:
                segmentation_figure(result, str(base) + "_validation", representative=True)
    if figures:
        captions.extend(comparison_figures(pores, images, staging / "Figures"))
        if not sensitivity.empty:
            sensitivity_figures(sensitivity, staging / "Threshold_Sensitivity")
    (staging / "Figure_Captions.txt").write_text("\n\n".join(captions), encoding="utf-8")
    dictionary = {
        "identity": "Condition > Sample > Image_ID > Pore_ID. Image_ID is a path hash; SHA256 content hash is in settings.",
        "N_pores": "Retained watershed pores; excluded objects remain in raw CSV with retained=False.",
        "n_images": "SEM images, not necessarily independent when obtained from the same sample.",
        "n_samples": "Distinct provided sample IDs within condition; unknown is blank, partial IDs explicitly counted.",
        "size": "area_px2/um2; equivalent_diameter_px/nm = 2 sqrt(area/pi); median is primary descriptor.",
        "max_inscribed_diameter": "Twice maximum EDT within each individual watershed region; 2D disk, background pixel-centre convention.",
        "mask_max_edt_diameter_nm": "Twice maximum whole-pore-mask EDT within label, matching legacy watershed diameter definition.",
        "legacy_6mean_edt": "Six times mean edge-corrected mask EDT (EDT - 0.5 px); geometry dependent, not a count-weighted pore diameter or a 3D estimate.",
        "circularity": "4*pi*area/perimeter^2; raster values may exceed 1 and are flagged, not clipped.",
        "aspect_ratio": "Feret_max/Feret_min from the marching-squares convex hull; minimum width over hull edge normals.",
        "summary_columns": "<stat>_<measurement> within image; <stat>_image_<metric> across images; <stat>_sample_mean_image_<metric> across known sample means.",
        "NaN": "Blank CSV cells mean undefined or unavailable, never zero. Metric n reports finite contributors.",
        "calibration": "Explicit µm/px X and Y, FEI/OME/ImageJ metadata; generic display DPI rejected.",
    }
    (staging / "Data_Dictionary.json").write_text(json.dumps(dictionary, indent=2), encoding="utf-8")
    if output.exists():
        output.rmdir()  # succeeds only for the explicitly selected, still-empty target
    staging.rename(output)
