"""File loading, analysis orchestration and reproducible batch entry points."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from .settings import AnalysisSettings
from .calibration import read_calibration
from .segmentation import segment
from .measurements import measure_pores
from .edge_correction import wall_distance
from .quality_control import apply_qc, image_qc
from .statistics import image_statistics, hierarchical_summaries, select_representatives


@dataclass
class ImageResult:
    image: np.ndarray
    threshold_mask: np.ndarray
    pore_mask: np.ndarray
    labels: np.ndarray
    pores: pd.DataFrame
    summary: dict
    settings: AnalysisSettings
    pixel_size: tuple | None
    provenance: dict


def load_image(path, crop_bottom_px=0):
    with Image.open(path) as source:
        raw = np.array(source)
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Select a single 2D SEM frame; multipage images are not silently flattened")
    original_shape = raw.shape
    if raw.ndim == 3 and raw.shape[2] in (3, 4):
        raw = np.dot(raw[..., :3], [0.2126, 0.7152, 0.0722])
        grayscale_method = "RGB luminance: 0.2126 R + 0.7152 G + 0.0722 B (alpha ignored)"
    elif raw.ndim == 2:
        grayscale_method = "native grayscale; no intensity normalization"
    else:
        raise ValueError("Expected a 2D grayscale or RGB/RGBA image")
    if not np.isfinite(raw).all() or raw.size == 0:
        raise ValueError("Image contains nonfinite intensities or is empty")
    if crop_bottom_px < 0 or crop_bottom_px >= raw.shape[0]:
        raise ValueError("Bottom crop must leave at least one image row")
    if crop_bottom_px:
        raw = raw[:-crop_bottom_px]
    return raw, original_shape, grayscale_method


def analyze_image(path, settings=None, condition="Unspecified", sample=None):
    settings = (settings or AnalysisSettings()).validate()
    path = Path(path).resolve()
    raw, original_shape, grayscale_method = load_image(path, settings.crop_bottom_px)
    if settings.pixel_size_x_um is not None:
        pixel_size = (settings.pixel_size_x_um, settings.pixel_size_y_um)
        source = "manual/settings override"
    else:
        pixel_size, source = read_calibration(path)
    threshold, mask, distance, labels, footprint = segment(raw, settings, pixel_size)
    pores = apply_qc(measure_pores(labels, distance, pixel_size), settings, raw.size)
    image_id = sha256(str(path).encode("utf-8")).hexdigest()[:12]
    identity = {"Condition": str(condition).strip() or "Unspecified", "Sample": str(sample).strip() if sample is not None and str(sample).strip() else None,
                "Image": path.name, "Image_ID": image_id, "Image_path": str(path)}
    for column, value in reversed(list(identity.items())):
        pores.insert(0, column, value)
    flags = image_qc(pores, settings, pixel_size is not None, threshold, mask)
    components, n_components = ndi.label(mask)
    max_component = int(np.bincount(components.ravel())[1:].max()) if n_components else 0
    if max_component / raw.size > settings.large_region_fraction:
        flags.append("large_connected_region_before_watershed")
    summary = image_statistics(pores, {
        **identity, "original_width_px": original_shape[1], "original_height_px": original_shape[0],
        "width_px": raw.shape[1], "height_px": raw.shape[0], "analyzed_area_px2": raw.size,
        "pixel_size_x_um": pixel_size[0] if pixel_size else np.nan,
        "pixel_size_y_um": pixel_size[1] if pixel_size else np.nan,
        "width_um": raw.shape[1] * pixel_size[0] if pixel_size else np.nan,
        "height_um": raw.shape[0] * pixel_size[1] if pixel_size else np.nan,
        "original_width_um": original_shape[1] * pixel_size[0] if pixel_size else np.nan,
        "original_height_um": original_shape[0] * pixel_size[1] if pixel_size else np.nan,
        "analyzed_area_um2": raw.size * pixel_size[0] * pixel_size[1] if pixel_size else np.nan,
        "calibration_source": source, "threshold_min": settings.threshold_min, "threshold_max": settings.threshold_max,
        "threshold_mode": settings.threshold_mode, "resolved_peak_footprint_px": footprint,
        "threshold_foreground_px": int(threshold.sum()), "cleaned_foreground_px": int(mask.sum()),
        "cleanup_removed_px": int((threshold & ~mask).sum()), "cleanup_added_px": int((mask & ~threshold).sum()),
        "threshold_connected_components": int(ndi.label(threshold)[1]),
        "cleaned_connected_components": n_components, "largest_connected_area_px2": max_component,
        "area_fraction_retained": float(pores.loc[pores.retained, "area_px2"].sum() / raw.size),
        "QC_flags": ";".join(flags),
    })
    # Preserve the old whole-mask pixel-weighted descriptor separately from pores.
    vals = wall_distance(distance[mask], float(np.mean(pixel_size)) if pixel_size else 1.0)  # EDT - 0.5 px
    summary["legacy_pixel_weighted_6mean_edt_nm"] = float(vals.mean() * 6000) if pixel_size and vals.size else np.nan
    summary["legacy_pixel_weighted_6mean_edt_px"] = (float(vals.mean() * 6) if not pixel_size and vals.size else np.nan)
    provenance = {**identity, "sha256": sha256(path.read_bytes()).hexdigest(),
                  "calibration_source": source, "resolved_pixel_size_um": pixel_size,
                  "grayscale_method": grayscale_method, "settings": settings.to_dict(),
                  "resolved_peak_footprint_px": footprint,
                  "perimeter_method": "Crofton_4" if not pixel_size or np.isclose(*pixel_size, rtol=1e-6, atol=0) else "scaled_marching_squares_contour",
                  "excluded_objects": pores.loc[~pores.retained, ["Pore_ID", "exclusion_reason"]].to_dict("records")}
    return ImageResult(raw, threshold, mask, labels, pores, summary, settings, pixel_size, provenance)


def threshold_sensitivity(result):
    """Scale both bounds by (1+p/100); retain the original analysis unchanged.

    IDs are segmentation-specific: manual exclusions cannot be transported to a
    different segmentation. They apply at 0% only and are explicitly reported.
    Physical calibration and the primary resolved peak footprint are held fixed.
    """
    if result.settings.threshold_mode == "binary":
        raise ValueError("Threshold sensitivity is undefined for binary-input mode")
    rows = []
    for percent in sorted(set([0.0] + result.settings.sensitivity_percent)):
        if percent == 0:
            summary = dict(result.summary)
        else:
            settings = replace(result.settings,
                               threshold_min=result.settings.threshold_min * (1 + percent / 100),
                               threshold_max=result.settings.threshold_max * (1 + percent / 100),
                               sensitivity_percent=[], excluded_pore_ids=[],
                               peak_footprint_px=result.summary["resolved_peak_footprint_px"],
                               pixel_size_x_um=result.pixel_size[0] if result.pixel_size else None,
                               pixel_size_y_um=result.pixel_size[1] if result.pixel_size else None)
            variant = analyze_image(result.summary["Image_path"], settings,
                                    result.summary["Condition"], result.summary["Sample"])
            summary = variant.summary
        summary["threshold_variation_percent"] = percent
        summary["manual_exclusions_applied"] = percent == 0
        summary["manual_exclusion_comparability_warning"] = bool(result.settings.excluded_pore_ids)
        rows.append(summary)
    return pd.DataFrame(rows)


def run_batch(entries, output=None, figures=True, progress=None):
    if output is None:
        from .results_path import new_results_dir
        output = new_results_dir()
    """Analyze entries {path, condition?, sample?, settings?}; export atomically.

    Inputs are unique images. Existing nonempty output folders are rejected to
    prevent stale figures from another run being mistaken for current results.
    """
    from .export import export_results
    entries = list(entries)
    if not entries:
        raise ValueError("Select at least one image")
    paths = [str(Path(e["path"]).resolve()).casefold() for e in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("The same image cannot be counted twice in a batch")
    target = Path(output)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError("Choose a new or empty results folder")
    results, sensitivity = [], []
    for i, entry in enumerate(entries):
        if progress:
            progress(f"Analyzing {i + 1}/{len(entries)}: {Path(entry['path']).name}")
        settings = entry.get("settings", {})
        if isinstance(settings, dict):
            settings = AnalysisSettings(**settings)
        result = analyze_image(entry["path"], settings, entry.get("condition", "Unspecified"), entry.get("sample"))
        results.append(result)
        if result.settings.sensitivity_percent:
            if progress:
                progress(f"Threshold sensitivity: {result.summary['Image']}")
            sensitivity.append(threshold_sensitivity(result))
    pores = pd.concat([r.pores for r in results], ignore_index=True)
    images = select_representatives(pd.DataFrame([r.summary for r in results]),
                                    [r.summary["Image_ID"] for r in results if r.settings.representative])
    # Count outliers within a condition are warnings, not automatic exclusions.
    for _, group in images.groupby("Condition"):
        if len(group) >= 4:
            q1, q3 = group.N_pores.quantile([0.25, 0.75])
            outlier = (group.N_pores < q1 - 1.5 * (q3 - q1)) | (group.N_pores > q3 + 1.5 * (q3 - q1))
            for idx in group.index[outlier]:
                images.loc[idx, "QC_flags"] = (images.loc[idx, "QC_flags"] + ";condition_count_outlier").strip(";")
    samples, conditions = hierarchical_summaries(images)
    sensitivity_table = pd.concat(sensitivity, ignore_index=True) if sensitivity else pd.DataFrame()
    if progress:
        progress("Exporting tables, masks, settings and publication figures")
    export_results(results, pores, images, samples, conditions, sensitivity_table, target, figures)
    return {"pores": pores, "images": images, "samples": samples, "conditions": conditions,
            "sensitivity": sensitivity_table, "output": str(target.resolve())}


def reproduce(settings_path, output, figures=True):
    """Verify source hashes and replay exported settings (paths can be relocated)."""
    config = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported settings schema")
    entries = []
    for image in config["images"]:
        path = Path(image["Image_path"])
        if sha256(path.read_bytes()).hexdigest() != image["sha256"]:
            raise ValueError(f"Input image changed: {path}")
        settings = dict(image["settings"])
        if image["resolved_pixel_size_um"]:
            settings["pixel_size_x_um"], settings["pixel_size_y_um"] = image["resolved_pixel_size_um"]
        settings["peak_footprint_px"] = image["resolved_peak_footprint_px"]
        entries.append({"path": str(path), "condition": image["Condition"], "sample": image["Sample"], "settings": settings})
    return run_batch(entries, output, figures)
