"""Explicit exclusion audit and non-destructive QC flags."""

import numpy as np
import pandas as pd
from .measurements import shape_columns


def apply_qc(pores, settings, image_area_px):
    pores = pores.copy()
    reasons, flags = [], []
    missing_ids = set(settings.excluded_pore_ids) - set(pores.Pore_ID)
    if missing_ids:
        raise ValueError(f"Manual excluded IDs not detected: {sorted(missing_ids)}")
    shapes = shape_columns(pores)
    for _, row in pores.iterrows():
        why, note = [], []
        if row.area_px2 < settings.min_area_px:
            why.append("below_min_area")
        if settings.max_area_px is not None and row.area_px2 > settings.max_area_px:
            why.append("above_max_area")
        if row.touches_border:
            note.append("touches_border")
            if settings.exclude_border:
                why.append("border")
        if row.Pore_ID in settings.excluded_pore_ids:
            why.append("manual")
        if row.area_px2 / image_area_px > settings.large_region_fraction:
            note.append("large_region")
        for shape in shapes:
            if not np.isfinite(row[shape]):
                note.append(f"nonfinite_{shape}")
        if np.isfinite(row.get("circularity", np.nan)) and row.circularity > 1:
            note.append("circularity_above_one_raster_effect")
        reasons.append(";".join(why))
        flags.append(";".join(note))
    pores["exclusion_reason"] = pd.Series(reasons, index=pores.index, dtype="string")
    pores["QC_flags"] = pd.Series(flags, index=pores.index, dtype="string")
    pores["retained"] = pores.exclusion_reason.eq("")
    return pores


def image_qc(pores, settings, calibrated, threshold_mask, pore_mask):
    flags = []
    if not calibrated:
        flags.append("missing_calibration_physical_results_unavailable")
    if not threshold_mask.any():
        flags.append("empty_threshold_mask")
    elif not pore_mask.any():
        flags.append("empty_mask_after_cleanup")
    n = int(pores.retained.sum())
    if n < settings.low_count_warning:
        flags.append("low_pore_count")
    if n > settings.high_count_warning:
        flags.append("high_pore_count")
    if pores.QC_flags.str.contains("large_region").any():
        flags.append("large_region_review_segmentation")
    if pores.QC_flags.str.contains("nonfinite_").any():
        flags.append("nonfinite_shape_values_omitted_from_descriptor_statistics")
    return flags
