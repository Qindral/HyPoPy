"""Descriptive summaries with explicit pore, image, and sample denominators."""

import numpy as np
import pandas as pd
from .measurements import SIZE_COLUMNS, shape_columns


def describe(values):
    """Finite values only; SD uses ddof=1 and is undefined for fewer than two."""
    values = pd.to_numeric(pd.Series(values), errors="coerce")
    values = values[np.isfinite(values)]
    return {"n": int(len(values)), "median": values.median(), "mean": values.mean(),
            "sd": values.std(ddof=1), "q25": values.quantile(0.25),
            "q75": values.quantile(0.75), "iqr": values.quantile(0.75) - values.quantile(0.25),
            "min": values.min(), "max": values.max()}


def image_statistics(pores, metadata):
    retained = pores.loc[pores["retained"]]
    result = dict(metadata)
    result.update(N_detected=len(pores), N_excluded=len(pores) - len(retained), N_pores=len(retained))
    area = result.get("analyzed_area_um2", np.nan)
    result["pore_density_um2"] = len(retained) / area if np.isfinite(area) and area > 0 else np.nan
    for column in dict.fromkeys([c for c in SIZE_COLUMNS if c in pores] + shape_columns(pores)):
        result.update({f"{stat}_{column}": val for stat, val in describe(retained[column]).items()})
    for reason in ("below_min_area", "above_max_area", "border", "manual"):
        result[f"N_excluded_{reason}"] = int(pores["exclusion_reason"].str.split(";").apply(lambda r: reason in r).sum())
    return result


def aggregate_images(images, group_columns):
    """Unweighted image summaries. Pore counts never enter variability estimates."""
    metrics = [c for c in images if c == "pore_density_um2" or c.startswith("median_")]
    rows = []
    for keys, group in images.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        known = group["Sample"].notna() & group["Sample"].astype(str).str.strip().ne("")
        row.update(n_images=len(group), n_samples=int(group.loc[known, "Sample"].nunique()) if known.any() else np.nan,
                   n_images_without_sample=int((~known).sum()), N_pores=int(group.N_pores.sum()),
                   N_detected=int(group.N_detected.sum()), aggregation_unit="SEM image")
        for metric in metrics:
            row.update({f"{stat}_image_{metric}": value for stat, value in describe(group[metric]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def hierarchical_summaries(images):
    conditions = aggregate_images(images, ["Condition"])
    known = images.Sample.notna() & images.Sample.astype(str).str.strip().ne("")
    samples = aggregate_images(images.loc[known], ["Condition", "Sample"])
    if samples.empty:
        samples = pd.DataFrame(columns=["Condition", "Sample", "n_images", "n_samples", "N_pores"])
    else:
        # Also report equal-sample summaries for known samples. These never replace
        # the requested across-image description, particularly with partial IDs.
        metrics = [c for c in samples if c.startswith("mean_image_")]
        sample_rows = []
        for condition, group in samples.groupby("Condition"):
            row = {"Condition": condition}
            for metric in metrics:
                for stat, value in describe(group[metric]).items():
                    row[f"{stat}_sample_{metric}"] = value
            sample_rows.append(row)
        conditions = conditions.merge(pd.DataFrame(sample_rows), on="Condition", how="left", validate="one_to_one")
    return samples, conditions


def select_representatives(images, manual_ids=()):
    """Nearest image median to condition median; explicit overrides take priority.

    Prefer calibrated images. Never compare pixel diameters with nanometres.
    Ties use stable Image_ID ordering; empty images are not auto-selected.
    """
    images = images.copy()
    images["Representative_image"] = False
    images["Representative_selection"] = ""
    for _, group in images.groupby("Condition", dropna=False):
        manual = group[group.Image_ID.isin(manual_ids)]
        if len(manual):
            images.loc[manual.index, "Representative_image"] = True
            images.loc[manual.index, "Representative_selection"] = "manual"
            continue
        metric = "median_equivalent_diameter_nm"
        valid = group[np.isfinite(group[metric])].sort_values("Image_ID")
        if valid.empty:
            metric = "median_equivalent_diameter_px"
            valid = group[np.isfinite(group[metric])].sort_values("Image_ID")
        if not valid.empty:
            idx = (valid[metric] - valid[metric].median()).abs().idxmin()
            images.loc[idx, "Representative_image"] = True
            images.loc[idx, "Representative_selection"] = f"closest condition median ({metric})"
    return images
