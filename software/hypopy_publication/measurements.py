"""One record per watershed pore, with explicit size and shape definitions."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.measure import find_contours, perimeter_crofton, regionprops
from .edge_correction import wall_distance


SIZE_COLUMNS = ["area_px2", "area_um2", "equivalent_diameter_px", "equivalent_diameter_nm",
                "max_inscribed_diameter_px", "max_inscribed_diameter_nm",
                "mask_max_edt_diameter_nm", "legacy_6mean_edt_nm"]
SHAPE_COLUMNS = ["circularity", "aspect_ratio", "solidity", "eccentricity"]
MEASUREMENT_COLUMNS = ["Pore_ID", "centroid_x_px", "centroid_y_px", "touches_border",
                       "perimeter_px", "perimeter_um", "feret_max_px", "feret_min_px",
                       "feret_max_um", "feret_min_um"] + SIZE_COLUMNS + SHAPE_COLUMNS


def shape_columns(table):
    """Discover optional descriptors; custom numeric descriptors use shape_* names."""
    known = {name.lower() for name in SHAPE_COLUMNS + ["roundness", "extent", "axis_aspect_ratio"]}
    return [c for c in table if c.lower() in known or c.lower().startswith("shape_")]


def _geometry(binary, spacing):
    """Contour Feret calipers: longest chord / minimum convex-hull width.

    Perimeter uses four-direction Crofton for square pixels and scaled contour
    length for rectangular pixels. Tiny raster objects can have circularity >1;
    values are flagged by QC, never clipped to conceal discretization error.
    """
    contours = find_contours(np.pad(binary.astype(float), 1), 0.5, fully_connected="high")
    scaled = [c * np.asarray(spacing) for c in contours]
    points = np.concatenate(scaled)
    hull = points[ConvexHull(points).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    widths = np.ptp(hull @ normals.T, axis=0)
    perimeter = (perimeter_crofton(binary, directions=4) * spacing[0]
                 if np.isclose(spacing[0], spacing[1], rtol=1e-6, atol=0)
                 else sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in scaled))
    return float(perimeter), float(pdist(hull).max()), float(widths.min())


def measure_pores(labels, mask_distance, pixel_size=None):
    """Measure all detected regions BEFORE applying exclusions.

    Max-inscribed diameter is 2*max(EDT) inside each padded watershed region
    (a disk in 2D, not a 3D sphere). mask_max_edt retains HyPoPy's alternative
    whole-mask EDT maxima per watershed label. legacy_6mean_edt is explicitly
    labelled as the old geometry-dependent pixel statistic, not equivalent size;
    it uses HyPoPy's edge-corrected wall distance (EDT - 0.5 px).
    """
    spacing = (pixel_size[1], pixel_size[0]) if pixel_size else (1.0, 1.0)
    rows = []
    for prop in regionprops(labels):
        binary = prop.image
        area = float(prop.area)
        perimeter_px, fmax_px, fmin_px = _geometry(binary, (1.0, 1.0))
        perimeter, fmax, fmin = (_geometry(binary, spacing) if pixel_size else
                                  (perimeter_px, fmax_px, fmin_px))
        physical_area = area * spacing[0] * spacing[1]
        edt_px = ndi.distance_transform_edt(np.pad(binary, 1)).max()
        edt = (ndi.distance_transform_edt(np.pad(binary, 1), sampling=spacing).max()
               if pixel_size else edt_px)
        local_dist = mask_distance[prop.slice][binary]
        y0, x0, y1, x1 = prop.bbox
        # Covariance eigenvalues in physical coordinates for anisotropic pixels.
        coords = prop.coords * np.asarray(spacing)
        covariance = np.cov(coords.T, bias=True) if len(coords) > 1 else np.zeros((2, 2))
        eigen = np.linalg.eigvalsh(covariance)
        rows.append({
            "Pore_ID": int(prop.label), "centroid_x_px": prop.centroid[1],
            "centroid_y_px": prop.centroid[0],
            "touches_border": bool(y0 == 0 or x0 == 0 or y1 == labels.shape[0] or x1 == labels.shape[1]),
            "area_px2": area, "area_um2": physical_area if pixel_size else np.nan,
            "equivalent_diameter_px": 2 * np.sqrt(area / np.pi),
            "equivalent_diameter_nm": 2000 * np.sqrt(physical_area / np.pi) if pixel_size else np.nan,
            "perimeter_px": perimeter_px, "perimeter_um": perimeter if pixel_size else np.nan,
            "feret_max_px": fmax_px, "feret_min_px": fmin_px,
            "feret_max_um": fmax if pixel_size else np.nan,
            "feret_min_um": fmin if pixel_size else np.nan,
            "max_inscribed_diameter_px": 2 * edt_px,
            "max_inscribed_diameter_nm": 2000 * edt if pixel_size else np.nan,
            "mask_max_edt_diameter_nm": 2000 * local_dist.max() if pixel_size else np.nan,
            "legacy_6mean_edt_nm": (6000 * wall_distance(local_dist, float(np.mean(pixel_size))).mean()
                                    if pixel_size else np.nan),
            "circularity": 4 * np.pi * physical_area / perimeter ** 2 if perimeter > 0 else np.nan,
            "aspect_ratio": fmax / fmin if fmin > 0 else np.nan,
            "solidity": prop.solidity,
            "eccentricity": np.sqrt(max(0, 1 - eigen[0] / eigen[1])) if eigen[1] > 0 else np.nan,
        })
    table = pd.DataFrame(rows, columns=MEASUREMENT_COLUMNS)
    for column in MEASUREMENT_COLUMNS:
        table[column] = table[column].astype(bool) if column == "touches_border" else pd.to_numeric(table[column])
    return table
