"""Segmentation-free pore width: area-weighted opening granulometry of the void mask.

For radius r, the opening of the void mask by a disk of radius r keeps every
void pixel that lies inside some disk of radius r fitting completely in void
space. It is computed exactly from the EDT: open_r = {x : dist(x, {EDT >= r}) <= r}.
The area-weighted pore-width distribution is F(d=2r) = 1 - A(open_r) / A(void).
Only the threshold mask is used, so the result is independent of watershed
seeding. The same crop, smoothing and Otsu threshold as the HyPoPy run are used.
"""
import numpy as np
from scipy import ndimage as ndi


def opening_curve(void, pixel_size_um, n_radii=60):
    """Return (diameters_nm, cumulative area fraction smaller than diameter)."""
    void = np.asarray(void, bool)
    if not void.any():
        return np.array([]), np.array([])
    # The field edge acts as a wall (conservative): pores cut by the edge give
    # lower-bound widths rather than extrapolated ones.
    edt = ndi.distance_transform_edt(np.pad(void, 1))[1:-1, 1:-1]
    radii = np.unique(np.round(np.geomspace(0.5, max(1.0, edt.max()), n_radii), 2))
    total = void.sum()
    fractions = []
    for r in radii:
        core = edt >= r
        if not core.any():
            fractions.append(1.0)
            continue
        opened = ndi.distance_transform_edt(~core) <= r
        fractions.append(1 - (opened & void).sum() / total)
    return 2 * radii * pixel_size_um * 1000, np.array(fractions)


def quantile_width(diameters_nm, fractions, q):
    if diameters_nm.size == 0:
        return np.nan
    return float(np.interp(q, fractions, diameters_nm))
