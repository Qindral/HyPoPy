"""Local thickness (maximal inscribed sphere; Hildebrand & Rüegsegger 1997) of a 2D pore mask.

For every pore pixel, the local thickness is the diameter of the largest disk
that lies completely in pore space AND contains the pixel. Large disks win over
the smaller disks inside them (favouring maximal disks); no object separation
(watershed) is needed, so the binarisation threshold is the only parameter.
The distribution is area-weighted (volume-weighted in 3D).

Computation: a disk of radius r centred at c fits iff EDM(c) >= r, where EDM is
the Euclidean distance map of the pore mask. The union of all fitting disks is
{x : dist(x, {EDM >= r}) <= r}. Radii are processed in ascending order, so each
pixel keeps the largest radius whose disk union covers it. Radii are sampled in
0.5 px steps up to 16 px and then in ~4 % steps (thickness quantised to that).
Same edge convention as HyPoPy's EDM: the image border is not treated as wall.
"""
import numpy as np
from scipy import ndimage as ndi


def radii(r_max):
    fine = np.arange(0.5, min(r_max, 16.0) + 1e-9, 0.5)
    coarse = np.geomspace(16.0, r_max, max(2, int(np.ceil(np.log(r_max / 16.0) / np.log(1.04))) + 1)) \
        if r_max > 16.0 else np.array([])
    return np.unique(np.concatenate([fine, coarse, [r_max]]))


def local_thickness(pores):
    """Per-pixel local thickness map in pixels (diameter); 0 outside the pores."""
    pores = np.asarray(pores, bool)
    thickness = np.zeros(pores.shape, dtype=np.float32)
    if not pores.any():
        return thickness
    edm = ndi.distance_transform_edt(pores)
    for r in radii(float(edm.max())):
        core = edm >= r
        if not core.any():
            break
        covered = (ndi.distance_transform_edt(~core) <= r) & pores
        thickness[covered] = 2 * r
    return thickness


def summary(thickness_px, pores, pixel_size_um):
    """Area-weighted mean and median local thickness of the pore pixels, in nm."""
    values = thickness_px[np.asarray(pores, bool)] * pixel_size_um * 1000
    if values.size == 0:
        return np.nan, np.nan
    return float(values.mean()), float(np.median(values))
