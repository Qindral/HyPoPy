"""HyPoPy's standard wall distance: EDM minus half a pixel (edge-pixel correction).

scipy's distance_transform_edt gives, for every pore pixel, the distance from its centre to the
centre of the nearest wall pixel. The pore boundary lies half a pixel closer, so the distance to
the wall is EDM - 0.5 px. HyPoPy's mean pore diameter is 6 x the mean of this corrected distance
over the pore pixels (exact 2R for circular pores).

Only the HyPoPy mean-pore statistic uses the correction. The largest inscribed circle
(2 x max EDM) and the watershed seeds use the plain EDM.
"""
import numpy as np

EDGE_CORRECTION_PX = 0.5


def wall_distance(edm, pixel_size=1.0):
    """Distance to the pore wall: EDM - 0.5 px inside the pores, 0 outside.

    edm in pixels (pixel_size=1) or in physical units with the pixel size in the same units."""
    edm = np.asarray(edm, dtype=float)
    return np.where(edm > 0, edm - EDGE_CORRECTION_PX * pixel_size, 0.0)
