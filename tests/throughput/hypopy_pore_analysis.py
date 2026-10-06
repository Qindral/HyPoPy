# -*- coding: utf-8 -*-
"""
Single canonical entry point for turning an already-binarized (black/white)
pore image into pore-size / EDM statistics, used by every script in this
folder that needs a genuine Analysis_neu.py result -- so they all go through
the exact same method instead of each independently re-building the `paths`
dict and calling `process_single_file` themselves.

`analyze_binary()` wraps Analysis_neu.py's real "dummy image" code path
(`paths["file"] == "dummy"`): `process_single_file` -> `analyze_binary_image`
-> `_compute_pore_stats`, i.e. `scipy.ndimage.distance_transform_edt` on the
binary mask, then diameter = 6 x mean(EDM)/dx_res. Nothing here is
reimplemented -- every number comes directly from Analysis_neu's own
functions, so results from different scripts calling this are directly,
apples-to-apples comparable.
"""
import os
import sys

# Analysis_neu.py lives in the software folder, three levels up from this
# module (tests/throughput/); add it to sys.path so this works regardless of the
# current working directory (IDE "run" button, terminal, double-click, ...).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "software"))
import Analysis_neu as an


def analyze_binary(image, dx_res, save_path="", plot=False):
    """THE canonical method: given an already-binarized image (pore=1,
    background=0) and its resolution `dx_res` (pixels per micron), return
    Analysis_neu's real pore-size/EDM stats dict (`pore_diameter_um`,
    `pore_diameter_std_um`, `pore_diameter_unit`, ...). Every script in this
    folder that needs pore stats from a B/W image should call this instead
    of re-building the `paths` dict and calling `process_single_file`
    itself, so all callers stay on the identical method."""
    paths = {"file": "dummy", "image": image, "dx": dx_res}
    return an.process_single_file(paths, save_path=save_path, plot=plot)


def scale_bar(n_cols, dx_res, unit=None):
    """Thin pass-through to Analysis_neu's own scale-bar-length chooser, so
    scripts drawing a scale bar on a rasterized image use the same rule
    Analysis_neu itself uses (`find_reasonable_scale_bar_length`)."""
    return an.find_reasonable_scale_bar_length(n_cols, dx_res, unit=unit)
