# -*- coding: utf-8 -*-
"""
Direct comparison of the two calculation methods used elsewhere in this
folder, on the SAME arrangement of squares and circles:

  Method A ("analytical/Riemann"), as in multi_circle_cone_demo.py:
    the exact continuous "distance to nearest edge" height field for the
    union of objects, integrated via a Riemann sum (grid of bars), divided
    by the TRUE analytical base area, times 6. No image, no pixels-as-such,
    no Analysis_neu involved -- pure geometry.

  Method B ("real pipeline"), as in synthetic_pore_sweep.py:
    the SAME arrangement rasterized into an actual binary pore/background
    image at a given pixel width, then run through Analysis_neu.py's real,
    unmodified `process_single_file` -- i.e. the actual production
    distance_transform_edt + mean-diameter computation a real micrograph
    would go through.

Both reduce to the same formula (6 x mean distance-to-boundary -- see
Analysis_neu._compute_pore_stats and the module docstring of
synthetic_pore_sweep.py), so they SHOULD converge to the same true value as
resolution improves. Sweeping the (shared) grid/pixel width from coarse to
fine and plotting both together shows how closely they actually track each
other, and where they don't.

The rasterizer here generalizes synthetic_pore_sweep.py's bug-fixed
boundary logic (Euclidean nearest-point overlap test for circles, interval
overlap for squares -- corner-only tests silently miss curved-boundary
slivers) to an arbitrary number of squares/circles, and pads every raster
with a small background margin (see PAD_PIXELS) -- without it, a shape
touching the array edge breaks distance_transform_edt and badly inflates
the result (found and fixed in synthetic_pore_sweep.py; same fix applies
here since the same underlying function is used).

Run:
    python arrangement_comparison_demo.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

# hypopy_pore_analysis.py (sibling module in tests/throughput/) is the single
# canonical entry point into Analysis_neu.py's real pipeline -- see its
# module docstring.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hypopy_pore_analysis as hpa

# ---------------------------------------------------------------------------
# Configuration: the SAME arrangement multi_circle_cone_demo.py verified
# ("q" = square, side = size; "s" = sphere/circle, diameter = size)
# ---------------------------------------------------------------------------
OBJECTS = [("q", 100.0), ("s", 10.0), ("q", 5.0), ("s", 1.0)]
GAP = 10.0  # gap between adjacent objects' edges (must be > 0: non-overlapping)

WIDTH_MAX, WIDTH_MIN = 10.0, 0.02
SWEEP_POINTS = 22

# Method-A (Riemann) / Method-B (pipeline) rules, paired for comparison:
#   "min"/"inside"   -- conservative (corners / fully-inside-pixel rule)
#   "mean"/"center"  -- midpoint rule / pixel-center rule
#   "max"/"outside"  -- liberal (corners / any-overlap-pixel rule)
RULE_PAIRS = [("min", "inside"), ("mean", "center"), ("max", "outside")]
RULE_COLORS = {"min": "#d62728", "mean": "#2ca02c", "max": "#1f77b4"}

SUPERSAMPLE = 8
PAD_PIXELS = 2          # background padding, in pixels -- see module docstring
MAX_PIXELS = 1_500_000  # shared resolution cap for BOTH methods at each width


# ---------------------------------------------------------------------------
# Geometry: lay out non-overlapping squares/circles (as multi_circle_cone_demo.py)
# ---------------------------------------------------------------------------
def layout_objects(objects, gap=GAP):
    half_sizes = [size / 2.0 for (_, size) in objects]
    max_h = max(half_sizes)
    laid_out = []
    x = half_sizes[0]
    for i, ((shape, _), h) in enumerate(zip(objects, half_sizes)):
        if i > 0:
            x += half_sizes[i - 1] + gap + h
        laid_out.append((shape, x, max_h, h))
    domain_width = x + half_sizes[-1]
    domain_height = 2.0 * max_h
    return laid_out, domain_width, domain_height


OBJECTS_LAID_OUT, DOMAIN_W, DOMAIN_H = layout_objects(OBJECTS)


def _volume_area(shape, h):
    if shape == "s":
        return (np.pi / 3.0) * h ** 3, np.pi * h ** 2
    else:  # "q"
        return (4.0 / 3.0) * h ** 3, 4.0 * h ** 2


_va = [_volume_area(shape, h) for shape, _, _, h in OBJECTS_LAID_OUT]
TRUE_VOLUME = sum(v for v, _ in _va)
TRUE_AREA = sum(a for _, a in _va)
TRUE_METRIC = 6.0 * TRUE_VOLUME / TRUE_AREA  # ground truth: area-weighted mean size


# ---------------------------------------------------------------------------
# Method A: exact continuous height field + Riemann sum (no image at all)
# ---------------------------------------------------------------------------
def multi_object_z(x, y):
    z = np.zeros_like(np.asarray(x, dtype=float))
    for shape, cx, cy, h in OBJECTS_LAID_OUT:
        if shape == "s":
            d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        else:
            d = np.maximum(np.abs(x - cx), np.abs(y - cy))
        z = np.maximum(z, np.maximum(h - d, 0.0))
    return z


def effective_width(width, max_cells=MAX_PIXELS):
    min_w = np.sqrt((DOMAIN_W * DOMAIN_H) / max_cells)
    return max(width, min_w)


def riemann_metric(width, mode):
    eff_w = effective_width(width)
    nx = int(np.ceil(DOMAIN_W / eff_w))
    ny = int(np.ceil(DOMAIN_H / eff_w))
    x_edges = np.arange(nx + 1) * eff_w
    y_edges = np.arange(ny + 1) * eff_w
    XE, YE = np.meshgrid(x_edges, y_edges)
    corner_z = multi_object_z(XE, YE)
    z00, z01 = corner_z[:-1, :-1], corner_z[:-1, 1:]
    z10, z11 = corner_z[1:, :-1], corner_z[1:, 1:]

    if mode == "min":
        heights = np.minimum(np.minimum(z00, z01), np.minimum(z10, z11))
    elif mode == "max":
        heights = np.maximum(np.maximum(z00, z01), np.maximum(z10, z11))
    else:
        xc = (x_edges[:-1] + x_edges[1:]) / 2.0
        yc = (y_edges[:-1] + y_edges[1:]) / 2.0
        XC, YC = np.meshgrid(xc, yc)
        heights = multi_object_z(XC, YC)

    dx, dy = np.diff(x_edges), np.diff(y_edges)
    volume = float(np.sum(heights * (dy[:, None] * dx[None, :])))
    return 6.0 * volume / TRUE_AREA, eff_w


# ---------------------------------------------------------------------------
# Method B: rasterize to a real binary image, run Analysis_neu's real pipeline
# ---------------------------------------------------------------------------
def mask_fn_multi(X, Y):
    result = np.zeros(np.broadcast(X, Y).shape, dtype=bool)
    for shape, cx, cy, h in OBJECTS_LAID_OUT:
        if shape == "s":
            result |= (X - cx) ** 2 + (Y - cy) ** 2 <= h ** 2
        else:
            result |= (X >= cx - h) & (X <= cx + h) & (Y >= cy - h) & (Y <= cy + h)
    return result


def rasterize_objects(pixelwidth, mode, supersample=SUPERSAMPLE, pad_pixels=PAD_PIXELS):
    """Same boundary-safe logic as synthetic_pore_sweep.py's rasterize(),
    generalized to a list of objects: corners are safe for "fully inside"
    (convexity), but "fully outside" needs the true nearest-point distance
    for circles and an interval-overlap test for squares -- corner-only
    tests can silently miss a curved-boundary sliver. Padded with
    `pad_pixels` of background on every side (see module docstring)."""
    n_cols = max(1, int(round(DOMAIN_W / pixelwidth)))
    n_rows = max(1, int(round(DOMAIN_H / pixelwidth)))
    x_edges = np.arange(n_cols + 1) * pixelwidth
    y_edges = np.arange(n_rows + 1) * pixelwidth
    XE, YE = np.meshgrid(x_edges, y_edges)

    if mode == "center":
        cx_ = (np.arange(n_cols) + 0.5) * pixelwidth
        cy_ = (np.arange(n_rows) + 0.5) * pixelwidth
        XC, YC = np.meshgrid(cx_, cy_)
        img = mask_fn_multi(XC, YC).astype(np.uint8)
    elif mode in ("inside", "area", "outside"):
        cell_x0, cell_x1 = XE[:-1, :-1], XE[:-1, 1:]
        cell_y0, cell_y1 = YE[:-1, :-1], YE[1:, :-1]
        fully_inside = np.zeros((n_rows, n_cols), dtype=bool)
        any_overlap = np.zeros((n_rows, n_cols), dtype=bool)

        for shape, cx, cy, h in OBJECTS_LAID_OUT:
            if shape == "s":
                corner_in = (XE - cx) ** 2 + (YE - cy) ** 2 <= h ** 2
                nearest_x = np.clip(cx, cell_x0, cell_x1)
                nearest_y = np.clip(cy, cell_y0, cell_y1)
                overlap = (nearest_x - cx) ** 2 + (nearest_y - cy) ** 2 <= h ** 2
            else:
                x0, x1, y0, y1 = cx - h, cx + h, cy - h, cy + h
                corner_in = (XE >= x0) & (XE <= x1) & (YE >= y0) & (YE <= y1)
                overlap = (cell_x1 > x0) & (cell_x0 < x1) & (cell_y1 > y0) & (cell_y0 < y1)

            c00, c01 = corner_in[:-1, :-1], corner_in[:-1, 1:]
            c10, c11 = corner_in[1:, :-1], corner_in[1:, 1:]
            fully_inside |= c00 & c01 & c10 & c11
            any_overlap |= overlap

        fully_outside = ~any_overlap
        boundary = ~fully_inside & ~fully_outside
        img = fully_inside.astype(np.uint8)

        rows_b, cols_b = np.nonzero(boundary)
        if rows_b.size:
            S = supersample
            offsets = (np.arange(S) + 0.5) / S * pixelwidth
            X = np.broadcast_to(cols_b[:, None, None] * pixelwidth + offsets[None, None, :], (rows_b.size, S, S))
            Y = np.broadcast_to(rows_b[:, None, None] * pixelwidth + offsets[None, :, None], (rows_b.size, S, S))
            fraction = mask_fn_multi(X, Y).mean(axis=(1, 2))
            if mode == "inside":
                vals = fraction >= (1.0 - 1e-9)
            elif mode == "area":
                vals = fraction > 0.5
            else:
                vals = fraction > 0.0
            img[rows_b, cols_b] = vals.astype(np.uint8)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    img = np.pad(img, pad_pixels, mode="constant", constant_values=0)
    return img


def pipeline_metric(width, mode):
    eff_w = effective_width(width)
    img = rasterize_objects(eff_w, mode)
    dx_res = 1.0 / eff_w
    result = hpa.analyze_binary(img, dx_res)
    return result["pore_diameter_um"], eff_w


def pipeline_metric_corrected(width, mode):
    """Same rasterization as pipeline_metric(), but the distance transform
    is computed directly here (not via Analysis_neu.process_single_file) so
    the exact +0.5-pixel EDT bias (proven in edm_vs_riemann_1d_demo.py) can
    be subtracted BEFORE scaling to physical units -- the 2D analogue of
    `(dist_array - 0.5) / dx_res` instead of `dist_array / dx_res` in
    Analysis_neu._compute_pore_stats. Since the edge correction became
    HyPoPy's standard (hypopy_publication/edge_correction.py), Analysis_neu
    applies it itself, so pipeline_metric() now gives the same value and the
    two curves coincide; this hand-written version is kept as a cross-check."""
    eff_w = effective_width(width)
    img = rasterize_objects(eff_w, mode)
    dist_px = distance_transform_edt(img).astype(float)
    fg = dist_px > 0
    dist_um_corrected = (dist_px[fg] - 0.5) * eff_w
    metric = float(np.mean(dist_um_corrected)) * 6.0
    return metric, eff_w


def main():
    widths = np.geomspace(WIDTH_MAX, WIDTH_MIN, SWEEP_POINTS)

    riemann_curves = {r: np.zeros(SWEEP_POINTS) for r, _ in RULE_PAIRS}
    pipeline_curves = {p: np.zeros(SWEEP_POINTS) for _, p in RULE_PAIRS}
    pipeline_corrected_curves = {p: np.zeros(SWEEP_POINTS) for _, p in RULE_PAIRS}

    for i, w in enumerate(widths):
        for r_mode, p_mode in RULE_PAIRS:
            riemann_curves[r_mode][i], _ = riemann_metric(w, r_mode)
            pipeline_curves[p_mode][i], _ = pipeline_metric(w, p_mode)
            pipeline_corrected_curves[p_mode][i], _ = pipeline_metric_corrected(w, p_mode)
        print(f"[{i + 1}/{SWEEP_POINTS}] width={w:.4g} done")

    print(f"\nTRUE_METRIC (analytical, exact) = {TRUE_METRIC:.4f}")
    for r_mode, p_mode in RULE_PAIRS:
        finest_r = riemann_curves[r_mode][-1]
        finest_p = pipeline_curves[p_mode][-1]
        finest_pc = pipeline_corrected_curves[p_mode][-1]
        print(f"  rule {r_mode:5s}/{p_mode:7s}: Riemann@finest={finest_r:.3f}   "
              f"pipeline@finest={finest_p:.3f} (diff={finest_p - finest_r:+.3f})   "
              f"pipeline_corrected@finest={finest_pc:.3f} (diff={finest_pc - finest_r:+.3f})")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    plot_comparison(widths, riemann_curves, pipeline_curves, pipeline_corrected_curves, out_dir)


def plot_comparison(widths, riemann_curves, pipeline_curves, pipeline_corrected_curves, out_dir):
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for r_mode, p_mode in RULE_PAIRS:
        color = RULE_COLORS[r_mode]
        ax.plot(widths, riemann_curves[r_mode], color=color, linestyle="-",
                marker="o", markersize=3, label=f"Riemann ({r_mode})")
        ax.plot(widths, pipeline_curves[p_mode], color=color, linestyle="--",
                marker="s", markersize=3, label=f"pipeline ({p_mode})")
        ax.plot(widths, pipeline_corrected_curves[p_mode], color=color, linestyle="-.",
                marker="^", markersize=3, label=f"pipeline corrected ({p_mode})")
    ax.axhline(TRUE_METRIC, color="black", linestyle=":", linewidth=1.5,
               label=f"true value ({TRUE_METRIC:.2f})")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("grid / pixel width")
    ax.set_ylabel("mean-size metric")
    objects_label = ", ".join(f"{shape}{size:g}" for shape, size in OBJECTS)
    ax.set_title(f"Analytical Riemann sum vs. real Analysis_neu pipeline (raw + -0.5px corrected)\nobjects: {objects_label}")
    ax.legend(loc="upper left", fontsize=7, ncol=3)

    out_path = os.path.join(out_dir, "arrangement_comparison.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
