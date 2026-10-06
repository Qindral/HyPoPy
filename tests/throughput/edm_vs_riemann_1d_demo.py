# -*- coding: utf-8 -*-
"""
1D demonstration of WHY the real pipeline (Euclidean Distance Map /
distance_transform_edt) sits systematically closer to the "max" curve than
to the "mean" curve of the analytical Riemann sum, even though both are
supposedly computing the same thing (6x / 4x mean distance-to-boundary).

Same 1D segment as triangle_riemann_demo.py: an interval [0, BASE], "distance
to nearest edge" forming a tent (peak BASE/2 at the center, apex HEIGHT).
True mean distance = BASE/4, so metric = mean*4 recovers BASE exactly.

  RIEMANN (as in triangle_riemann_demo.py): samples the EXACT continuous
  distance-to-edge function at bar corners (min/max) or the bar midpoint
  (mean) -- pure math, no pixels.

  EDM (as the real pipeline actually does it): rasterize the segment into a
  1D binary array (background-padded, see synthetic_pore_sweep.py's
  PAD_PIXELS fix) and run scipy.ndimage.distance_transform_edt on it, i.e.
  the exact function Analysis_neu.py uses (just in 1D here instead of 2D).

--- The mechanism (proven exactly on a 6-pixel toy example below) ---
distance_transform_edt measures distance in whole PIXEL-INDEX steps to the
nearest background pixel. For a foreground pixel i pixels in from an edge
(0-indexed), EDT reports (i+1)*pixelwidth (integer steps to the background
pixel just outside). The TRUE continuous distance from that pixel's CENTER
to the true edge is (i+0.5)*pixelwidth. So:
    EDT_distance - true_distance = +0.5 * pixelwidth,  EXACTLY, always positive.
This is not noise or an approximation error that can go either way like the
Riemann sum's corner sampling -- it's a constant, one-directional bias baked
into how a discrete distance transform works at all. It propagates directly
into the reported metric: since metric = correction_factor * mean(distance),
a constant +0.5*pixelwidth bias in every pixel's distance becomes a
constant +(correction_factor/2)*pixelwidth bias in the metric -- here,
correction_factor=4 (the 1D/triangle convention), so bias ~= 2*pixelwidth.
This is why the pipeline curve sits above the Riemann curve at any given
resolution, and why it looks closer to "max" than to "mean": it is not
sampling more conservatively/liberally like the min/mean/max rules do, it
has an entirely different, always-positive source of error on top.

Run:
    python edm_vs_riemann_1d_demo.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

BASE = 100.0
HEIGHT = 50.0  # = BASE/2
TRUE_METRIC = 2.0 * HEIGHT  # = BASE = 100, same convention as triangle_riemann_demo.py

WIDTH_MAX, WIDTH_MIN = 10.0, 0.01
SWEEP_POINTS = 40
MODES = ["min", "mean", "max"]
MODE_COLORS = {"min": "#d62728", "mean": "#2ca02c", "max": "#1f77b4"}


def edge_y(x):
    """Tent function: distance to the nearest edge of [0, BASE], scaled so
    the apex (at BASE/2) is HEIGHT."""
    x = np.clip(x, 0.0, BASE)
    return HEIGHT * np.minimum(x, BASE - x) / (BASE / 2.0)


# ---------------------------------------------------------------------------
# Method 1: Riemann sum on the exact continuous function (triangle_riemann_demo.py)
# ---------------------------------------------------------------------------
def riemann_metric(width, mode):
    n = int(np.ceil(BASE / width))
    edges = np.arange(n + 1) * width
    edges[edges > BASE] = BASE
    left, right = edges[:-1], edges[1:]
    keep = right > left
    left, right = left[keep], right[keep]
    y_left, y_right = edge_y(left), edge_y(right)

    if mode == "min":
        heights = np.minimum(y_left, y_right)
    elif mode == "max":
        heights = np.maximum(y_left, y_right)
    else:
        heights = edge_y((left + right) / 2.0)

    area = float(np.sum(heights * (right - left)))
    return area / BASE * 4.0


# ---------------------------------------------------------------------------
# Method 2: real EDM/pipeline approach -- rasterize, then distance_transform_edt
# ---------------------------------------------------------------------------
def edm_metric(width, pad=4, correct=False):
    """correct=True subtracts the exact, provable +0.5-pixel EDT bias from
    the RAW pixel-index distance (i.e. before scaling to physical units --
    the bias is a constant 0.5 in pixel-index units, not 0.5*pixelwidth,
    see the mechanism printed below), which is the direct pipeline analogue
    of `(dist_array - 0.5) / dx_res` in Analysis_neu._compute_pore_stats."""
    n = max(1, int(round(BASE / width)))
    img = np.pad(np.ones(n, dtype=np.uint8), pad)
    dist_px = distance_transform_edt(img).astype(float)
    fg_px = dist_px[pad:pad + n]
    if correct:
        fg_px = fg_px - 0.5
    fg_um = fg_px * width
    return float(np.mean(fg_um)) * 4.0, n


def main():
    # --- the exact 6-pixel mechanism, printed for reference ---
    print("=== The mechanism, on a tiny 6-pixel example (pixelwidth=1) ===")
    n, pw = 6, 1.0
    true_dist = (np.arange(n) + 0.5) * pw
    true_dist = np.minimum(true_dist, n * pw - true_dist)
    edt = distance_transform_edt(np.pad(np.ones(n, dtype=np.uint8), 2)).astype(float)[2:2 + n] * pw
    print(f"  true continuous distance (pixel centers): {true_dist}  mean={true_dist.mean():.3f}")
    print(f"  EDT discrete distance:                    {edt}  mean={edt.mean():.3f}")
    print(f"  bias = EDT_mean - true_mean = {edt.mean() - true_dist.mean():.3f}  "
          f"(exactly 0.5*pixelwidth = {0.5*pw:.3f})")
    print()

    widths = np.geomspace(WIDTH_MAX, WIDTH_MIN, SWEEP_POINTS)
    riemann = {m: np.array([riemann_metric(w, m) for w in widths]) for m in MODES}
    edm = np.array([edm_metric(w)[0] for w in widths])
    edm_corrected = np.array([edm_metric(w, correct=True)[0] for w in widths])
    predicted_bias = 2.0 * widths  # (correction_factor/2) * pixelwidth, correction_factor=4

    print("=== Sweep summary (TRUE_METRIC = 100) ===")
    for i in [0, SWEEP_POINTS // 2, SWEEP_POINTS - 1]:
        w = widths[i]
        print(f"width={w:8.4f}: riemann(mean)={riemann['mean'][i]:8.4f}  edm={edm[i]:8.4f}  "
              f"edm_corrected={edm_corrected[i]:8.4f}  "
              f"observed_diff={edm[i]-riemann['mean'][i]:+7.4f}  predicted_diff={predicted_bias[i]:+7.4f}")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in MODES:
        ax.plot(widths, riemann[m], color=MODE_COLORS[m], linestyle="-", label=f"Riemann ({m})")
    ax.plot(widths, edm, color="black", linestyle="--", marker="o", markersize=3,
             label="EDM / pipeline (distance_transform_edt)")
    ax.plot(widths, edm_corrected, color="black", linestyle="-", marker="^", markersize=3,
             label="EDM corrected (-0.5 px before scaling)")
    ax.plot(widths, riemann["mean"] + predicted_bias, color="gray", linestyle=":",
             linewidth=2, label="Riemann(mean) + 0.5*pixelwidth*4 (predicted EDM bias)")
    ax.axhline(TRUE_METRIC, color="black", linestyle=":", linewidth=1, label=f"true value ({TRUE_METRIC:.0f})")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("bar / pixel width")
    ax.set_ylabel("metric")
    ax.set_title("1D triangle: Riemann sum vs. discrete distance transform (EDM)")
    ax.legend(loc="upper left", fontsize=8)
    out_path = os.path.join(out_dir, "edm_vs_riemann_1d.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
