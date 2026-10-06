# -*- coding: utf-8 -*-
"""
Interactive 3D Riemann-sum demo -- several non-overlapping objects of
different sizes AND shapes at once.

Extends pyramid_riemann_demo.py's two shapes (square -> pyramid, circle ->
cone) to several objects side by side (2 to 4 of them). Each entry in
OBJECTS is a (shape, size) pair:
    "q"  = square (side length = size)   -> right SQUARE PYRAMID
    "s"  = sphere/circle (diameter = size) -> right CONE
This script ships with 4: OBJECTS = [("q",100), ("s",10), ("q",5), ("s",1)]
-- edit OBJECTS below to change shapes, sizes, or how many (2 to 4).

They are laid out in a row with a gap between them (see layout_objects), so
they never overlap: every point in the domain belongs to at most one
object, and the total height function is just the elementwise max of each
individual pyramid/cone (zero wherever no object covers that point).

--- The clean analytical solution ---
Per object i, apex height H_i = size_i / 2 in both cases (half the side for
a square, the radius for a circle). As found in pyramid_riemann_demo.py,
volume = (1/3) * base_area * height holds for BOTH shapes, so the
average-height-to-apex ratio is 1/3 regardless of which shape it is:
    circle: area_i = pi*(size_i/2)^2,  volume_i = (pi/3)*(size_i/2)^3
    square: area_i = size_i^2,         volume_i = (1/3)*size_i^2*(size_i/2)
Summed over all objects:  V = sum(volume_i),  A = sum(area_i)
    metric = 6 * V / A
is the AREA-WEIGHTED MEAN SIZE of the objects -- exactly analogous to what
Analysis_neu.py's mean-pore-diameter computation does on a real image with
several differently-sized (and possibly differently-shaped) pores: pixels
belonging to the biggest pore dominate the average, regardless of shape.

  - Slider: bar (grid cell) width (log-scaled, 0.01 to 10).
  - Buttons: Min / Mean / Max -- selects which rule sets each cell's height
    (the 4 corners for min/max, the cell center for mean).
  - Left panel: all objects side by side with their current 3D bars, and
    the resulting metric vs. the true (analytical) value.
  - Right panel: bar width swept from 10 down to 0.01 (log-spaced), showing
    the metric for all three rules against the true-value reference line.

Run directly (needs a display / interactive backend):
    python multi_circle_cone_demo.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)

# --- configuration: 2 to 4 objects, given as (shape, size) pairs ---
# shape: "q" = square (side = size), "s" = sphere/circle (diameter = size)
OBJECTS = [("q", 100.0), ("s", 100.0), ("q", 100.0), ("s", 100.0)]
GAP = -80.0  # gap between adjacent objects' edges (must be > 0: non-overlapping)

WIDTH_MIN, WIDTH_MAX = 0.01, 10.0
SWEEP_POINTS = 200
MODES = ["min", "mean", "max"]
MODE_COLORS = {"min": "#d62728", "mean": "#2ca02c", "max": "#1f77b4"}
SHAPE_NAMES = {"q": "square", "s": "sphere"}

DISPLAY_MAX_CELLS = 900       # cap for rendered 3D bars (bar3d gets slow well before this)
SWEEP_MAX_CELLS = 4_000_000   # cap for the render-free convergence sweep


def layout_objects(objects, gap=GAP):
    """Lay the objects out in a row, left to right, `gap` apart (edge to
    edge) so none overlap -- layout only depends on each object's half-size,
    identical for a square (half its side) or a circle (its radius).
    Returns (objects_laid_out, domain_width, domain_height), where
    objects_laid_out is a list of (shape, center_x, center_y, half_size)."""
    assert 2 <= len(objects) <= 4, "expects 2 to 4 objects"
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
    """(volume, base_area) for one object of the given shape and half-size
    h (radius for a circle, half side-length for a square)."""
    if shape == "s":
        return (np.pi / 3.0) * h ** 3, np.pi * h ** 2
    else:  # "q"
        return (4.0 / 3.0) * h ** 3, 4.0 * h ** 2


_vol_area = [_volume_area(shape, h) for shape, _, _, h in OBJECTS_LAID_OUT]
TRUE_VOLUME = sum(v for v, _ in _vol_area)
TRUE_AREA = sum(a for _, a in _vol_area)
TRUE_METRIC = 6.0 * TRUE_VOLUME / TRUE_AREA


def to_metric(volume):
    """volume / (true total base area) * 6 -- area-weighted mean size,
    same convention as pyramid_riemann_demo.py (shape-independent)."""
    return 6.0 * volume / TRUE_AREA


def object_dist(x, y, shape, cx, cy, h):
    """Distance to the nearest edge of a single object (circle or square)
    of half-size h centered at (cx, cy), clipped to >= 0 outside it."""
    if shape == "s":
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    else:  # "q"
        d = np.maximum(np.abs(x - cx), np.abs(y - cy))
    return np.maximum(h - d, 0.0)


def multi_object_z(x, y):
    """Height of the union of pyramids/cones at (x, y): the elementwise max
    over all objects of (half_size - distance to that object's edge),
    clipped to >= 0. Safe under non-overlap: at most one term is ever
    positive."""
    z = np.zeros_like(np.asarray(x, dtype=float))
    for shape, cx, cy, h in OBJECTS_LAID_OUT:
        z = np.maximum(z, object_dist(x, y, shape, cx, cy, h))
    return z


def make_grid(width, max_cells=None):
    """x/y grid edges over the domain rectangle at the given (square) cell
    width, coarsened if needed so the grid stays within max_cells total
    cells. Returns (x_edges, y_edges, effective_width)."""
    if max_cells is not None:
        min_width = np.sqrt((DOMAIN_W * DOMAIN_H) / max_cells)
        width = max(width, min_width)
    nx = int(np.ceil(DOMAIN_W / width))
    ny = int(np.ceil(DOMAIN_H / width))
    x_edges = np.arange(nx + 1) * width
    x_edges[x_edges > DOMAIN_W] = DOMAIN_W
    y_edges = np.arange(ny + 1) * width
    y_edges[y_edges > DOMAIN_H] = DOMAIN_H
    return x_edges, y_edges, width


def riemann_volume(width, mode, max_cells=None):
    """Total volume (and the grid edges / per-cell heights / effective
    width) of the box approximation for the given cell width and height
    rule ("min"/"mean"/"max" over each cell)."""
    x_edges, y_edges, eff_width = make_grid(width, max_cells=max_cells)

    XE, YE = np.meshgrid(x_edges, y_edges)  # (ny+1, nx+1)
    corner_z = multi_object_z(XE, YE)
    z00, z01 = corner_z[:-1, :-1], corner_z[:-1, 1:]
    z10, z11 = corner_z[1:, :-1], corner_z[1:, 1:]

    if mode == "min":
        heights = np.minimum(np.minimum(z00, z01), np.minimum(z10, z11))
    elif mode == "max":
        heights = np.maximum(np.maximum(z00, z01), np.maximum(z10, z11))
    else:  # "mean": cell-center sample
        xc = (x_edges[:-1] + x_edges[1:]) / 2.0
        yc = (y_edges[:-1] + y_edges[1:]) / 2.0
        XC, YC = np.meshgrid(xc, yc)
        heights = multi_object_z(XC, YC)

    dx = np.diff(x_edges)
    dy = np.diff(y_edges)
    cell_area = dy[:, None] * dx[None, :]
    volume = float(np.sum(heights * cell_area))

    return volume, x_edges, y_edges, heights, eff_width


def main():
    state = {"mode": "mean", "width": 1.0}

    fig = plt.figure(figsize=(12.5, 5.5))
    ax_pyr = fig.add_subplot(1, 2, 1, projection="3d")
    ax_conv = fig.add_axes([0.56, 0.22, 0.40, 0.70])

    # --- convergence panel: precomputed once, independent of live state ---
    widths_sweep = np.geomspace(WIDTH_MAX, WIDTH_MIN, SWEEP_POINTS)
    for m in MODES:
        vol_sweep = np.array([riemann_volume(w, m, max_cells=SWEEP_MAX_CELLS)[0] for w in widths_sweep])
        metric_sweep = to_metric(vol_sweep)
        ax_conv.plot(widths_sweep, metric_sweep, label=m, color=MODE_COLORS[m])
    ax_conv.axhline(TRUE_METRIC, color="black", linestyle="--", linewidth=1,
                     label=f"true value ({TRUE_METRIC:.2f})")
    ax_conv.set_xscale("log")
    ax_conv.invert_xaxis()  # left = coarse (width=10), right = fine (width=0.01)
    ax_conv.set_xlabel("bar width")
    ax_conv.set_ylabel("volume / true area × 6  (area-weighted mean size)")
    objects_label = ", ".join(f"{shape}{size:g}" for shape, size in OBJECTS)
    ax_conv.set_title(f"Metric vs. bar width  (objects: {objects_label})")
    ax_conv.legend(loc="upper left")
    marker, = ax_conv.plot([state["width"]], [TRUE_METRIC], "o", color="black",
                            markersize=9, zorder=5, markeredgecolor="white")

    def redraw():
        width, mode = state["width"], state["mode"]
        volume, x_edges, y_edges, heights, eff_width = riemann_volume(width, mode, max_cells=DISPLAY_MAX_CELLS)
        metric = to_metric(volume)

        ax_pyr.clear()
        lin_x = np.linspace(0, DOMAIN_W, int(80 * DOMAIN_W / DOMAIN_H))
        lin_y = np.linspace(0, DOMAIN_H, 80)
        Xs, Ys = np.meshgrid(lin_x, lin_y)
        ax_pyr.plot_wireframe(Xs, Ys, multi_object_z(Xs, Ys), color="black", linewidth=0.3, alpha=0.4)

        dx_cell = np.diff(x_edges)
        dy_cell = np.diff(y_edges)
        xpos, ypos = np.meshgrid(x_edges[:-1], y_edges[:-1])
        dx = np.broadcast_to(dx_cell[None, :], heights.shape)
        dy = np.broadcast_to(dy_cell[:, None], heights.shape)
        keep = heights.ravel() > 1e-9  # skip zero-height cells (gaps between objects)
        ax_pyr.bar3d(xpos.ravel()[keep], ypos.ravel()[keep], np.zeros(keep.sum()),
                     dx.ravel()[keep], dy.ravel()[keep], heights.ravel()[keep],
                     color=MODE_COLORS[mode], alpha=0.6, shade=True)

        ax_pyr.set_xlim(0, DOMAIN_W)
        ax_pyr.set_ylim(0, DOMAIN_H)
        ax_pyr.set_zlim(0, max(h for _, _, _, h in OBJECTS_LAID_OUT) + 5)
        cap_note = "" if np.isclose(eff_width, width) else f" (display capped from {width:.4g})"
        ax_pyr.set_title(
            f"mode={mode}   width={eff_width:.4g}{cap_note}   cells={keep.sum()}\n"
            f"metric = {metric:.3f}   (true={TRUE_METRIC:.3f}, error={metric - TRUE_METRIC:+.3f})"
        )

        marker.set_data([width], [metric])
        fig.canvas.draw_idle()

    # --- slider (log-scaled internally; label shows the real bar width) ---
    ax_slider = fig.add_axes([0.15, 0.08, 0.7, 0.04])
    slider = Slider(ax_slider, "Bar width", np.log10(WIDTH_MIN), np.log10(WIDTH_MAX),
                     valinit=np.log10(state["width"]))
    slider.valtext.set_text(f"{state['width']:.4g}")

    def on_slider(val):
        state["width"] = 10 ** val
        slider.valtext.set_text(f"{state['width']:.4g}")
        redraw()

    slider.on_changed(on_slider)

    # --- mode buttons ---
    button_axes = [fig.add_axes([0.06 + i * 0.14, 0.02, 0.12, 0.05]) for i in range(3)]
    buttons = [Button(ax, label.capitalize()) for ax, label in zip(button_axes, MODES)]

    def make_handler(m):
        def handler(_event):
            state["mode"] = m
            redraw()
        return handler

    for b, m in zip(buttons, MODES):
        b.on_clicked(make_handler(m))

    redraw()
    plt.show()


if __name__ == "__main__":
    main()
