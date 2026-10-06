# -*- coding: utf-8 -*-
"""
Interactive 3D Riemann-sum demo -- the 2D-domain analogue of
triangle_riemann_demo.py.

triangle_riemann_demo.py showed that "distance to the nearest edge" of a 1D
segment of length BASE forms a triangle/tent (peak BASE/2 at the center).
Its average height over the segment is BASE/4, so average*4 recovers BASE.

Here the domain is 2D, side/diameter BASE, and "distance to the nearest
edge" forms a cone-like solid of apex height HEIGHT=BASE/2 at the center --
two shape options, selectable live:

  - Square  -> right SQUARE PYRAMID
  - Circle  -> right CONE

Both give the SAME average-height-to-apex ratio (1/3, a general property of
any linear "cone" profile regardless of its base shape), so both use the
same factor: average*6 recovers BASE (vs. *4 for the 1D segment/triangle).
That's the only thing that changed going from 1D to 2D -- the shape of the
base doesn't matter, only its dimensionality.

  - Slider: bar (grid cell) width (log-scaled, 0.01 to 10).
  - Buttons: Min / Mean / Max -- selects which rule sets each cell's height
    (the 4 corners for min/max, the cell center for mean -- same idea as
    the 1D script's left/right endpoints and midpoint).
  - Radio buttons: Square / Circle -- selects the domain shape.
  - Left panel: the solid (wireframe) with its current 3D bars drawn
    inside/around it, and the resulting volume-based metric vs. the true
    value (100). Rendering is capped at DISPLAY_MAX_CELLS bars (3D bar
    plots get slow well before a 2D grid would need to be), so very fine
    slider settings show a coarser grid than the number implies -- the
    title reports the effective width actually used.
  - Right panel: bar width swept from 10 down to 0.01 (log-spaced),
    computed at a finer, render-free resolution (SWEEP_MAX_CELLS), showing
    the metric for all three rules against the true-value reference line,
    for whichever shape is currently selected.

Run directly (needs a display / interactive backend):
    python pyramid_riemann_demo.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)

BASE = 100.0
HEIGHT = 50.0  # = BASE/2, the apex height for both shapes
RADIUS = BASE / 2.0  # circle radius, so its diameter also equals BASE

WIDTH_MIN, WIDTH_MAX = 0.01, 10.0
SWEEP_POINTS = 200
MODES = ["min", "mean", "max"]
MODE_COLORS = {"min": "#d62728", "mean": "#2ca02c", "max": "#1f77b4"}
SHAPES = ["Square", "Circle"]

DISPLAY_MAX_CELLS = 900       # cap for rendered 3D bars (bar3d gets slow well before this)
SWEEP_MAX_CELLS = 4_000_000   # cap for the render-free convergence sweep


def pyramid_z(x, y):
    """Height of the square pyramid at (x, y): HEIGHT * (distance to the
    nearest edge of the square [0,BASE]x[0,BASE]) / (BASE/2)."""
    x = np.clip(x, 0.0, BASE)
    y = np.clip(y, 0.0, BASE)
    dist = np.minimum(np.minimum(x, BASE - x), np.minimum(y, BASE - y))
    return HEIGHT * dist / (BASE / 2.0)


def cone_z(x, y):
    """Height of the cone at (x, y): HEIGHT * (distance to the nearest edge
    of the circle inscribed in [0,BASE]x[0,BASE]) / RADIUS, zero outside
    the circle."""
    cx = cy = BASE / 2.0
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    dist = np.maximum(RADIUS - r, 0.0)
    return HEIGHT * dist / RADIUS


SHAPE_Z_FN = {"Square": pyramid_z, "Circle": cone_z}
SHAPE_BASE_AREA = {"Square": BASE ** 2, "Circle": np.pi * RADIUS ** 2}
TRUE_VOLUME = {shape: (1.0 / 3.0) * SHAPE_BASE_AREA[shape] * HEIGHT for shape in SHAPES}


def to_metric(volume, shape):
    """volume / base_area * 6 -- the average height over the base, times 6
    (vs. *4 for the 1D segment/triangle case). Shape-independent: both the
    pyramid and the cone give the same true value (BASE)."""
    return volume / SHAPE_BASE_AREA[shape] * 6.0


TRUE_METRIC = 2.0 * HEIGHT  # == to_metric(TRUE_VOLUME[shape], shape) for either shape


def bar_edges(width, max_cells=None):
    """1D grid edges over [0, BASE] at the given width, coarsened (fewer,
    wider cells) if needed so the resulting n x n grid stays within
    max_cells total cells. Returns (edges, effective_width)."""
    if max_cells is not None:
        min_width = BASE / np.sqrt(max_cells)
        width = max(width, min_width)
    n = int(np.ceil(BASE / width))
    edges = np.arange(n + 1) * width
    edges[edges > BASE] = BASE
    return edges, width


def riemann_volume(width, mode, shape, max_cells=None):
    """Total volume (and the grid edges / per-cell heights / effective
    width) of the box approximation for the given cell width, height rule
    ("min"/"mean"/"max" over each cell), and domain shape."""
    z_fn = SHAPE_Z_FN[shape]
    edges, eff_width = bar_edges(width, max_cells=max_cells)
    left, right = edges[:-1], edges[1:]

    XE, YE = np.meshgrid(edges, edges)  # (n+1, n+1)
    corner_z = z_fn(XE, YE)
    z00, z01 = corner_z[:-1, :-1], corner_z[:-1, 1:]
    z10, z11 = corner_z[1:, :-1], corner_z[1:, 1:]

    if mode == "min":
        heights = np.minimum(np.minimum(z00, z01), np.minimum(z10, z11))
    elif mode == "max":
        heights = np.maximum(np.maximum(z00, z01), np.maximum(z10, z11))
    else:  # "mean": cell-center sample
        centers = (left + right) / 2.0
        XC, YC = np.meshgrid(centers, centers)
        heights = z_fn(XC, YC)

    cell_widths = np.diff(edges)
    cell_area = cell_widths[:, None] * cell_widths[None, :]
    volume = float(np.sum(heights * cell_area))

    return volume, edges, heights, eff_width


def main():
    state = {"mode": "mean", "width": 1.0, "shape": "Square"}

    fig = plt.figure(figsize=(11.5, 5.5))
    ax_pyr = fig.add_subplot(1, 2, 1, projection="3d")
    ax_conv = fig.add_axes([0.56, 0.22, 0.40, 0.70])
    marker = {"artist": None}

    def redraw_conv():
        ax_conv.clear()
        shape = state["shape"]
        widths_sweep = np.geomspace(WIDTH_MAX, WIDTH_MIN, SWEEP_POINTS)
        for m in MODES:
            vol_sweep = np.array(
                [riemann_volume(w, m, shape, max_cells=SWEEP_MAX_CELLS)[0] for w in widths_sweep]
            )
            metric_sweep = to_metric(vol_sweep, shape)
            ax_conv.plot(widths_sweep, metric_sweep, label=m, color=MODE_COLORS[m])
        ax_conv.axhline(TRUE_METRIC, color="black", linestyle="--", linewidth=1,
                         label=f"true value ({TRUE_METRIC:.0f})")
        ax_conv.set_xscale("log")
        ax_conv.invert_xaxis()  # left = coarse (width=10), right = fine (width=0.01)
        ax_conv.set_xlabel("bar width")
        ax_conv.set_ylabel("volume / base_area × 6  (mean height × 6)")
        ax_conv.set_title(f"Metric vs. bar width  ({shape.lower()} -> "
                           f"{'pyramid' if shape == 'Square' else 'cone'})")
        ax_conv.legend(loc="upper left")
        marker["artist"], = ax_conv.plot([state["width"]], [TRUE_METRIC], "o", color="black",
                                          markersize=9, zorder=5, markeredgecolor="white")

    def redraw_pyr():
        width, mode, shape = state["width"], state["mode"], state["shape"]
        z_fn = SHAPE_Z_FN[shape]
        volume, edges, heights, eff_width = riemann_volume(width, mode, shape, max_cells=DISPLAY_MAX_CELLS)
        metric = to_metric(volume, shape)

        ax_pyr.clear()
        lin = np.linspace(0, BASE, 60)
        Xs, Ys = np.meshgrid(lin, lin)
        ax_pyr.plot_wireframe(Xs, Ys, z_fn(Xs, Ys), color="black", linewidth=0.4, alpha=0.5)

        cell_widths = np.diff(edges)
        xpos, ypos = np.meshgrid(edges[:-1], edges[:-1])
        dx = np.broadcast_to(cell_widths[None, :], heights.shape)
        dy = np.broadcast_to(cell_widths[:, None], heights.shape)
        keep = heights.ravel() > 1e-9  # skip zero-height cells (e.g. outside the circle)
        ax_pyr.bar3d(xpos.ravel()[keep], ypos.ravel()[keep], np.zeros(keep.sum()),
                     dx.ravel()[keep], dy.ravel()[keep], heights.ravel()[keep],
                     color=MODE_COLORS[mode], alpha=0.6, shade=True)

        ax_pyr.set_xlim(0, BASE)
        ax_pyr.set_ylim(0, BASE)
        ax_pyr.set_zlim(0, HEIGHT + 5)
        cap_note = "" if np.isclose(eff_width, width) else f" (display capped from {width:.4g})"
        shape_solid = "pyramid" if shape == "Square" else "cone"
        ax_pyr.set_title(
            f"{shape} -> {shape_solid}   mode={mode}   width={eff_width:.4g}{cap_note}   cells={keep.sum()}\n"
            f"volume/base_area×6 = {metric:.2f}   (true={TRUE_METRIC:.0f}, error={metric - TRUE_METRIC:+.2f})"
        )

        marker["artist"].set_data([width], [metric])
        fig.canvas.draw_idle()

    # --- slider (log-scaled internally; label shows the real bar width) ---
    ax_slider = fig.add_axes([0.15, 0.08, 0.7, 0.04])
    slider = Slider(ax_slider, "Bar width", np.log10(WIDTH_MIN), np.log10(WIDTH_MAX),
                     valinit=np.log10(state["width"]))
    slider.valtext.set_text(f"{state['width']:.4g}")

    def on_slider(val):
        state["width"] = 10 ** val
        slider.valtext.set_text(f"{state['width']:.4g}")
        redraw_pyr()

    slider.on_changed(on_slider)

    # --- mode buttons ---
    button_axes = [fig.add_axes([0.06 + i * 0.13, 0.02, 0.11, 0.05]) for i in range(3)]
    buttons = [Button(ax, label.capitalize()) for ax, label in zip(button_axes, MODES)]

    def make_mode_handler(m):
        def handler(_event):
            state["mode"] = m
            redraw_pyr()
        return handler

    for b, m in zip(buttons, MODES):
        b.on_clicked(make_mode_handler(m))

    # --- shape radio buttons ---
    ax_shape = fig.add_axes([0.475, 0.005, 0.075, 0.10])
    ax_shape.set_title("Domain", fontsize=8)
    shape_radio = RadioButtons(ax_shape, SHAPES, active=0)

    def on_shape(label):
        state["shape"] = label
        redraw_conv()
        redraw_pyr()

    shape_radio.on_clicked(on_shape)

    redraw_conv()
    redraw_pyr()
    plt.show()


if __name__ == "__main__":
    main()
