# -*- coding: utf-8 -*-
"""
Interactive Riemann-sum demo.

Approximates the area of a right triangle (base=100, height=50, so the true
area is 0.5*base*height = 2500) by covering it with vertical bars, the same
"what counts as inside" idea as the min/center/area/outside pixelization
rules in synthetic_pore_sweep.py, but in 1D: each bar's height is either the
MIN, MEAN, or MAX of the triangle's edge over that bar's interval.

  - Slider: bar width (log-scaled, 0.01 to 10).
  - Buttons: Min / Mean / Max -- selects which rule sets each bar's height.
  - Left panel: the triangle with its current bars drawn inside it, and the
    resulting total area vs. the true area (2500).
  - Right panel: bar width swept from 10 down to 0.01 (log-spaced), showing
    the computed area for all three rules against the true-area reference
    line, with a marker at the slider's current position.

Run directly (needs a display / interactive backend):
    python triangle_riemann_demo.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt

BASE = 100.0
HEIGHT = 50.0
TRUE_AREA = 0.5 * BASE * HEIGHT


def to_metric(area):
    """area / x-distance (BASE) * 4 -- i.e. the average height over the
    base, times 4."""
    return area / BASE * 4.0


TRUE_METRIC = to_metric(TRUE_AREA)

WIDTH_MIN, WIDTH_MAX = 0.01, 10.0
SWEEP_POINTS = 200
MODES = ["min", "mean", "max"]
MODE_COLORS = {"min": "#d62728", "mean": "#2ca02c", "max": "#1f77b4"}


def edge_y(x):
    """Height of the triangle's hypotenuse at horizontal position x.
    Right triangle: (0, 0) -> (BASE/2, HEIGHT) -> (BASE, 0)."""
    x = np.clip(x, 0.0, BASE)
    return HEIGHT * np.minimum(x, BASE - x) / (BASE / 2.0)


def bar_edges(width):
    n = int(np.ceil(BASE / width))
    edges = np.arange(n + 1) * width
    edges[edges > BASE] = BASE
    return edges


def riemann_area(width, mode):
    """Total area (and per-bar left/right/height) of the bar approximation
    for the given bar width and height rule."""
    edges = bar_edges(width)
    left, right = edges[:-1], edges[1:]
    keep = right > left  # drop a degenerate zero-width tail, if any
    left, right = left[keep], right[keep]
    y_left, y_right = edge_y(left), edge_y(right)

    if mode == "min":
        heights = np.minimum(y_left, y_right)
    elif mode == "max":
        heights = np.maximum(y_left, y_right)
    else:  # "mean": midpoint rule (exact for a linear edge, at any width)
        heights = edge_y((left + right) / 2.0)

    areas = heights * (right - left)
    return float(areas.sum()), left, right, heights


EDM_PAD = 4  # background padding (pixels) so distance_transform_edt sees a real edge


def edm_values(width, pad=EDM_PAD):
    """Rasterize [0, BASE] into a UNIFORM pixel grid at the given width
    (n = round(BASE/width) pixels -- the real-pipeline convention, unlike
    riemann_area's ceil+clip grid, since a real distance transform needs
    constant pixel spacing), run the actual 1D distance transform, and
    return per-pixel bar edges/heights for both the raw EDM and the
    -0.5-pixel-corrected EDM (see edm_vs_riemann_1d_demo.py: EDT measures
    whole pixel-index steps, so it overestimates the true continuous
    distance by exactly 0.5 pixels), plus each one's metric."""
    n = max(1, int(round(BASE / width)))
    img = np.pad(np.ones(n, dtype=np.uint8), pad)
    dist_px = distance_transform_edt(img).astype(float)[pad:pad + n]
    edges = np.arange(n + 1) * width
    left, right = edges[:-1], edges[1:]
    raw_um = dist_px * width
    corrected_um = np.maximum(dist_px - 0.5, 0.0) * width
    metric_raw = float(np.mean(raw_um)) * 4.0
    metric_corrected = float(np.mean(corrected_um)) * 4.0
    return left, right, raw_um, corrected_um, metric_raw, metric_corrected


def main():
    state = {"mode": "mean", "width": 1.0, "show_raw": True, "show_corrected": True}

    fig = plt.figure(figsize=(11, 5.5))
    ax_tri = fig.add_axes([0.06, 0.22, 0.40, 0.70])
    ax_conv = fig.add_axes([0.56, 0.22, 0.40, 0.70])

    # --- convergence panel: precomputed once, independent of live state ---
    widths_sweep = np.geomspace(WIDTH_MAX, WIDTH_MIN, SWEEP_POINTS)
    for m in MODES:
        areas_sweep = np.array([riemann_area(w, m)[0] for w in widths_sweep])
        metric_sweep = to_metric(areas_sweep)
        ax_conv.plot(widths_sweep, metric_sweep, label=m, color=MODE_COLORS[m])
    edm_raw_sweep = np.array([edm_values(w)[4] for w in widths_sweep])
    edm_corrected_sweep = np.array([edm_values(w)[5] for w in widths_sweep])
    line_edm_raw, = ax_conv.plot(widths_sweep, edm_raw_sweep, color="black", linestyle="--",
                                   linewidth=1, label="EDM raw")
    line_edm_corr, = ax_conv.plot(widths_sweep, edm_corrected_sweep, color="#888888", linestyle="-.",
                                    linewidth=1, label="EDM corrected")
    ax_conv.axhline(TRUE_METRIC, color="black", linestyle=":", linewidth=1,
                     label=f"true value ({TRUE_METRIC:.0f})")
    ax_conv.set_xscale("log")
    ax_conv.invert_xaxis()  # left = coarse (width=10), right = fine (width=0.01)
    ax_conv.set_xlabel("bar width")
    ax_conv.set_ylabel("area / 100 × 4  (mean height × 4)")
    ax_conv.set_title("Metric vs. bar width")
    ax_conv.legend(loc="upper left", fontsize=8)
    marker, = ax_conv.plot([state["width"]], [TRUE_METRIC], "o", color="black",
                            markersize=9, zorder=5, markeredgecolor="white")
    marker_edm_raw, = ax_conv.plot([state["width"]], [TRUE_METRIC], "D", color="black",
                                    markersize=7, zorder=5, markeredgecolor="white")
    marker_edm_corr, = ax_conv.plot([state["width"]], [TRUE_METRIC], "D", color="#888888",
                                     markersize=7, zorder=5, markeredgecolor="white")

    legend_proxies = [
        Patch(facecolor=MODE_COLORS["mean"], edgecolor="white", alpha=0.65, label="Riemann (selected mode)"),
        Patch(facecolor="none", edgecolor="black", linewidth=1.2, label="EDM raw"),
        Patch(facecolor="none", edgecolor="#888888", linewidth=1.2, linestyle="--", label="EDM corrected"),
    ]

    def redraw():
        width, mode = state["width"], state["mode"]
        area, left, right, heights = riemann_area(width, mode)
        metric = to_metric(area)
        edm_left, edm_right, edm_raw, edm_corr, metric_edm_raw, metric_edm_corr = edm_values(width)

        ax_tri.clear()
        xs = np.linspace(0, BASE, 200)
        ax_tri.plot(xs, edge_y(xs), color="black", linewidth=1.5, zorder=3)
        ax_tri.plot([0, 0], [0, HEIGHT], color="black", linewidth=1.5, zorder=3)
        ax_tri.plot([0, BASE], [0, 0], color="black", linewidth=1.5, zorder=3)
        for l, r, h in zip(left, right, heights):
            ax_tri.add_patch(plt.Rectangle((l, 0), r - l, h, facecolor=MODE_COLORS[mode],
                                            edgecolor="white", linewidth=0.3, alpha=0.65, zorder=2))
        # EDM bars overlaid on top: outline only, so the Riemann fill stays visible underneath.
        # Each set is only drawn/shown if switched on via the checkboxes below.
        if state["show_raw"]:
            for l, r, h in zip(edm_left, edm_right, edm_raw):
                ax_tri.add_patch(plt.Rectangle((l, 0), r - l, h, facecolor="none",
                                                edgecolor="black", linewidth=1.1, zorder=4))
        if state["show_corrected"]:
            for l, r, h in zip(edm_left, edm_right, edm_corr):
                ax_tri.add_patch(plt.Rectangle((l, 0), r - l, h, facecolor="none",
                                                edgecolor="#888888", linewidth=1.1, linestyle="--", zorder=4))
        ax_tri.set_xlim(-2, BASE + 2)
        ax_tri.set_ylim(-2, HEIGHT + 5)
        title = f"mode={mode}   width={width:.4g}   bars={len(left)}\nRiemann={metric:.2f}"
        if state["show_raw"]:
            title += f"   EDM raw={metric_edm_raw:.2f}"
        if state["show_corrected"]:
            title += f"   EDM corrected={metric_edm_corr:.2f}"
        title += f"   (true={TRUE_METRIC:.0f})"
        ax_tri.set_title(title)

        visible_proxies = [legend_proxies[0]]
        if state["show_raw"]:
            visible_proxies.append(legend_proxies[1])
        if state["show_corrected"]:
            visible_proxies.append(legend_proxies[2])
        ax_tri.legend(handles=visible_proxies, loc="upper right", fontsize=7)

        line_edm_raw.set_visible(state["show_raw"])
        marker_edm_raw.set_visible(state["show_raw"])
        line_edm_corr.set_visible(state["show_corrected"])
        marker_edm_corr.set_visible(state["show_corrected"])
        marker_edm_raw.set_data([width], [metric_edm_raw])
        marker_edm_corr.set_data([width], [metric_edm_corr])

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

    # --- EDM overlay toggles: switch the raw / corrected bars on or off ---
    ax_check = fig.add_axes([0.50, 0.01, 0.20, 0.08])
    check = CheckButtons(ax_check, ["EDM raw", "EDM corrected"],
                          [state["show_raw"], state["show_corrected"]])

    def on_check(label):
        if label == "EDM raw":
            state["show_raw"] = not state["show_raw"]
        else:
            state["show_corrected"] = not state["show_corrected"]
        redraw()

    check.on_clicked(on_check)

    redraw()
    plt.show()


if __name__ == "__main__":
    main()
