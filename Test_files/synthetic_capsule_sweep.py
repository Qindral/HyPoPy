# -*- coding: utf-8 -*-
"""
Two more synthetic validation sweeps for Analysis_neu.py, in the same spirit
as synthetic_pore_sweep.py: a continuous geometric mask defined in real
micrometers is rasterized at the pixel width implied by the current sweep
step and pushed through Analysis_neu's real "dummy image" EDM pipeline
(process_single_file -> analyze_binary_image / _compute_pore_stats). Unlike
synthetic_pore_sweep.py, no analytic ground truth is computed here -- both
tests below only look at how the EDM-based `pore_diameter_um` itself behaves
as shape and pixelization change, which is all that was asked for.

Shared building block: a "capsule" (stadium / rounded cylinder) -- a
rectangle RECT_LEN x DIAMETER with a half-circle of diameter DIAMETER capped
onto each of its two short (vertical) sides. It is modeled as the union of
one rectangle primitive and two FULL-circle primitives: the "inner" half of
each circle exactly coincides with the rectangle (same diameter, center
sitting on the rectangle's short edge), so a full-circle formula there is
equivalent to a half-circle cap. This is the same trick
synthetic_pore_sweep.py already uses for its single square+circle union,
just applied twice here.

Test 1 -- "capsule squeezed into a circle" (synthetic_capsule_to_circle_*):
the rectangle's length x shrinks from D down to 0, sliding the two
half-circle caps into each other until only a single full circle of
diameter D remains. Swept against x (rows) and pixel width (columns).

Test 2 -- "two cylinders pushed into each other" (synthetic_two_cylinders_*):
two identical capsules, each of diameter 2*L, are slid together along their
shared long axis by shrinking the center-to-center distance between them,
from "just touching end to end" down to "fully coincident". Swept against
distance (rows) and pixel width (columns).
"""

import os
import sys
import numpy as np
import matplotlib
from tqdm import tqdm
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Analysis_neu.py lives in the parent HyPoPy folder, one level up from this
# script (Test_files/); add it to sys.path so this runs regardless of the
# current working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import Analysis_neu as an

# ---------------------------------------------------------------------------
# Shared sweep/raster settings (see synthetic_pore_sweep.py for rationale)
# ---------------------------------------------------------------------------
PIXELIZATION_MODE =  "center"#"area"   # "inside", "center", "area", "outside"
SUPERSAMPLE = 8
MAX_PIXELS = 4_000_000
PAD_PIXELS = 2

CLIP_FPS = 3
CLIP_DPI = 120


# ---------------------------------------------------------------------------
# Generic primitive-union rasterizer (rectangles + circles), shared by both
# tests. A shape is simply a list of primitives combined by OR (union); as
# long as every individual primitive is convex (true for both rects and
# circles), "all 4 cell corners inside primitive P" safely proves the whole
# cell lies fully inside P, and per-primitive interval/nearest-point overlap
# tests safely prove the whole cell touches none of them at all -- exactly
# the reasoning synthetic_pore_sweep.rasterize() uses for its square+circle
# case, generalized here to an arbitrary list of primitives.
# ---------------------------------------------------------------------------
def rect_primitive(x0, x1, y0, y1):
    return {"type": "rect", "bounds": (x0, x1, y0, y1)}


def circle_primitive(cx, cy, r):
    return {"type": "circle", "center": (cx, cy), "radius": r}


def _point_inside(X, Y, prim):
    if prim["type"] == "rect":
        x0, x1, y0, y1 = prim["bounds"]
        return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    cx, cy = prim["center"]
    r = prim["radius"]
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2


def mask_union(X, Y, primitives):
    """True wherever (X, Y) lies inside ANY primitive. X, Y may be scalars or
    numpy arrays of any shape (used directly for boundary supersampling)."""
    inside = _point_inside(X, Y, primitives[0])
    for prim in primitives[1:]:
        inside = inside | _point_inside(X, Y, prim)
    return inside


def _cell_overlaps(cell_x0, cell_x1, cell_y0, cell_y1, prim):
    if prim["type"] == "rect":
        x0, x1, y0, y1 = prim["bounds"]
        return (cell_x1 > x0) & (cell_x0 < x1) & (cell_y1 > y0) & (cell_y0 < y1)
    cx, cy = prim["center"]
    r = prim["radius"]
    nearest_x = np.clip(cx, cell_x0, cell_x1)
    nearest_y = np.clip(cy, cell_y0, cell_y1)
    return (nearest_x - cx) ** 2 + (nearest_y - cy) ** 2 <= r ** 2


def effective_pixel_width(width_um, height_um, pixelwidth, max_pixels=MAX_PIXELS):
    """Requested pixel width, unless that would exceed max_pixels total
    pixels for this field of view, in which case the coarsest pixel width
    that fits the budget is returned instead (safety net for the fine end of
    the pixel-width sweep -- see synthetic_pore_sweep.py's version)."""
    min_pw = np.sqrt((width_um * height_um) / max_pixels)
    return max(pixelwidth, min_pw)


def rasterize(primitives, width_um, height_um, pixelwidth,
              mode=PIXELIZATION_MODE, supersample=SUPERSAMPLE):
    """Turn the continuous primitive union into a binary pixel image at the
    resolution implied by `pixelwidth` (genuine image regeneration, not a
    fixed-size array with a relabeled scale). Returns (image, n_rows, n_cols).
    Padded with PAD_PIXELS of background on every side so distance_transform_edt
    always has real background pixels adjacent to the shape's outer edges
    (see synthetic_pore_sweep.rasterize()'s docstring for why this matters)."""
    n_cols = max(1, int(round(width_um / pixelwidth)))
    n_rows = max(1, int(round(height_um / pixelwidth)))

    x_edges = np.arange(n_cols + 1) * pixelwidth
    y_edges = np.arange(n_rows + 1) * pixelwidth
    XE, YE = np.meshgrid(x_edges, y_edges)  # (n_rows+1, n_cols+1)

    if mode == "center":
        centers_x = (np.arange(n_cols) + 0.5) * pixelwidth
        centers_y = (np.arange(n_rows) + 0.5) * pixelwidth
        XC, YC = np.meshgrid(centers_x, centers_y)
        img = mask_union(XC, YC, primitives).astype(np.uint8)
    elif mode in ("inside", "area", "outside"):
        cell_x0, cell_x1 = XE[:-1, :-1], XE[:-1, 1:]
        cell_y0, cell_y1 = YE[:-1, :-1], YE[1:, :-1]

        fully_inside = np.zeros((n_rows, n_cols), dtype=bool)
        fully_outside = np.ones((n_rows, n_cols), dtype=bool)
        for prim in primitives:
            corner_in = _point_inside(XE, YE, prim)
            c00, c01 = corner_in[:-1, :-1], corner_in[:-1, 1:]
            c10, c11 = corner_in[1:, :-1], corner_in[1:, 1:]
            fully_inside |= (c00 & c01 & c10 & c11)
            fully_outside &= ~_cell_overlaps(cell_x0, cell_x1, cell_y0, cell_y1, prim)

        boundary = ~fully_inside & ~fully_outside
        img = fully_inside.astype(np.uint8)

        rows_b, cols_b = np.nonzero(boundary)
        if rows_b.size:
            S = supersample
            offsets = (np.arange(S) + 0.5) / S * pixelwidth
            X = cols_b[:, None, None] * pixelwidth + offsets[None, None, :]
            Y = rows_b[:, None, None] * pixelwidth + offsets[None, :, None]
            X = np.broadcast_to(X, (rows_b.size, S, S))
            Y = np.broadcast_to(Y, (rows_b.size, S, S))
            fraction = mask_union(X, Y, primitives).mean(axis=(1, 2))

            if mode == "inside":
                vals = fraction >= (1.0 - 1e-9)
            elif mode == "area":
                vals = fraction > 0.5
            else:  # "outside"
                vals = fraction > 0.0
            img[rows_b, cols_b] = vals.astype(np.uint8)
    else:
        raise ValueError(f"Unknown pixelization mode: {mode!r}")

    img = np.pad(img, PAD_PIXELS, mode="constant", constant_values=0)
    return img, n_rows + 2 * PAD_PIXELS, n_cols + 2 * PAD_PIXELS


def analyze_dummy(binary_img, dx_res, plot=False):
    """Route the array through Analysis_neu's real 'dummy image' code path,
    i.e. the exact function the real program calls for an already-binarized
    image."""
    paths = {"file": "dummy", "image": binary_img, "dx": dx_res}
    return an.process_single_file(paths, save_path="", plot=plot)


# ---------------------------------------------------------------------------
# Capsule (stadium / rounded cylinder) geometry
# ---------------------------------------------------------------------------
def capsule_primitives(rect_len, diameter, x_offset=0.0):
    """A capsule: rectangle `rect_len` x `diameter` with a half-circle of
    diameter `diameter` capped onto each short side, modeled as
    rect + circle(left) + circle(right) using full circles (see module
    docstring for why that's exactly equivalent to half-circle caps here).
    `x_offset` shifts the whole capsule along x (used to place two capsules
    apart in test 2). Returns (primitives, width_um, height_um)."""
    r = diameter / 2.0
    x0 = x_offset + r
    x1 = x0 + rect_len
    y0, y1 = 0.0, diameter
    prims = [
        rect_primitive(x0, x1, y0, y1),
        circle_primitive(x0, r, r),
        circle_primitive(x1, r, r),
    ]
    width_um = x_offset + rect_len + diameter
    height_um = diameter
    return prims, width_um, height_um


# ---------------------------------------------------------------------------
# Shared heatmap plotting + animated-clip helpers
# ---------------------------------------------------------------------------
def plot_heatmap(matrix, rows, cols, out_dir, filename, title, row_label, col_label,
                  cbar_label="Mean pore diameter [µm]"):
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(matrix, origin="upper", aspect="auto", cmap="viridis")

    def tick_idx(n, max_ticks=10):
        step = max(1, n // max_ticks)
        return np.arange(0, n, step)

    xt = tick_idx(len(cols))
    yt = tick_idx(len(rows))
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{cols[k]:.2f}" for k in xt], rotation=45, ha="right")
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{rows[k]:.1f}" for k in yt])

    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap to {out_path}")


def make_clip(build_frame_fn, geom_wh_fn, fixed_param, pixelwidths, out_dir, out_name,
              param_label="", fps=CLIP_FPS, dpi=CLIP_DPI):
    """Animate the pixel-width sweep at a single fixed shape parameter: the
    image is regenerated at the correct resolution for each pixel width, so
    both the array size and the apparent pixelation change frame to frame,
    exactly as imaging the same physical object at different pixel widths
    would look (see synthetic_pore_sweep.make_clip())."""
    width_um, height_um = geom_wh_fn(fixed_param)
    aspect = width_um / height_um
    fig = plt.figure(figsize=(5 * aspect, 5))
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])

    def update(frame_idx):
        pw = pixelwidths[frame_idx]
        img, eff_pw, result = build_frame_fn(fixed_param, pw)
        _, n_cols = img.shape

        pad_um = PAD_PIXELS * eff_pw
        w_um = width_um + 2 * pad_um
        h_um = height_um + 2 * pad_um

        ax.clear()
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="upper", aspect="auto",
                  extent=(0, w_um, h_um, 0))
        ax.set_xlim(0, w_um)
        ax.set_ylim(h_um, 0)
        ax.axis("off")

        unit = result["pore_diameter_unit"]
        dx_res = 1.0 / eff_pw
        _, bar_len_px, bar_label = an.find_reasonable_scale_bar_length(n_cols, dx_res, unit=unit)
        bar_len_um = bar_len_px * eff_pw
        bar_height_um = h_um * 0.02
        bar_x = w_um - bar_len_um - bar_height_um
        bar_y = h_um - 2 * bar_height_um
        ax.add_patch(plt.Rectangle((bar_x, bar_y), bar_len_um, bar_height_um, color="red"))
        ax.text(bar_x, bar_y, bar_label, color="red", verticalalignment="top", fontweight="bold")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(pixelwidths), blit=False)
    out_path = os.path.join(out_dir, out_name)
    anim.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print(f"Saved animated clip ({len(pixelwidths)} frames, {param_label}) to {out_path}")


# ---------------------------------------------------------------------------
# Test 1: capsule squeezed into a circle
# ---------------------------------------------------------------------------
D1 = 100.0                     # capsule diameter (um), fixed
X1_START, X1_END = D1, 0.0     # rectangle length x: D1 (elongated capsule) -> 0 (a plain circle)
PW1_START, PW1_END = 2.0, 0.1  # pixel width, um/px
N1 = 22                        # steps for both swept parameters

CLIP1_X = D1 / 2.0             # fixed x used for the pixel-size clip


def test1_wh(x_len):
    _, w, h = capsule_primitives(x_len, D1)
    return w, h


def build_frame_test1(x_len, pixelwidth):
    prims, width_um, height_um = capsule_primitives(x_len, D1)
    eff_pw = effective_pixel_width(width_um, height_um, pixelwidth)
    img, n_rows, n_cols = rasterize(prims, width_um, height_um, eff_pw)
    dx_res = 1.0 / eff_pw
    result = analyze_dummy(img, dx_res)
    return img, eff_pw, result


def run_test1(out_dir):
    x_values = np.linspace(X1_START, X1_END, N1)
    pixelwidths = np.linspace(PW1_START, PW1_END, N1)

    matrix = np.zeros((N1, N1), dtype=float)
    capped_count = 0
    with tqdm(total=N1 * N1, desc="test1 capsule->circle", unit="combo") as pbar:
        for i, x in enumerate(x_values):
            for j, pw in enumerate(pixelwidths):
                _, eff_pw, result = build_frame_test1(x, pw)
                matrix[i, j] = result["pore_diameter_um"]
                if not np.isclose(eff_pw, pw):
                    capped_count += 1
                pbar.set_postfix(x=f"{x:.2f}", pw=f"{pw:.3g}", capped=capped_count)
                pbar.update(1)

    print(f"\n[Test 1] Capsule (D={D1} um) squeezed into a circle: ran {N1 * N1} combinations.")
    if capped_count:
        print(f"  Note: {capped_count}/{N1 * N1} combinations were pixel-budget capped "
              f"(see MAX_PIXELS={MAX_PIXELS:,}).")

    np.save(os.path.join(out_dir, "synthetic_capsule_to_circle_matrix.npy"), matrix)
    np.savetxt(os.path.join(out_dir, "synthetic_capsule_to_circle_matrix.csv"), matrix,
               delimiter=",",
               header=f"rows=rectangle length x {X1_START}->{X1_END} um ({N1} steps), "
                      f"cols=pixelwidth {PW1_START}->{PW1_END} um/px ({N1} steps), "
                      f"D={D1} um, pixelization_mode={PIXELIZATION_MODE}")

    plot_heatmap(matrix, x_values, pixelwidths, out_dir,
                 filename="synthetic_capsule_to_circle_heatmap.png",
                 title=f"Mean pore diameter (µm) — capsule (D={D1} µm) → circle, mode: {PIXELIZATION_MODE}",
                 row_label="Rectangle length x (µm)",
                 col_label="Pixel width (µm/px)")

    make_clip(build_frame_test1, test1_wh, CLIP1_X, pixelwidths, out_dir,
               "synthetic_capsule_to_circle_clip.gif", param_label=f"x={CLIP1_X} µm")


# ---------------------------------------------------------------------------
# Test 2: two cylinders pushed into each other
# ---------------------------------------------------------------------------
L2 = 50.0                          # cylinder radius (um) -> diameter 2*L2
D2 = 2.0 * L2                      # cylinder (capsule) diameter, um
CYL_RECT_LEN2 = 2.0 * L2           # fixed rectangle length of each cylinder's body
TOTAL_LEN2 = CYL_RECT_LEN2 + D2    # full length of one cylinder, end to end

D_START2, D_END2 = TOTAL_LEN2, 0.0  # center-to-center distance: just touching -> fully coincident
PW2_START, PW2_END = 2.0, 0.1
N2 = 22

CLIP2_DIST = TOTAL_LEN2 / 2.0      # fixed distance used for the pixel-size clip


def two_cylinders_primitives(distance):
    prims_a, _, _ = capsule_primitives(CYL_RECT_LEN2, D2, x_offset=0.0)
    prims_b, _, _ = capsule_primitives(CYL_RECT_LEN2, D2, x_offset=distance)
    width_um = distance + TOTAL_LEN2
    height_um = D2
    return prims_a + prims_b, width_um, height_um


def test2_wh(distance):
    _, w, h = two_cylinders_primitives(distance)
    return w, h


def build_frame_test2(distance, pixelwidth):
    prims, width_um, height_um = two_cylinders_primitives(distance)
    eff_pw = effective_pixel_width(width_um, height_um, pixelwidth)
    img, n_rows, n_cols = rasterize(prims, width_um, height_um, eff_pw)
    dx_res = 1.0 / eff_pw
    result = analyze_dummy(img, dx_res)
    return img, eff_pw, result


def run_test2(out_dir):
    distances = np.linspace(D_START2, D_END2, N2)
    pixelwidths = np.linspace(PW2_START, PW2_END, N2)

    matrix = np.zeros((N2, N2), dtype=float)
    capped_count = 0
    with tqdm(total=N2 * N2, desc="test2 two cylinders", unit="combo") as pbar:
        for i, d in enumerate(distances):
            for j, pw in enumerate(pixelwidths):
                _, eff_pw, result = build_frame_test2(d, pw)
                matrix[i, j] = result["pore_diameter_um"]
                if not np.isclose(eff_pw, pw):
                    capped_count += 1
                pbar.set_postfix(d=f"{d:.2f}", pw=f"{pw:.3g}", capped=capped_count)
                pbar.update(1)

    print(f"\n[Test 2] Two cylinders (diameter D={D2} um each) pushed into each other: "
          f"ran {N2 * N2} combinations.")
    if capped_count:
        print(f"  Note: {capped_count}/{N2 * N2} combinations were pixel-budget capped "
              f"(see MAX_PIXELS={MAX_PIXELS:,}).")

    np.save(os.path.join(out_dir, "synthetic_two_cylinders_matrix.npy"), matrix)
    np.savetxt(os.path.join(out_dir, "synthetic_two_cylinders_matrix.csv"), matrix,
               delimiter=",",
               header=f"rows=center-to-center distance {D_START2}->{D_END2} um ({N2} steps), "
                      f"cols=pixelwidth {PW2_START}->{PW2_END} um/px ({N2} steps), "
                      f"D={D2} um each, pixelization_mode={PIXELIZATION_MODE}")

    plot_heatmap(matrix, distances, pixelwidths, out_dir,
                 filename="synthetic_two_cylinders_heatmap.png",
                 title=f"Mean pore diameter (µm) — two D={D2} µm cylinders merging, mode: {PIXELIZATION_MODE}",
                 row_label="Center-to-center distance (µm)",
                 col_label="Pixel width (µm/px)")

    make_clip(build_frame_test2, test2_wh, CLIP2_DIST, pixelwidths, out_dir,
               "synthetic_two_cylinders_clip.gif", param_label=f"distance={CLIP2_DIST} µm")


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    run_test1(out_dir)
    run_test2(out_dir)


if __name__ == "__main__":
    main()
