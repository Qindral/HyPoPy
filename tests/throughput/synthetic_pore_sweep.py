# -*- coding: utf-8 -*-
"""
Synthetic validation sweep for Analysis_neu.py.

The pore network is defined as a continuous geometric mask (a square pore
and a circle pore, as exact analytic regions in real micrometers), which is
then turned into a pixel image by one of four selectable pixelization
rules -- AND, crucially, the image is genuinely regenerated at the number of
pixels implied by the current pixel width. Earlier versions of this script
only rescaled `dx_res` for the analysis while reusing the same fixed-size
array; that was a bug, since a real object of fixed physical size imaged at
a coarser/finer pixel width actually spans fewer/more pixels.

The resulting binary image is fed through the SAME analysis path the real
program uses for a pre-binarized image (the built-in
`paths["file"] == "dummy"` branch of `process_single_file`, which skips file
loading/scale-extraction and goes straight into `analyze_binary_image` /
`_compute_pore_stats`). Every number reported here (`pore_diameter_um`, the
chosen display unit, the scale bar geometry) comes directly from calling
Analysis_neu's own functions -- nothing is reimplemented.

Geometry (all in real micrometers):
  - Square: A x A um, B x B for the circle's diameter (A = B = 100 um).
  - d: center-to-center distance between the square and the circle, um.
  - Field of view is the TIGHT bounding box of the two shapes -- width =
    d + A/2 + B/2, height = max(A, B) -- no extra margin. It shrinks as d
    shrinks, e.g. 200 x 100 um at d=100 um down to 110 x 100 um at d=10 um.

Pixelization rule (chosen once, up front, via PIXELIZATION_MODE):
  "inside"  (default) - a pixel is pore only if it lies COMPLETELY inside the mask.
  "center"            - a pixel is pore if its CENTER POINT lies inside the mask.
  "area"              - a pixel is pore if MORE THAN HALF its area lies inside the mask.
  "outside"           - a pixel is pore unless it lies COMPLETELY outside the mask
                         (i.e. pore as soon as there is ANY overlap at all).

Two parameters are swept on a NxN grid:
  - d  : 100 -> 10 um in N steps.
  - pw : pixel width, um/px. NOT a linear/dynamic sweep -- it starts from one
         fixed coarse pixelation (PW_START, e.g. 2 um/px) and is divided by
         successive integers (pw/1, pw/2, pw/3, pw/4, ...), see
         build_pixelwidths(). This keeps every finer raster an exact integer
         subdivision of the same coarse pixel grid, rather than an
         independently chosen resolution; the underlying continuous geometry
         (the "grobe Form", i.e. shape_geometry()/mask_fn) is never touched
         by this -- only the sampling resolution changes.
         Analysis_neu.py's `dx_res` is pixels-per-micron, so dx_res = 1/pw.

At the fine end of the pixel-width range, a fixed field of view would need
an impractically large array (e.g. 200x100 um at 0.01 um/px is 20000x10000
px). `rasterize()` handles this in two ways: (1) it only supersamples pixels
that straddle the mask boundary (a fast corner test classifies the rest as
fully in/out directly), so cost scales with the shape's perimeter in pixels,
not its area; and (2) as a hard safety net, if the requested pixel width
would still exceed MAX_PIXELS total pixels, the EFFECTIVE pixel width is
coarsened just enough to fit the budget, and that effective value (not the
requested one) is what's actually used for the analysis -- so the reported
numbers always match the image that was actually generated.
"""

import os
import sys
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# hypopy_pore_analysis.py (sibling module in Test_files/) is the single
# canonical entry point into Analysis_neu.py's real pipeline -- see its
# module docstring. Add this script's own dir to sys.path so the sibling
# import works regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hypopy_pore_analysis as hpa

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
A = 100.0        # square side length (um)
B = 100.0        # circle diameter (um)
N = 22         # steps for both swept parameters

D_START, D_END = (A+B)/2, (A-B)/2      # center-to-center distance (um)
PW_START = 42.0     # coarsest pixel width, i.e. microns per pixel (um/px);
                    # every subsequent step divides this by the next integer (see build_pixelwidths())

# Pixelization rule, chosen up front: "inside" (default), "center", "area", "outside"
PIXELIZATION_MODE = "area"#"inside"
SUPERSAMPLE = 8       # sub-samples per pixel per axis, for boundary pixels only
MAX_PIXELS = 4_000_000  # hard cap on total pixels per raster (safety net, see module docstring)
PAD_PIXELS = 2  # background padding on every side, in pixels AT THE COARSEST
                # pixel width (PW_START) -- see rasterize() docstring: a shape
                # edge with no real background pixel touching it breaks
                # distance_transform_edt; even 1px fixes it, this adds a small safety margin
PAD_UM = PAD_PIXELS * PW_START  # the above pixel count converted to a FIXED physical
                # margin (um), used at every pixel width in the sweep. This keeps the
                # field of view (and hence the shape's outline/position in an imshow
                # plot) IDENTICAL across the whole sweep -- padding in raw pixel count
                # would shrink to ~0 um at fine pixel widths, making the field of view
                # (and therefore the apparent outline) drift frame to frame.

CLIP_DISTANCE = A/2  # um; fixed distance used for the pixel-size clip
CLIP_FPS = 3
CLIP_DPI = 120


# ---------------------------------------------------------------------------
# Continuous mask (the "function")
# ---------------------------------------------------------------------------
def shape_geometry(distance, square_size=A, circle_size=B):
    """Continuous mask geometry, in real micrometers, tightly bounding the
    square (left) and circle (right), `distance` apart (center-to-center).
    Both shapes are vertically centered on the shared bounding box (needed
    whenever square_size != circle_size, otherwise the smaller shape would
    sit flush to one edge instead of centered). Origin (0, 0) is the
    top-left of the tight bounding box."""
    half_sq = square_size / 2.0
    radius = circle_size / 2.0

    height_um = max(square_size, circle_size)
    cy = height_um / 2.0

    square_bounds = (0.0, square_size, cy - half_sq, cy + half_sq)  # x0, x1, y0, y1
    circle_center = (half_sq + distance, cy)

    width_um = max(square_size, half_sq + distance + radius)

    return {
        "square": square_bounds,
        "circle_center": circle_center,
        "circle_radius": radius,
        "width_um": width_um,
        "height_um": height_um,
    }


def mask_fn(X, Y, geom):
    """Continuous mask function: True wherever point (X, Y) lies inside the
    square OR the circle. X, Y may be scalars or numpy arrays (any shape)."""
    x0, x1, y0, y1 = geom["square"]
    in_square = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)

    ccx, ccy = geom["circle_center"]
    r = geom["circle_radius"]
    in_circle = (X - ccx) ** 2 + (Y - ccy) ** 2 <= r ** 2

    return in_square | in_circle


# ---------------------------------------------------------------------------
# Analytical pixel solution: the square/circle union modeled as EXACT
# "distance to nearest edge" nested pyramids (Chebyshev for the square,
# Euclidean for the circle), integrated directly -- no rasterized image, no
# distance_transform_edt, no pixel discretization noise/EDT bias at all.
# ---------------------------------------------------------------------------
def _quarter_circle_rect_area(a, b, r):
    """Area of {0<=x<=a, 0<=y<=b} INTERSECT {x^2+y^2<=r^2}, for a,b >= 0."""
    if a <= 0 or b <= 0 or r <= 0:
        return 0.0
    a = min(a, r)
    b = min(b, r)
    if a * a + b * b <= r * r:
        return a * b  # whole corner rectangle is inside the circle
    x_split = min(np.sqrt(max(r * r - b * b, 0.0)), a)
    area = x_split * b

    def antideriv(x):
        x = min(x, r)
        return 0.5 * (x * np.sqrt(max(r * r - x * x, 0.0)) + r * r * np.arcsin(np.clip(x / r, -1.0, 1.0)))

    area += antideriv(a) - antideriv(x_split)
    return area


def _signed_corner_area(a, b, r):
    """Same as _quarter_circle_rect_area but extended to negative a/b via
    odd symmetry, so a rectangle's area can be built up as a 2D difference
    (like a cumulative distribution function) regardless of which quadrants
    its corners fall in relative to the circle's center."""
    sign = 1.0
    aa, bb = a, b
    if aa < 0:
        aa, sign = -aa, -sign
    if bb < 0:
        bb, sign = -bb, -sign
    return sign * _quarter_circle_rect_area(aa, bb, r)


def circle_rect_intersection_area(cx, cy, r, x0, x1, y0, y1):
    """Exact area of the intersection of a circle (center (cx,cy), radius r)
    with an axis-aligned rectangle [x0,x1] x [y0,y1]. Verified against
    brute-force fine-grid numerical integration on several cases (circle
    inside rect, rect inside circle, partial overlap in one/both axes, no
    overlap): matches to within the grid's own discretization error."""
    x0, x1, y0, y1 = x0 - cx, x1 - cx, y0 - cy, y1 - cy
    return (_signed_corner_area(x1, y1, r) - _signed_corner_area(x0, y1, r)
            - _signed_corner_area(x1, y0, r) + _signed_corner_area(x0, y0, r))


def true_pore_area(geom):
    """Exact area of the square-circle UNION (accounts for overlap once the
    circle starts merging into the square, as d shrinks)."""
    x0, x1, y0, y1 = geom["square"]
    square_area = (x1 - x0) * (y1 - y0)
    ccx, ccy = geom["circle_center"]
    r = geom["circle_radius"]
    circle_area = np.pi * r * r
    inter = circle_rect_intersection_area(ccx, ccy, r, x0, x1, y0, y1)
    return square_area + circle_area - inter


def analytic_height(X, Y, geom):
    """Exact continuous 'distance to nearest edge' field: Chebyshev distance
    for the square (-> pyramid) and Euclidean distance for the circle
    (-> cone), combined via elementwise max ("nested pyramids"). This is
    mathematically EXACT whenever one shape doesn't poke out past the
    other's true boundary in a way that complicates the union (in
    particular: always exact while the shapes don't overlap, and exact
    whenever one shape is fully swallowed by the other -- provable via the
    1-Lipschitz property of a distance-to-boundary function). Where the two
    shapes partially overlap right at their mutual boundary, max(.,.) is a
    lower bound on the true union distance (it can't overestimate), so it is
    a very good but not perfectly exact model there -- consistent with the
    "nested pyramids" idea rather than a full union-boundary solve."""
    x0, x1, y0, y1 = geom["square"]
    cx_sq, cy_sq = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_sq = (x1 - x0) / 2.0
    dist_sq = np.maximum(half_sq - np.maximum(np.abs(X - cx_sq), np.abs(Y - cy_sq)), 0.0)

    ccx, ccy = geom["circle_center"]
    r = geom["circle_radius"]
    dist_ci = np.maximum(r - np.sqrt((X - ccx) ** 2 + (Y - ccy) ** 2), 0.0)

    return np.maximum(dist_sq, dist_ci)


def analytic_metric(geom, pixelwidth, mode):
    """The 'analytical pixel solution': the same min/mean/max per-pixel
    Riemann-sum idea as pyramid_riemann_demo.py / multi_circle_cone_demo.py,
    applied directly to analytic_height() -- no image, no distance
    transform, no rasterization at all. Uses the same effective_pixel_width
    cap as the real pipeline so the two stay comparable at matched
    resolution. Returns (metric, effective_pixelwidth)."""
    eff_pw = effective_pixel_width(geom, pixelwidth)
    width_um, height_um = geom["width_um"], geom["height_um"]
    n_cols = max(1, int(round(width_um / eff_pw)))
    n_rows = max(1, int(round(height_um / eff_pw)))
    x_edges = np.arange(n_cols + 1) * eff_pw
    y_edges = np.arange(n_rows + 1) * eff_pw
    XE, YE = np.meshgrid(x_edges, y_edges)
    corner_h = analytic_height(XE, YE, geom)
    h00, h01 = corner_h[:-1, :-1], corner_h[:-1, 1:]
    h10, h11 = corner_h[1:, :-1], corner_h[1:, 1:]

    if mode == "min":
        heights = np.minimum(np.minimum(h00, h01), np.minimum(h10, h11))
    elif mode == "max":
        heights = np.maximum(np.maximum(h00, h01), np.maximum(h10, h11))
    else:  # "mean": cell-center sample
        xc = (x_edges[:-1] + x_edges[1:]) / 2.0
        yc = (y_edges[:-1] + y_edges[1:]) / 2.0
        XC, YC = np.meshgrid(xc, yc)
        heights = analytic_height(XC, YC, geom)

    dx, dy = np.diff(x_edges), np.diff(y_edges)
    volume = float(np.sum(heights * (dy[:, None] * dx[None, :])))
    metric = 6.0 * volume / true_pore_area(geom)
    return metric, eff_pw


# Maps the 4 real-pipeline pixelization rules onto the 3 analytical
# min/mean/max rules (there's no exact 1:1 correspondence -- "area" doesn't
# have a continuous-height analogue -- so it's grouped with "mean").
ANALYTIC_MODE_MAP = {"inside": "min", "center": "mean", "area": "mean", "outside": "max"}
COMPUTE_ANALYTIC = True  # set False to skip the analytical matrix/heatmap entirely


# ---------------------------------------------------------------------------
# Pixelization: regenerate the image at the resolution implied by pixel width
# ---------------------------------------------------------------------------
def build_pixelwidths(start=PW_START, n=N):
    """Pixel-width sequence for the sweep: NOT a dynamic/linear range -- the
    one fixed coarse pixel width `start` is divided by successive integers
    (start/1, start/2, start/3, ..., start/n). Every finer raster is
    therefore an exact integer subdivision of the same coarse grid (each
    original coarse pixel splits into a k x k block of sub-pixels); the
    underlying continuous geometry is untouched by this, only the sampling
    resolution changes."""
    return start / np.arange(1, n + 1)


def pad_pixels_for(pixelwidth, pad_um=PAD_UM):
    """How many pixels of border, AT THIS pixelwidth, are needed to cover the
    fixed physical margin `pad_um` (at least 1, so distance_transform_edt
    always has real background touching every shape edge -- see rasterize()
    docstring). Finer pixel widths get more pad pixels, not fewer, so the
    physical margin -- and hence the field of view / outline position in an
    imshow plot -- stays the same across the whole sweep."""
    return max(1, int(round(pad_um / pixelwidth)))


def effective_pixel_width(geom, pixelwidth, max_pixels=MAX_PIXELS):
    """The pixel width actually used to rasterize: equal to the requested
    one, unless that would exceed max_pixels total pixels, in which case the
    minimum pixel width (coarsest) that fits the budget is returned."""
    width_um, height_um = geom["width_um"], geom["height_um"]
    min_pw = np.sqrt((width_um * height_um) / max_pixels)
    return max(pixelwidth, min_pw)


def rasterize(geom, pixelwidth, mode=PIXELIZATION_MODE, supersample=SUPERSAMPLE):
    """Turn the continuous mask into a binary pixel image at the resolution
    implied by `pixelwidth` (real image regeneration, not a fixed-size array
    with a relabeled scale). Returns (image, n_rows, n_cols).

    Only pixels that actually straddle the mask boundary are supersampled;
    the rest are classified directly, without supersampling. This keeps cost
    proportional to the shape's perimeter in pixels rather than its area, so
    fine pixel widths stay tractable. "Fully inside" is safe to test via the
    4 corners alone (a convex shape's farthest point from any cell corner is
    always a corner, so if all 4 are inside one shape, the whole cell is).
    "Fully outside" is NOT safe via corners for a curved shape: a circle's
    arc can bulge into a cell's interior -- e.g. clipping through the middle
    of an edge -- without ever reaching a corner, so "no corner is inside"
    can wrongly miss a real sliver of overlap (found and confirmed: a few
    cells in this script's own sweep were silently dropped this way). The
    fix, matching the actual Euclidean-distance approach multi_circle_cone_demo.py
    uses for its circles (an actual distance to each center, not a corner
    lookup), is to test overlap using the true nearest point of the cell
    rectangle to the circle's center (clamping the center's coordinates into
    the cell's bounds) rather than the cell's corners.

    The returned image is padded with background on every side, covering a
    FIXED physical margin PAD_UM (see pad_pixels_for()) regardless of
    `pixelwidth` -- i.e. more pad pixels at finer resolutions, not fewer.
    Without this, the square/circle's outer edges sit exactly on the array
    boundary (the whole point of the tight bounding box), and Analysis_neu's
    distance_transform_edt has no notion that "off the edge of the array"
    means background -- it only measures distance to actual zero-valued
    pixels *within* the array. A shape edge with no real background pixel
    next to it gets its distance "leak through" to whatever background
    exists elsewhere in the image instead (e.g. the far side, or the gap to
    the other shape), which was silently inflating the reported mean
    diameter by 2x or more. A single pixel of real background on every side
    is enough to fix it (verified: 1px, 2px, 10px, 30px all give the
    identical, correct result) -- PAD_UM uses a small safety margin above
    that. Padding a FIXED PIXEL COUNT instead (as this used to do) would
    shrink the physical margin toward 0 um as pixelwidth shrinks, so the
    total field of view (width_um + 2*pad_um) would keep changing across the
    sweep -- which, in an imshow plot using that extent, makes the shape's
    own outline look like it drifts/grows between pixel widths even though
    the underlying continuous geometry never changes. A fixed physical
    margin keeps the field of view identical at every pixel width.
    """
    width_um, height_um = geom["width_um"], geom["height_um"]
    n_cols = max(1, int(round(width_um / pixelwidth)))
    n_rows = max(1, int(round(height_um / pixelwidth)))

    x_edges = np.arange(n_cols + 1) * pixelwidth
    y_edges = np.arange(n_rows + 1) * pixelwidth
    XE, YE = np.meshgrid(x_edges, y_edges)  # (n_rows+1, n_cols+1)

    x0, x1, y0, y1 = geom["square"]
    corner_sq = (XE >= x0) & (XE <= x1) & (YE >= y0) & (YE <= y1)
    ccx, ccy = geom["circle_center"]
    r = geom["circle_radius"]
    corner_ci = (XE - ccx) ** 2 + (YE - ccy) ** 2 <= r ** 2

    if mode == "center":
        centers_x = (np.arange(n_cols) + 0.5) * pixelwidth
        centers_y = (np.arange(n_rows) + 0.5) * pixelwidth
        XC, YC = np.meshgrid(centers_x, centers_y)
        img = mask_fn(XC, YC, geom).astype(np.uint8)
    elif mode in ("inside", "area", "outside"):
        def corners(mask2d):
            return mask2d[:-1, :-1], mask2d[:-1, 1:], mask2d[1:, :-1], mask2d[1:, 1:]

        sq00, sq01, sq10, sq11 = corners(corner_sq)
        ci00, ci01, ci10, ci11 = corners(corner_ci)

        all_sq = sq00 & sq01 & sq10 & sq11
        all_ci = ci00 & ci01 & ci10 & ci11
        fully_inside = all_sq | all_ci

        # True (Euclidean-distance-based) overlap test, not corner-based: the
        # nearest point of each cell to the circle's center, found by clamping
        # the center's coordinates into the cell's [left,right]x[top,bottom]
        # bounds -- exactly the "distance to a center" principle
        # multi_circle_cone_demo.py uses, applied per-cell here.
        cell_x0, cell_x1 = XE[:-1, :-1], XE[:-1, 1:]
        cell_y0, cell_y1 = YE[:-1, :-1], YE[1:, :-1]
        nearest_x = np.clip(ccx, cell_x0, cell_x1)
        nearest_y = np.clip(ccy, cell_y0, cell_y1)
        overlaps_ci = (nearest_x - ccx) ** 2 + (nearest_y - ccy) ** 2 <= r ** 2
        # The square is itself an axis-aligned rectangle, so the exact overlap
        # test is the standard interval-overlap check on both axes (also not a
        # corner test, for the same reason: a coarse cell could fully swallow
        # the square without any of the cell's corners landing inside it).
        overlaps_sq = (cell_x1 > x0) & (cell_x0 < x1) & (cell_y1 > y0) & (cell_y0 < y1)

        fully_outside = (~overlaps_sq) & (~overlaps_ci)
        boundary = ~fully_inside & ~fully_outside

        img = fully_inside.astype(np.uint8)  # fully_outside pixels already default to 0

        rows_b, cols_b = np.nonzero(boundary)
        if rows_b.size:
            S = supersample
            offsets = (np.arange(S) + 0.5) / S * pixelwidth
            X = cols_b[:, None, None] * pixelwidth + offsets[None, None, :]
            Y = rows_b[:, None, None] * pixelwidth + offsets[None, :, None]
            X = np.broadcast_to(X, (rows_b.size, S, S))
            Y = np.broadcast_to(Y, (rows_b.size, S, S))
            fraction = mask_fn(X, Y, geom).mean(axis=(1, 2))

            if mode == "inside":
                vals = fraction >= (1.0 - 1e-9)
            elif mode == "area":
                vals = fraction > 0.5
            else:  # "outside"
                vals = fraction > 0.0
            img[rows_b, cols_b] = vals.astype(np.uint8)
    else:
        raise ValueError(f"Unknown pixelization mode: {mode!r}")

    pad_px = pad_pixels_for(pixelwidth)
    img = np.pad(img, pad_px, mode="constant", constant_values=0)
    return img, n_rows + 2 * pad_px, n_cols + 2 * pad_px


def analyze_dummy(binary_img, dx_res, plot=False):
    """Route the array through hypopy_pore_analysis.analyze_binary() -- the
    canonical wrapper around Analysis_neu's real 'dummy image' code path
    (paths["file"] == "dummy"), i.e. the exact function the real program
    calls for an already-binarized image."""
    return hpa.analyze_binary(binary_img, dx_res, plot=plot)


def build_frame(distance_um, pixelwidth, mode=PIXELIZATION_MODE):
    """Regenerate the image at the correct resolution for (distance,
    pixelwidth), capping/coarsening pixelwidth if needed, and run it through
    Analysis_neu's real analysis. Returns (image, eff_pw, result)."""
    geom = shape_geometry(distance_um)
    eff_pw = effective_pixel_width(geom, pixelwidth)
    img, n_rows, n_cols = rasterize(geom, eff_pw, mode=mode)
    dx_res = 1.0 / eff_pw
    result = analyze_dummy(img, dx_res, plot=False)
    return img, eff_pw, result


def main():
    distances = np.linspace(D_START, D_END, N)
    pixelwidths = build_pixelwidths()
    analytic_mode = ANALYTIC_MODE_MAP[PIXELIZATION_MODE]

    matrix = np.zeros((N, N), dtype=float)
    analytic_matrix = np.zeros((N, N), dtype=float) if COMPUTE_ANALYTIC else None
    capped_count = 0

    with tqdm(total=N * N, desc="sweep", unit="combo") as pbar:
        for i, d in enumerate(distances):
            geom = shape_geometry(d)
            for j, pw in enumerate(pixelwidths):
                _, eff_pw, result = build_frame(d, pw)
                matrix[i, j] = result["pore_diameter_um"]
                if not np.isclose(eff_pw, pw):
                    capped_count += 1
                if COMPUTE_ANALYTIC:
                    analytic_matrix[i, j], _ = analytic_metric(geom, pw, analytic_mode)
                pbar.set_postfix(d=f"{d:.2f}", pw=f"{pw:.3g}", capped=capped_count)
                pbar.update(1)

    print(f"Pixelization mode: {PIXELIZATION_MODE!r}")
    print(f"Ran Analysis_neu.process_single_file for all {N * N} (distance, pixelwidth) combinations, "
          f"regenerating the image at the correct resolution each time.")
    if capped_count:
        print(f"Note: {capped_count}/{N * N} combinations requested a pixel width finer than the "
              f"{MAX_PIXELS:,}-pixel budget allows; the effective pixel width was coarsened "
              f"just enough to fit (and used consistently for both the image and the analysis).")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    np.save(os.path.join(out_dir, "synthetic_pore_sweep_matrix.npy"), matrix)
    np.savetxt(os.path.join(out_dir, "synthetic_pore_sweep_matrix.csv"), matrix,
               delimiter=",", header=f"rows=distance {D_START}->{D_END} um ({N} steps), "
                                     f"cols=pixelwidth {PW_START} divided by 1..{N} down to {pixelwidths[-1]:.6g} um/px ({N} steps), "
                                     f"pixelization_mode={PIXELIZATION_MODE}")

    plot_heatmap(matrix, distances, pixelwidths)
    make_clip(pixelwidths, out_dir)

    if COMPUTE_ANALYTIC:
        np.save(os.path.join(out_dir, "synthetic_pore_sweep_matrix_analytic.npy"), analytic_matrix)
        np.savetxt(os.path.join(out_dir, "synthetic_pore_sweep_matrix_analytic.csv"), analytic_matrix,
                   delimiter=",", header=f"rows=distance {D_START}->{D_END} um ({N} steps), "
                                         f"cols=pixelwidth {PW_START} divided by 1..{N} down to {pixelwidths[-1]:.6g} um/px ({N} steps), "
                                         f"analytic_mode={analytic_mode} (nested pyramids/cone, exact union area)")
        plot_heatmap(analytic_matrix, distances, pixelwidths,
                     title=f"Analytical mean pore diameter (µm) — nested pyramids, mode: {analytic_mode}")

        diff = matrix - analytic_matrix
        print(f"\nPipeline vs. analytical pixel solution ({PIXELIZATION_MODE!r} vs. {analytic_mode!r}):")
        print(f"  mean diff = {diff.mean():+.4f} µm   mean |diff| = {np.abs(diff).mean():.4f} µm   "
              f"max |diff| = {np.abs(diff).max():.4f} µm")


def plot_heatmap(matrix, distances, pixelwidths, title=None):
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(matrix, origin="upper", aspect="auto", cmap="viridis")

    def tick_idx(n, max_ticks=10):
        step = max(1, n // max_ticks)
        return np.arange(0, n, step)

    xt = tick_idx(len(pixelwidths))
    yt = tick_idx(len(distances))
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{pixelwidths[k]:.3g}" for k in xt], rotation=45, ha="right")
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{distances[k]:.1f}" for k in yt])

    ax.set_xlabel("Pixel width (µm/px)")
    ax.set_ylabel("Square-circle distance (µm)")
    ax.set_title(title or f"Mean pore diameter (µm) — mode: {PIXELIZATION_MODE}")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean pore diameter [µm]")

    plt.show()
    plt.close(fig)


def make_clip(pixelwidths, out_dir, fps=CLIP_FPS, dpi=CLIP_DPI):
    """Animate the pixel-width sweep at a single fixed distance
    (CLIP_DISTANCE): the image is regenerated at the correct resolution for
    each pixel width, so both the array size and the apparent pixelation
    change frame to frame, exactly as imaging the same physical object at
    different pixel widths would look."""
    geom = shape_geometry(CLIP_DISTANCE)
    aspect = geom["width_um"] / geom["height_um"]
    fig = plt.figure(figsize=(5 * aspect, 5))
    fig.set_layout_engine("none")  # Analysis_neu's styleguide sets constrained_layout globally
                                    # (rcParams); passing None here would defer back to that
                                    # rcParam instead of disabling it, so it must be the string "none"
    ax = fig.add_axes([0, 0, 1, 1])  # fill the whole figure: no title, no margins, exact aspect

    def update(frame_idx):
        pw = pixelwidths[frame_idx]
        img, eff_pw, result = build_frame(CLIP_DISTANCE, pw)
        _, n_cols = img.shape

        # rasterize() pads the image by a FIXED PHYSICAL margin (PAD_UM) of
        # background on every side (see its docstring), so the physical
        # extent is a bit larger than geom's raw width/height -- account for
        # that here too. Using the same pad_pixels_for(eff_pw) as rasterize()
        # keeps this frame's extent consistent with the array it actually
        # produced, and -- because the margin is physical, not pixel-count
        # based -- IDENTICAL across every frame of the clip, so the shape's
        # own outline doesn't appear to drift as pixelwidth changes.
        pad_um = pad_pixels_for(eff_pw) * eff_pw
        width_um = geom["width_um"] + 2 * pad_um
        height_um = geom["height_um"] + 2 * pad_um

        ax.clear()
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="upper", aspect="auto",
                  extent=(0, width_um, height_um, 0))
        ax.set_xlim(0, width_um)
        ax.set_ylim(height_um, 0)
        ax.axis("off")

        unit = result["pore_diameter_unit"]
        dx_res = 1.0 / eff_pw
        _, bar_len_px, bar_label = hpa.scale_bar(n_cols, dx_res, unit=unit)
        bar_len_um = bar_len_px * eff_pw
        bar_height_um = height_um * 0.02
        bar_x = width_um - bar_len_um - bar_height_um
        bar_y = height_um - 2 * bar_height_um
        ax.add_patch(plt.Rectangle((bar_x, bar_y), bar_len_um, bar_height_um, color="red"))
        ax.text(bar_x, bar_y, bar_label, color="red", verticalalignment="top", fontweight="bold")

        return []

    anim = animation.FuncAnimation(fig, update, frames=len(pixelwidths), blit=False)
    out_path = os.path.join(out_dir, "synthetic_pore_sweep_clip.gif")
    anim.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print(f"Saved animated clip ({len(pixelwidths)} frames, d={CLIP_DISTANCE} µm) to {out_path}")


if __name__ == "__main__":
    main()
