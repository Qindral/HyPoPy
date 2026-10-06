# -*- coding: utf-8 -*-
"""
Quick test: EDM vs. a Monte-Carlo "largest fitting circle" method, on two
simple synthetic pores -- a circle and a rectangle, both ~100 um in
characteristic size, at a pixel size of 0.5 um/px.

ASSUMPTION (not fully specified in the request): a rectangle needs two
dimensions -- this uses RECT_W x RECT_H um below (edit those if a different
aspect ratio was intended). The circle just uses CIRCLE_DIAM as its diameter.

Method 1 -- EDM: scipy's exact Euclidean distance transform gives, for
every pore pixel, the distance (in PIXELS) to the nearest non-pore pixel;
the per-pixel LOCAL diameter is the plain, always-valid geometric
conversion 2 * pw * that distance (same convention as CRT below, so
edm_vals and crt_vals stay directly, pixel-for-pixel comparable). The
AGGREGATE MEAN of this array underestimates the true pore diameter (mean
distance-to-boundary over a filled disk of radius R is R/3, i.e. the mean
local diameter is only 2R/3), so wherever a single characteristic/summary
diameter is reported (diameter_summary(), the histogram's marker), that
mean gets EDM_CORRECTION_FACTOR/2 (=3) applied on top -- the same
correction_factor=6 (applied directly to the mean of raw pixel distances)
that Analysis_neu._compute_pore_stats uses, confirmed against a real SEM
image in real_image_edm_crt_ogston.py: this corrected mean landed within
Monte-Carlo noise of Analysis_neu's own dummy-image-path result on the
identical mask -- they are, in fact, the exact same formula. Applying that
6x to every INDIVIDUAL pixel instead (rather than once to the mean) would
be wrong: it's a constant multiplier, so it would inflate the max/min/
whole distribution by the same 6x, breaking the direct comparison to CRT
(see EDM_CORRECTION_FACTOR's own docstring for the full reasoning -- this
was, in fact, an earlier bug in this exact script).

Method 2 -- Monte-Carlo circle fit (as described): for MC_TRIES tries, pick
a random PORE pixel, pick a random candidate diameter uniform in
[MC_DIAM_MIN, MC_DIAM_MAX] um, and accept that diameter only if a circle of
that diameter centered on the chosen pixel fits ENTIRELY inside the pore. A
circle of radius r centered at point p fits entirely inside the pore if and
only if r <= EDT(p) (the distance from p to the nearest non-pore pixel) --
that is exactly the definition of the Euclidean distance transform, so the
accept/reject test is a direct radius-vs-EDT(p) comparison, no explicit
boundary walk needed. Accepted diameters (no correction factor here either --
a circle either geometrically fits or it doesn't) are what gets histogrammed.

Method 3 -- Covering Radius Transform (a.k.a. "local thickness", Hildebrand &
Ruegsegger 1997): EDM's radius R(y) at point y is the radius of the largest
ball CENTERED AT y that fits in the pore -- but a point x right next to a
pore wall gets a small R(x) even if it sits inside a much bigger ball
centered a bit further away. CRT fixes that by asking, for every point x,
"what is the radius of the LARGEST fitting ball ANYWHERE that happens to
cover x" (x doesn't need to be its center): CRT(x) = max{R(y) : |x-y| <=
R(y)}. Computed here as a sweep over descending radius levels r: at each
level, "candidates" are points y with R(y) >= r; dilating that set by r
(distance_transform_edt of its complement, thresholded at r) gives every
point currently covered by a radius->=r ball; the first (largest) r at
which a point gets covered is its CRT value. Diameter = 2*CRT(x).
For the CIRCLE this has an exact, trivial answer: since the whole circle IS
its own single maximal ball, CRT is the SAME diameter (100 um) at every
pore pixel -- a delta spike, not a spread -- which is a good sanity check
that the sweep is implemented correctly.

The three methods are NOT expected to land on the same numbers -- see the
paragraphs above for why. The CIRCLE is the one shape with clean closed-form
checks for two of the three (EDM's CORRECTED mean -> the true diameter,
thanks to the correction factor applied once at the end; CRT -> a delta
spike at the true diameter, with no correction needed at all -- and
edm_vals.max() == crt_vals.max() exactly, since both are the same plain
factor-2 conversion of the same underlying radius, see
check_edm_crt_max_identity), so it's a good place to confirm the formulas
behave as expected before looking at the RECTANGLE, which has no such
simple reference values.

Mean pore DIAMETER (the final headline number, see diameter_summary()): CRT
already holds per-pixel diameters directly, no conversion needed. EDM's
array (edm_vals) deliberately holds the UNCORRECTED, factor-2 local
diameter (see Method 1 above), so its mean needs EDM_CORRECTION_FACTOR/2
applied on top of vals.mean() -- diameter_summary() does this, don't reuse
edm_vals.mean() directly elsewhere and expect the true diameter out of it.
Monte-Carlo uses montecarlo_ogston_weighted_radius_um()'s Ogston-style
importance-weighted mean RADIUS (see that function's docstring for why --
in short: naively averaging the accepted candidate diameters is biased,
since large-radius pores accept across a wider range of candidates and so
are overrepresented, while each individual accepted value still
underestimates its own point's true capacity), doubled to match the other
two.
"""

import numpy as np
import matplotlib.pyplot as plt  # no matplotlib.use("Agg") here on purpose --
                                  # this script displays the histograms
                                  # (plt.show()) rather than saving them, which
                                  # needs a real, interactive backend
import matplotlib.animation as animation
import matplotlib.patches as patches
from scipy.ndimage import distance_transform_edt

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CIRCLE_DIAM = 100.0   # um
RECT_W, RECT_H = 100.0, 200.0  # um (see ASSUMPTION above)
PW = .3              # pixel size, um/px
PAD_PIXELS = 3        # background margin, in pixels (see rasterize() docstrings
                       # elsewhere in this repo for why distance_transform_edt
                       # needs real background pixels touching every outer edge)

MC_TRIES = 10000
MC_DIAM_MIN, MC_DIAM_MAX = 1.0, 100.0  # um, candidate circle diameter range
RNG_SEED = 42

EDM_CORRECTION_FACTOR = 6.0  # ONLY valid as a correction of the AGGREGATE MEAN
                             # of raw per-pixel EDM distances (mean distance-to-
                             # boundary over a filled disk of radius R is R/3, so
                             # 6x that mean recovers the true diameter 2R) -- same
                             # convention as Analysis_neu._compute_pore_stats.
                             # Since it's just a constant multiplier, applying it
                             # to the per-pixel ARRAY instead of the scalar mean
                             # would scale every individual pixel by the same 6x,
                             # including the max -- producing a per-pixel "local
                             # diameter" that overshoots the true diameter by 3x
                             # at the point where EDM peaks (6x the radius, not
                             # 2x). So the per-pixel edm_map/edm_vals below use
                             # the plain, always-valid radius-to-diameter factor
                             # of 2 (same as CRT); EDM_CORRECTION_FACTOR is only
                             # ever multiplied onto the already-averaged scalar
                             # mean (see edm_mean_corrected below).


# ---------------------------------------------------------------------------
# Rasterize a solid rectangle (side-length in um) into a padded binary image
# ---------------------------------------------------------------------------
def rasterize_rect(width_um, height_um, pw, pad_px):
    n_cols = max(1, int(round(width_um / pw)))
    n_rows = max(1, int(round(height_um / pw)))
    img = np.ones((n_rows, n_cols), dtype=np.uint8)  # whole rect is pore
    img = np.pad(img, pad_px, mode="constant", constant_values=0)
    return img


def rasterize_circle(diameter_um, pw, pad_px):
    """Circle of the given diameter, center-point pixelization (a pixel is
    pore iff its center lies inside the circle) -- same convention used
    throughout this repo's other synthetic-* scripts."""
    n = max(1, int(round(diameter_um / pw)))
    r = diameter_um / 2.0
    centers = (np.arange(n) + 0.5) * pw
    X, Y = np.meshgrid(centers, centers)
    img = ((X - r) ** 2 + (Y - r) ** 2 <= r ** 2).astype(np.uint8)
    img = np.pad(img, pad_px, mode="constant", constant_values=0)
    return img


CRT_LEVELS = 80  # number of descending radius levels swept (speed/precision knob)


def covering_radius_fill_sequence(img, n_levels=CRT_LEVELS):
    """The actual sweep behind the Covering Radius Transform (see module
    docstring): at each descending radius level r, points whose OWN maximal
    ball already has radius >= r are 'candidates'; dilating that set by r
    (distance_transform_edt of its complement, thresholded at r) covers
    every point reachable by a radius->=r ball centered on a candidate.
    Processing largest-to-smallest and keeping only the FIRST (largest) hit
    per pixel gives the exact covering radius everywhere.

    Returns (frames, levels, mask): `frames[i]` is the cumulative
    radius-so-far array after processing level `levels[i]` -- this is what
    lets the fill process itself be animated (see animate_fill()), not just
    the final result (frames[-1], which run_shape()'s CRT map uses)."""
    mask = img > 0
    R_px = distance_transform_edt(mask)
    r_max = R_px.max()
    result_px = np.zeros_like(R_px)
    unfilled = mask.copy()
    levels = np.linspace(r_max, r_max / n_levels, n_levels) if r_max > 0 else np.array([])
    frames = []
    for r in levels:
        if unfilled.any():
            candidates = R_px >= r
            if candidates.any():
                dist_to_candidate = distance_transform_edt(~candidates)
                newly_covered = unfilled & (dist_to_candidate <= r)
                result_px[newly_covered] = r
                unfilled &= ~newly_covered
        frames.append(result_px.copy())
    # anything still unfilled (at most a few pixels missed between the
    # coarse levels) falls back to its own plain EDM radius
    if frames:
        frames[-1] = frames[-1].copy()
        frames[-1][unfilled] = R_px[unfilled]
    return frames, levels, mask


def edm_fill_sequence(img, n_levels=CRT_LEVELS):
    """The same kind of descending-radius-level sweep as
    covering_radius_fill_sequence, but for PLAIN EDM: at level r, a pixel is
    revealed iff its OWN distance-to-boundary is >= r (no dilation in from
    elsewhere -- that lack of dilation is exactly what makes this EDM rather
    than CRT). Once revealed, a pixel keeps its OWN true distance value for
    all remaining (smaller) levels, so frames[-1] is exactly the plain EDM
    map. Starts from the deepest interior (the medial axis / skeleton) and
    grows outward to the full pore as r shrinks -- for a circle this grows
    smoothly from a single center point; for the rectangle, from the whole
    center *line*, both very different from CRT's near-instant full fill."""
    mask = img > 0
    R_px = distance_transform_edt(mask)
    r_max = R_px.max()
    result_px = np.zeros_like(R_px)
    revealed = np.zeros_like(mask)
    levels = np.linspace(r_max, r_max / n_levels, n_levels) if r_max > 0 else np.array([])
    frames = []
    for r in levels:
        newly_revealed = mask & ~revealed & (R_px >= r)
        result_px[newly_revealed] = R_px[newly_revealed]
        revealed |= newly_revealed
        frames.append(result_px.copy())
    return frames, levels, mask


def _animate_fill_generic(label, method_name, colorbar_label, frames, levels, mask, pw, diam_factor=2.0,
                           interval_ms=90):
    """Shared drawing/update logic behind animate_fill() (CRT, diam_factor=2)
    and animate_fill_edm() (EDM, diam_factor=EDM_CORRECTION_FACTOR):
    background = solid, light gray = pore not yet revealed, colored
    (viridis, shaded by diameter) = revealed so far. Only the frame
    SEQUENCE and the diameter conversion factor differ between the two."""
    diam_frames = [f * pw * diam_factor for f in frames]
    vmax = diam_frames[-1][mask].max() if frames and mask.any() else 1.0

    aspect = mask.shape[1] / max(mask.shape[0], 1)
    fig, ax = plt.subplots(figsize=(6 * aspect, 6))
    base = np.empty(mask.shape + (3,))
    base[~mask] = (0.10, 0.10, 0.10)   # solid / background
    base[mask] = (0.78, 0.78, 0.78)    # pore, not covered yet
    ax.imshow(base, origin="upper")

    cmap = plt.get_cmap("viridis")
    overlay = ax.imshow(np.ma.masked_all(mask.shape), cmap=cmap, vmin=0, vmax=vmax, origin="upper")
    ax.axis("off")
    title = ax.set_title("")
    fig.colorbar(overlay, ax=ax, label=colorbar_label, fraction=0.046, pad=0.03)

    def update(i):
        covered = mask & (frames[i] > 0)
        data = np.ma.masked_where(~covered, diam_frames[i])
        overlay.set_data(data)
        title.set_text(f"{label} ({method_name}): Ø ≥ {levels[i] * pw * diam_factor:.1f} µm  (Stufe {i + 1}/{len(frames)})")
        return [overlay, title]

    return animation.FuncAnimation(fig, update, frames=len(frames), interval=interval_ms, blit=False, repeat=True)


def animate_fill_edm(label, img, pw, n_levels=CRT_LEVELS, interval_ms=90):
    """Visualizes HOW EDM 'fills' the pore: unlike CRT, nothing is dilated
    in from elsewhere -- a point only lights up once the sweep level drops
    to ITS OWN distance-to-boundary. Starts at the medial axis (skeleton)
    and grows outward, ending at exactly the static EDM heatmap (the same
    radial-gradient look already seen in plot_final_maps). Uses the plain
    radius-to-diameter factor of 2 (same as CRT's animation) -- see
    EDM_CORRECTION_FACTOR's docstring for why 6 would be wrong here."""
    frames, levels, mask = edm_fill_sequence(img, n_levels)
    return _animate_fill_generic(label, "EDM", "EDM diameter [µm]", frames, levels, mask, pw)


def montecarlo_diameters_um(img, pw, tries, dmin, dmax, rng):
    """`tries` attempts: random pore pixel + random candidate diameter in
    [dmin, dmax] um; accept the diameter iff a circle of that diameter
    centered there fits entirely inside the pore, i.e. iff its radius
    (converted to pixels via / pw) is <= the EDT value at that pixel.
    Also returns the (row, col) pixel each ACCEPTED diameter was centered
    on -- there's no dense map for this method (unlike EDM/CRT, most pixels
    are never sampled at all), so the "final image" is a scatter of these
    accepted points, not a filled field."""
    dist_px = distance_transform_edt(img > 0)
    pore_coords = np.argwhere(img > 0)
    accepted = []
    accepted_coords = []
    for _ in range(tries):
        py, px = pore_coords[rng.integers(0, len(pore_coords))]
        d = rng.uniform(dmin, dmax)
        r_px = (d / 2.0) / pw
        if r_px <= dist_px[py, px]:
            accepted.append(d)
            accepted_coords.append((py, px))
    return np.array(accepted), len(accepted), np.array(accepted_coords).reshape(-1, 2)


OGSTON_PROB_BINS = 40


def montecarlo_ogston_weighted_radius_um(img, pw, tries, dmin, dmax, rng, n_bins=OGSTON_PROB_BINS):
    """Ogston-style importance-sampling correction of the plain accept/reject
    Monte-Carlo method (montecarlo_diameters_um): the raw accepted radii are
    a SIZE-BIASED sample -- a point with a large true local radius M accepts
    across a wider range of candidate radii than a point near an edge, so it
    shows up more often, while the accepted VALUE itself (candidate radius
    r <= M) still systematically underestimates M. Fix: from ALL `tries`
    trials (not just the accepted ones), estimate the empirical acceptance
    probability p_hat(r) as a function of candidate RADIUS r alone -- the
    only thing a real black-box probe experiment could observe (unlike the
    hidden true per-point EDM field, which this deliberately never looks
    at). Then weight each ACCEPTED sample by 1/p_hat(r_i) and take the
    self-normalized (Hajek) weighted average.

    IMPORTANT CAVEAT: a mathematically EXACT/unbiased correction of this
    scheme is PROVABLY equal to plain EDM's own mean radius -- both are
    estimating the identical quantity (mean local radius at a uniformly
    random pore point), so no valid correction can land on a genuinely
    different number (verified empirically: an earlier, exact version of
    this correction reproduced EDM to within Monte-Carlo noise). Using the
    empirical, BINNED p_hat(r) here (not the true M at each point) is what
    keeps this a legitimate, independent, still-somewhat-approximate
    estimate rather than a relabeled EDM computation.

    Returns (mean_r_um, std_r_um, n_accepted, bin_centers_um, p_hat)."""
    dist_px = distance_transform_edt(img > 0)
    pore_coords = np.argwhere(img > 0)
    n_pore = len(pore_coords)

    idx = rng.integers(0, n_pore, size=tries)
    pts = pore_coords[idx]
    cand_r_um = rng.uniform(dmin, dmax, size=tries) / 2.0
    cand_r_px = cand_r_um / pw
    accept = cand_r_px <= dist_px[pts[:, 0], pts[:, 1]]

    bin_edges = np.linspace(dmin / 2.0, dmax / 2.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(cand_r_um, bin_edges) - 1, 0, n_bins - 1)
    p_hat = np.full(n_bins, np.nan)
    for b in range(n_bins):
        in_bin = bin_idx == b
        if in_bin.any():
            p_hat[b] = accept[in_bin].mean()
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    valid_bins = ~np.isnan(p_hat)
    if valid_bins.any():
        p_hat[~valid_bins] = np.interp(bin_centers[~valid_bins], bin_centers[valid_bins], p_hat[valid_bins])
    # acceptance probability is monotone non-increasing in r by construction
    # of the accept rule -- enforce it to smooth out binning noise
    p_hat = np.minimum.accumulate(p_hat)

    accepted_r = cand_r_um[accept]
    accepted_bins = bin_idx[accept]
    p_at_accept = np.maximum(p_hat[accepted_bins], 1e-6)
    w = 1.0 / p_at_accept
    # classic inverse-probability-weighting instability: a handful of
    # samples landing in a rarely-accepted (small p_hat) bin get an
    # enormous weight and can single-handedly dominate the whole average.
    # Clipping at a high percentile trades a little bias for a lot less
    # variance -- standard practice for importance/IPW estimators.
    if w.size:
        w = np.minimum(w, np.percentile(w, 99.0))

    if accepted_r.size == 0 or w.sum() <= 0:
        return 0.0, 0.0, 0, bin_centers, p_hat
    mean_r = float(np.sum(accepted_r * w) / np.sum(w))
    var_r = float(np.sum(w * (accepted_r - mean_r) ** 2) / np.sum(w))
    std_r = float(np.sqrt(max(var_r, 0.0)))
    return mean_r, std_r, int(accepted_r.size), bin_centers, p_hat


def plot_ogston_acceptance(label, bin_centers_um, p_hat):
    """Shows the empirical acceptance-probability-vs-candidate-radius curve
    the importance weights (1/p_hat) above are built from."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(bin_centers_um, p_hat, color="#eb6834", linewidth=2)
    ax.fill_between(bin_centers_um, p_hat, color="#eb6834", alpha=0.25)
    ax.set_xlabel("Kandidaten-Radius r [µm]")
    ax.set_ylabel("Akzeptanzwahrscheinlichkeit p_hat(r)")
    ax.set_title(f"{label}: Ogston-Gewichtungskurve (Gewicht je Probe = 1 / p_hat(r))")
    ax.set_ylim(0, 1.02)


def draw_typical_pore_circle(ax, image_shape, pw, diameter_um, color="#e34948", corner="upper_left",
                             label_text=None):
    """Draws a circle of the given TRUE physical diameter directly on a
    real-space image, positioned in one corner with a small margin -- a
    visual 'ruler' so the reader can compare a characteristic pore size
    against the actual visible pores/gaps at a glance, not just read a
    number off a histogram. diameter_um is converted to pixels via pw
    (um/px), matching the image's own axes (imshow's default pixel
    coordinates, origin="upper"). label_text defaults to a generic
    "typische Pore" caption; pass e.g. "EDM" to caption it by method."""
    h, w = image_shape[0], image_shape[1]
    r_px = (diameter_um / 2.0) / pw
    # generous margin: room for the circle PLUS a two-line label above it,
    # not just the circle's own radius
    margin = max(r_px * 1.8, 0.10 * min(h, w))
    if corner == "upper_left":
        cx, cy = margin, margin
    elif corner == "upper_right":
        cx, cy = w - margin, margin
    elif corner == "lower_left":
        cx, cy = margin, h - margin
    else:  # lower_right
        cx, cy = w - margin, h - margin

    circ = patches.Circle((cx, cy), r_px, fill=False, edgecolor=color, linewidth=2.0, zorder=6)
    ax.add_patch(circ)
    # imshow's default origin="upper" means SMALLER y is HIGHER on screen,
    # so the circle's visual top is at (cx, cy - r_px); va="bottom" anchors
    # the text's own bottom edge there so it grows further up, clear of the
    # circle outline.
    prefix = label_text if label_text is not None else "typische Pore"
    ax.annotate(f"{prefix}\nØ {diameter_um*1000:.0f} nm", xy=(cx, cy - r_px), xytext=(0, 6),
                textcoords="offset points", ha="center", va="bottom", fontsize=8,
                color=color, fontweight="bold")


def plot_final_maps(label, img, mask, edm_map, crt_map, mc_coords, mc_vals, typical_diameters_um=None, pw=None):
    """The 'end image' for all three methods, side by side on a SHARED color
    scale: EDM and CRT are dense fields (every pore pixel has a value), so
    they're drawn as filled maps; Monte-Carlo only ever visits a random
    handful of pixels, so its 'end image' is a scatter of the accepted
    (pixel, diameter) samples over the pore's silhouette instead. If
    typical_diameters_um (a 3-tuple: EDM, CRT, Monte-Carlo diameter in um --
    any entry may be None to skip that panel) and pw are given, each panel
    gets a reference circle at ITS OWN method's characteristic size, not a
    single shared value -- so the size difference between methods is
    visible directly on the image, not just in the histogram."""
    vmax = max(
        edm_map.max() if edm_map.size else 0.0,
        crt_map.max() if crt_map.size else 0.0,
        mc_vals.max() if mc_vals.size else 0.0,
    )
    base = np.empty(img.shape + (3,))
    base[~mask] = (0.10, 0.10, 0.10)
    base[mask] = (0.82, 0.82, 0.82)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.3))
    for ax in axes:
        ax.imshow(base, origin="upper")
        ax.axis("off")
        ax.set_aspect("equal")

    im = axes[0].imshow(np.ma.masked_where(~mask, edm_map), cmap="viridis", vmin=0, vmax=vmax, origin="upper")
    axes[0].set_title("EDM")

    axes[1].imshow(np.ma.masked_where(~mask, crt_map), cmap="viridis", vmin=0, vmax=vmax, origin="upper")
    axes[1].set_title("Covering Radius Transform")

    if mc_coords.size:
        axes[2].scatter(mc_coords[:, 1], mc_coords[:, 0], c=mc_vals, cmap="viridis",
                         vmin=0, vmax=vmax, s=8, linewidths=0)
    axes[2].set_xlim(0, img.shape[1])
    axes[2].set_ylim(img.shape[0], 0)
    axes[2].set_title(f"Monte-Carlo circle fit (n={mc_vals.size})")

    fig.suptitle(f"{label}: final result — all three methods")
    fig.colorbar(im, ax=list(axes), label="Local diameter [µm]", fraction=0.025, pad=0.02)

    if typical_diameters_um is not None and pw is not None:
        panel_names = ("EDM", "CRT", "Monte-Carlo")
        for ax, diam, name in zip(axes, typical_diameters_um, panel_names):
            if diam is not None:
                draw_typical_pore_circle(ax, img.shape, pw, diam, color="#e34948", label_text=name)


def mark_characteristic_point(ax, x, color, label=None, level=0):
    """Marks a single characteristic value (typically a method's mean) right
    on top of a histogram/density plot: a dashed vertical line down to the
    axis and a downward-pointing marker near the top, so 'the' pore size
    this method stands for is visible at a glance, not just in the printed
    numbers. Uses the CURRENT ylim, so call this after the histogram(s) are
    already drawn. `level` (0, 1, 2, ...) staggers the marker/label
    downward for values that sit too close together on the x-axis to give
    each its own row at the top without overlapping -- see
    mark_characteristic_points() below, which computes it automatically."""
    ymin, ymax = ax.get_ylim()
    y_frac = 0.94 - 0.14 * level
    y_marker = ymin + y_frac * (ymax - ymin)
    ax.axvline(x, color=color, linestyle="--", linewidth=1.2, alpha=0.85, ymax=max(y_frac, 0.05))
    ax.plot([x], [y_marker], marker="v", markersize=9, color=color,
            markeredgecolor="black", markeredgewidth=0.6, zorder=5, clip_on=False)
    if label:
        ax.annotate(label, xy=(x, y_marker), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color=color, fontweight="bold")


def mark_characteristic_points(ax, points):
    """points: list of (value, color, label). Places one
    mark_characteristic_point() per entry, staggering the vertical level
    (see that function's `level` argument) whenever two values are close
    enough on the x-axis that their markers/labels would otherwise collide
    -- e.g. EDM and CRT often land within a few percent of each other for a
    simple circle, and unstaggered labels would just overprint each other."""
    xmin, xmax = ax.get_xlim()
    threshold = 0.10 * (xmax - xmin)
    placed = []  # (value, level) already placed
    for value, color, label in sorted(points, key=lambda p: p[0]):
        level = 0
        while any(abs(value - v) < threshold and lv == level for v, lv in placed):
            level += 1
        placed.append((value, level))
        mark_characteristic_point(ax, value, color, label, level=level)


def plot_histogram(label, edm_vals, crt_vals, mc_vals, n_accepted, mc_char_diam, edm_char_diam):
    """The per-pixel/per-sample diameter distributions for all three
    methods, each with its own characteristic point marked on top. CRT uses
    its own array's mean directly (no correction needed). EDM and
    Monte-Carlo both use a corrected characteristic value instead of their
    raw array's mean: edm_char_diam is edm_vals.mean() scaled by
    EDM_CORRECTION_FACTOR/2 (edm_vals itself deliberately holds the
    UNCORRECTED, per-pixel-comparable-to-CRT local diameter -- see
    EDM_CORRECTION_FACTOR's docstring -- so its raw mean underestimates the
    true diameter and needs this same correction applied to Analysis_neu);
    mc_char_diam is the Ogston-corrected value from diameter_summary(), NOT
    mc_vals.mean() (biased raw accepted-sample mean -- see
    montecarlo_ogston_weighted_radius_um's docstring). Both markers sitting
    away from their own raw histogram's mean/peak is the point: a visible
    reminder that the reported values aren't just 'the average of the
    plotted array'."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(edm_vals, bins=40, density=True, alpha=0.5, color="#2a78d6", label=f"EDM (n={edm_vals.size})")
    ax.hist(crt_vals, bins=40, density=True, alpha=0.5, color="#1baf7a",
             label=f"Covering Radius Transform (n={crt_vals.size})")
    if n_accepted:
        ax.hist(mc_vals, bins=40, density=True, alpha=0.5, color="#eb6834",
                 label=f"Monte-Carlo circle fit (n={n_accepted}/{MC_TRIES})")
    ax.set_xlabel("Local pore diameter [µm]")
    ax.set_ylabel("Density")
    ax.set_title(f"EDM vs. CRT vs. Monte-Carlo circle fit — {label}")
    ax.legend()

    points = [(edm_char_diam, "#2a78d6", f"{edm_char_diam:.1f}"),
              (crt_vals.mean(), "#1baf7a", f"{crt_vals.mean():.1f}")]
    if n_accepted:
        points.append((mc_char_diam, "#eb6834", f"{mc_char_diam:.1f}"))
    mark_characteristic_points(ax, points)


def check_edm_crt_max_identity(edm_vals, crt_vals):
    """Prints a sanity check for a real mathematical identity: CRT is a
    (grayscale) dilation of EDM by itself, so max(CRT) always equals
    max(EDM) EXACTLY -- the single point where EDM reaches its global
    maximum trivially covers itself (distance 0 <= its own radius), and CRT
    can never exceed that global max anywhere else either (CRT(x) = max of
    R(y) over all y whose ball reaches x, which is bounded above by the
    largest R(y) that exists anywhere). Since edm_vals/crt_vals both use the
    same plain radius-to-diameter factor of 2 (EDM_CORRECTION_FACTOR is
    never applied to the per-pixel arrays, only to the aggregate mean --
    see that constant's docstring), the ratio should come out EXACTLY 1.0,
    not just proportionally consistent, if both are implemented correctly."""
    if not (edm_vals.size and crt_vals.size):
        return
    ratio = edm_vals.max() / crt_vals.max()
    ok = "OK" if abs(ratio - 1.0) < 1e-6 else "ABWEICHUNG"
    print(f"  [Konsistenz-Check] EDM_max / CRT_max = {ratio:.6f}  (erwartet 1.000000 -- {ok}: "
          f"die global groesste Pore hat bei EDM und CRT exakt denselben Wert, da beide denselben "
          f"Radius-zu-Durchmesser-Faktor 2 verwenden)")


def run_shape(label, img):
    mask = img > 0
    dist_px = distance_transform_edt(mask)
    # Plain radius-to-diameter factor of 2 -- NOT EDM_CORRECTION_FACTOR, which
    # is only valid for the aggregate mean (see its docstring). This keeps
    # edm_vals directly, correctly comparable to crt_vals pixel-for-pixel.
    edm_map = np.zeros(img.shape)
    edm_map[mask] = dist_px[mask] * PW * 2.0
    edm_vals = edm_map[mask]
    edm_mean_corrected = edm_vals.mean() * (EDM_CORRECTION_FACTOR / 2.0) if edm_vals.size else 0.0

    frames, _, _ = covering_radius_fill_sequence(img)
    crt_map = frames[-1] * PW * 2.0 if frames else np.zeros(img.shape)
    crt_vals = crt_map[mask]

    rng = np.random.default_rng(RNG_SEED)
    mc_vals, n_accepted, mc_coords = montecarlo_diameters_um(img, PW, MC_TRIES, MC_DIAM_MIN, MC_DIAM_MAX, rng)

    print(f"\n[{label}] image size {img.shape[1]}x{img.shape[0]} px "
          f"(pixel size {PW} um/px)")
    print(f"  EDM (local):  n={edm_vals.size:6d}  mean={edm_vals.mean():7.2f} um  "
          f"std={edm_vals.std():6.2f} um  min={edm_vals.min():6.2f}  max={edm_vals.max():6.2f}  "
          f"| mean-corrected={edm_mean_corrected:7.2f} um")
    print(f"  CRT:          n={crt_vals.size:6d}  mean={crt_vals.mean():7.2f} um  "
          f"std={crt_vals.std():6.2f} um  min={crt_vals.min():6.2f}  max={crt_vals.max():6.2f}")
    if n_accepted:
        print(f"  Monte-Carlo:  n={n_accepted:6d}/{MC_TRIES}  mean={mc_vals.mean():7.2f} um  "
              f"std={mc_vals.std():6.2f} um  min={mc_vals.min():6.2f}  max={mc_vals.max():6.2f}")
    else:
        print("  Monte-Carlo:  0 accepted tries (diameter range likely too large for this pore)")
    check_edm_crt_max_identity(edm_vals, crt_vals)

    plot_final_maps(label, img, mask, edm_map, crt_map, mc_coords, mc_vals)

    return edm_vals, crt_vals, mc_vals, n_accepted


def animate_fill(label, img, pw, n_levels=CRT_LEVELS, interval_ms=90):
    """Visualizes HOW the Covering Radius Transform fills the pore: the
    largest fitting balls appear first (a few big blobs), then progressively
    smaller ones mop up the corners/edges they missed, until the whole pore
    is covered."""
    frames, levels, mask = covering_radius_fill_sequence(img, n_levels)
    return _animate_fill_generic(label, "CRT", "Covering-radius diameter [µm]", frames, levels, mask, pw,
                                  interval_ms=interval_ms)


METHOD_NAMES = ("EDM", "CRT", "Monte-Carlo")
METHOD_COLORS = {"EDM": "#2a78d6", "CRT": "#1baf7a", "Monte-Carlo": "#eb6834"}


def diameter_summary(label, edm_vals, crt_vals, mc_ogston_radius):
    """The final headline number this whole script has been building
    towards: mean PORE DIAMETER from all three methods, side by side. CRT:
    taken directly, no conversion needed -- it already holds per-pixel
    DIAMETERS (factor 2). EDM: edm_vals ALSO holds the plain factor-2 local
    diameter (deliberately NOT pre-multiplied by EDM_CORRECTION_FACTOR, so
    it stays directly comparable to crt_vals pixel-for-pixel -- see that
    constant's docstring), so its mean is scaled by
    EDM_CORRECTION_FACTOR/2 here, once, as the aggregate correction it was
    always meant to be. Monte-Carlo: montecarlo_ogston_weighted_radius_um()
    works internally in RADIUS (that's how the Ogston probe experiment --
    'does a ball of radius r fit' -- is naturally framed), so its (mean_r,
    std_r) is doubled here to match the other two."""
    print(f"\n[{label}] Mittlerer Porendurchmesser:")
    means_d, stds_d, ns = [], [], []
    for name, vals, factor in (("EDM", edm_vals, EDM_CORRECTION_FACTOR / 2.0), ("CRT", crt_vals, 1.0)):
        d_mean, d_std = float(vals.mean()) * factor, float(vals.std()) * factor
        print(f"  {name:12s}: d = {d_mean:7.2f} +/- {d_std:5.2f} um  (n={vals.size})")
        means_d.append(d_mean)
        stds_d.append(d_std)
        ns.append(vals.size)

    mc_mean_r, mc_std_r, mc_n = mc_ogston_radius
    mc_mean_d, mc_std_d = mc_mean_r * 2.0, mc_std_r * 2.0
    print(f"  {'Monte-Carlo':12s}: d = {mc_mean_d:7.2f} +/- {mc_std_d:5.2f} um  "
          f"(Ogston-Gewichtung, n_akzeptiert={mc_n})")
    means_d.append(mc_mean_d)
    stds_d.append(mc_std_d)
    ns.append(mc_n)
    return means_d, stds_d, ns


def plot_diameter_summary(results):
    """results: {shape_label: (means_d, stds_d, ns)} -- one grouped bar chart,
    mean pore diameter (+/- std as an error bar) per method, one bar group
    per shape, so all three methods and both shapes are readable at a glance."""
    labels = list(results.keys())
    x = np.arange(len(METHOD_NAMES))
    n_labels = len(labels)
    width = 0.7 / max(n_labels, 1)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    shape_colors = ["#52514e", "#c98500"]  # neutral shade per shape group
    for i, label in enumerate(labels):
        means_d, stds_d, _ = results[label]
        offset = (i - (n_labels - 1) / 2.0) * width
        ax.bar(x + offset, means_d, width, yerr=stds_d, capsize=4,
               label=label, color=shape_colors[i % len(shape_colors)])

    ax.set_xticks(x)
    ax.set_xticklabels(METHOD_NAMES)
    ax.set_ylabel("Mittlerer Porendurchmesser [µm]")
    ax.set_title("Mittlerer Porendurchmesser je Methode und Form")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.8)


def main():
    circle_img = rasterize_circle(CIRCLE_DIAM, PW, PAD_PIXELS)
    rect_img = rasterize_rect(RECT_W, RECT_H, PW, PAD_PIXELS)

    print(f"Circle: diameter {CIRCLE_DIAM} um   |   Rectangle: {RECT_W} x {RECT_H} um   "
          f"|   pixel size {PW} um/px")

    results = {}
    for shape_label, img in [("Circle", circle_img), ("Rectangle", rect_img)]:
        edm_vals, crt_vals, mc_vals, n_accepted = run_shape(shape_label, img)
        rng_ogston = np.random.default_rng(RNG_SEED)
        mc_mean_r, mc_std_r, mc_n, bin_centers, p_hat = montecarlo_ogston_weighted_radius_um(
            img, PW, MC_TRIES, MC_DIAM_MIN, MC_DIAM_MAX, rng_ogston)
        plot_ogston_acceptance(shape_label, bin_centers, p_hat)
        edm_char_diam = edm_vals.mean() * (EDM_CORRECTION_FACTOR / 2.0)
        plot_histogram(shape_label, edm_vals, crt_vals, mc_vals, n_accepted, mc_mean_r * 2.0, edm_char_diam)
        results[shape_label] = diameter_summary(shape_label, edm_vals, crt_vals,
                                                 (mc_mean_r, mc_std_r, mc_n))

    plot_diameter_summary(results)

    # FuncAnimation objects must stay referenced or the animation stops --
    # keep all four alive until plt.show() returns.
    anims = [
        animate_fill_edm("Circle", circle_img, PW),
        animate_fill_edm("Rectangle", rect_img, PW),
        animate_fill("Circle", circle_img, PW),
        animate_fill("Rectangle", rect_img, PW),
    ]
    plt.show()  # blocks until all figure windows are closed


if __name__ == "__main__":
    main()
