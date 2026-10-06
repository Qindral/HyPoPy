# -*- coding: utf-8 -*-
"""
Investigates how PIXEL RESOLUTION ALONE affects pore-size estimates from two
methods:
  - HypoPy  : Analysis_neu's real EDM pipeline, via hypopy_pore_analysis.py.
  - CRT     : the Covering Radius Transform, via synthetic_edm_crt_ogston.py.

Unlike synthetic_pore_sweep.py (which RE-RASTERIZES a continuous geometric
mask at each pixel width), this script deliberately does the opposite: it
creates ONE coarse binary pixel mask up front and then refines it purely by
PIXEL SUBDIVISION -- each ORIGINAL (coarse) pixel becomes an f x f block of
identical sub-pixels (np.kron, exact block replication, no
interpolation/smoothing whatsoever) -- so the underlying geometric shape
never changes and is never regenerated or rescaled; only the sampling
resolution increases. This mirrors "zooming into an already-binarized
image" rather than "re-imaging the same physical object at a different
pixel width".

Shapes are specified in REAL PHYSICAL UNITS (um), not pixel counts -- e.g.
CIRCLE_DIAMETER_UM = 100.0 -- and PW_START_UM sets the size of the ONE
COARSE starting pixel; the initial pixel grid is sized so it exactly FILLS
that physical extent (n_coarse_px = size_um / PW_START_UM). All downstream
results are rescaled back to real um (see run_study()'s `pixel_width_um`),
so the convergence plot's y-axis and the reference line are true micrometers.

The subdivision factor f is NOT repeated halving/doubling (which would only
reach powers of 2) -- every step subdivides the ORIGINAL coarse mask
directly by the next INTEGER (f = 1, 2, 3, 4, ..., N_STEPS), so each
original coarse pixel becomes an exact f x f grid of sub-pixels, and image
side length grows linearly with the step (not exponentially).

hypopy() and crt() below are thin, algorithm-free adapters: they only call
the project's REAL existing implementations
(hypopy_pore_analysis.analyze_binary -> Analysis_neu._compute_pore_stats,
and synthetic_edm_crt_ogston.covering_radius_fill_sequence respectively) --
nothing about the pore-size algorithms themselves is reimplemented here.
Both are called with dx_res=1 (i.e. "1 physical unit per CURRENT
sub-pixel"), so their raw return value is in units of the CURRENT
sub-pixel width; the study loop rescales that back to the constant,
resolution-independent unit of the ORIGINAL coarse pixel -- see
run_study()'s `pixel_width` line.

Performance note: HypoPy's backend runs a watershed segmentation + a
3300-sample bootstrap on every call, and CRT runs ~2*n_levels distance
transforms; both cost grows with image AREA, which grows with f**2 = (step+1)**2
(quadratic in the step, not exponential) -- N_STEPS=12 is comfortable.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt  # no matplotlib.use("Agg") on purpose -- this
                                  # displays (plt.show()), doesn't save
from scipy.ndimage import gaussian_filter

# hypopy_pore_analysis.py and synthetic_edm_crt_ogston.py are sibling
# modules in tests/throughput/; add this script's own dir to sys.path so the
# sibling imports work regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hypopy_pore_analysis as hpa
import synthetic_edm_crt_ogston as sedm

# ---------------------------------------------------------------------------
# Configuration -- change these to control the study
# ---------------------------------------------------------------------------
SHAPE = "circle"          # "circle", "rectangle", "random"
N_STEPS = 12              # number of refinement steps; step k subdivides the ORIGINAL
                           # coarse pixel by integer factor (k+1) -- i.e. f = 1, 2, 3, ..., N_STEPS
PAD_PIXELS = 3            # background margin, in COARSE pixels (refined along with everything else)

# Shapes are specified in REAL PHYSICAL UNITS (um), not in pixels -- PW_START_UM
# is the size of ONE COARSE (starting) pixel in um; the coarse pixel grid is
# then sized so that pixel grid exactly FILLS the given physical extent
# (n_coarse_px = size_um / PW_START_UM). This is the "grobe Form" every
# refinement step subdivides -- see create_pore()/refine_mask().
PW_START_UM = 2.0                    # physical size of one COARSE pixel, in um/px
CIRCLE_DIAMETER_UM = 100.0            # circle diameter, in real um
RECT_SIZE_UM = (100.0, 100.0)         # rectangle (width, height), in real um
RANDOM_SIZE_UM = (150.0, 150.0)       # canvas size for the random pore, in real um
RANDOM_SEED = 42

# How a COARSE pixel is classified as pore/background for a CURVED boundary
# (only the circle has one -- the rectangle's edges already fall exactly on
# the coarse pixel grid, so it has no partial-pixel ambiguity regardless of
# this setting). Same 3 rules pyramid_riemann_demo.py compares:
#   "min"  -- pore only if the pixel is FULLY inside  -> systematically UNDERESTIMATES size
#   "mean" -- pore iff the pixel's CENTER is inside    -> least biased on average (default)
#   "max"  -- pore if there is ANY overlap at all      -> systematically OVERESTIMATES size
RASTER_MODE = "mean"


# ---------------------------------------------------------------------------
# hypopy() / crt(): thin adapters, NOT implementations -- see module
# docstring. Both take a single binary pixel mask and return a single float
# pore-size value, in units of the mask's OWN (current) pixel width.
# ---------------------------------------------------------------------------
def hypopy(mask):
    result = hpa.analyze_binary(mask, dx_res=1.0)
    return result["pore_diameter_um"]


def crt(mask, n_levels=80):
    frames, _, m = sedm.covering_radius_fill_sequence(mask, n_levels=n_levels)
    if not frames or not m.any():
        return 0.0
    return float(frames[-1][m].mean() * 2.0)


# ---------------------------------------------------------------------------
# Pore generation -- creates ONE coarse binary mask, once, at the physical
# size given (um), with the COARSE pixel grid sized so it exactly FILLS that
# physical extent (n_coarse_px = size_um / pw_start_um). Returns
# (mask, reference_diameter_um_or_None) -- the reference is in real um.
# ---------------------------------------------------------------------------
def create_pore(shape=SHAPE, pad_px=PAD_PIXELS, pw_start_um=PW_START_UM, raster_mode=RASTER_MODE):
    if shape == "circle":
        d_um = CIRCLE_DIAMETER_UM
        d_px = d_um / pw_start_um  # coarse pixels needed to fill the physical diameter
        n = max(1, int(round(d_px)))
        r = d_px / 2.0

        edges = np.arange(n + 1)
        XE, YE = np.meshgrid(edges, edges)
        corner_in = (XE - r) ** 2 + (YE - r) ** 2 <= r ** 2
        c00, c01 = corner_in[:-1, :-1], corner_in[:-1, 1:]
        c10, c11 = corner_in[1:, :-1], corner_in[1:, 1:]

        if raster_mode == "min":
            mask = (c00 & c01 & c10 & c11).astype(np.uint8)
        elif raster_mode == "max":
            mask = (c00 | c01 | c10 | c11).astype(np.uint8)
        elif raster_mode == "mean":
            centers = edges[:-1] + 0.5  # cell-center sample
            XC, YC = np.meshgrid(centers, centers)
            mask = ((XC - r) ** 2 + (YC - r) ** 2 <= r ** 2).astype(np.uint8)
        else:
            raise ValueError(f"Unknown raster_mode: {raster_mode!r}")
        reference = d_um  # exact: the true diameter

    elif shape == "rectangle":
        w_um, h_um = RECT_SIZE_UM
        n_cols = max(1, int(round(w_um / pw_start_um)))
        n_rows = max(1, int(round(h_um / pw_start_um)))
        mask = np.ones((n_rows, n_cols), dtype=np.uint8)
        # Equivalent-area diameter -- the conventional reference for a
        # non-circular shape. NOT exact for the 6x-mean-EDM formula (that
        # formula is only exactly calibrated for a circle, see
        # synthetic_edm_crt_ogston.py's module docstring) -- just the usual
        # "same-area circle" comparison point.
        reference = 2.0 * np.sqrt((w_um * h_um) / np.pi)

    elif shape == "random":
        w_um, h_um = RANDOM_SIZE_UM
        n_cols = max(1, int(round(w_um / pw_start_um)))
        n_rows = max(1, int(round(h_um / pw_start_um)))
        rng = np.random.default_rng(RANDOM_SEED)
        noise = rng.normal(size=(n_rows, n_cols))
        smooth = gaussian_filter(noise, sigma=3.0)
        mask = (smooth > np.median(smooth)).astype(np.uint8)
        reference = None  # no closed-form reference for an arbitrary blob

    else:
        raise ValueError(f"Unknown shape: {shape!r}")

    mask = np.pad(mask, pad_px, mode="constant", constant_values=0)
    return mask, reference


# ---------------------------------------------------------------------------
# Pixel refinement -- EXACT block subdivision (np.kron), no interpolation.
# Every pixel of `mask` becomes an f x f block of identical sub-pixels, so
# the binary shape is bit-for-bit preserved; only the pixel-grid resolution
# increases. Always called on the ORIGINAL coarse mask (see run_study()),
# never on a previously-refined one -- so f is the TOTAL subdivision factor
# relative to the original pixel, not a compounding per-step factor.
# ---------------------------------------------------------------------------
def refine_mask(mask, factor):
    block = np.ones((factor, factor), dtype=mask.dtype)
    return np.kron(mask, block)


# ---------------------------------------------------------------------------
# Study loop
# ---------------------------------------------------------------------------
def run_study(shape=SHAPE, n_steps=N_STEPS, pw_start_um=PW_START_UM, raster_mode=RASTER_MODE):
    mask, reference = create_pore(shape, pw_start_um=pw_start_um, raster_mode=raster_mode)

    steps, factors, n_pixels_side, hypopy_vals, crt_vals = [], [], [], [], []
    for step in range(n_steps):
        factor = step + 1  # divide the ORIGINAL coarse pixel by 1, 2, 3, ...
                            # -- NOT repeated halving -- so every step
                            # subdivides the SAME original coarse mask
                            # directly (see refine_mask()'s docstring).
        current = refine_mask(mask, factor)
        h_raw = hypopy(current)
        c_raw = crt(current)
        # Rescale from "1 unit per CURRENT sub-pixel" to the actual physical
        # sub-pixel width (um), so every step's result is a real um value.
        pixel_width_um = pw_start_um / factor
        hypopy_vals.append(h_raw * pixel_width_um)
        crt_vals.append(c_raw * pixel_width_um)
        steps.append(step)
        factors.append(factor)
        n_pixels_side.append(current.shape[1])

    return {
        "shape": shape,
        "steps": np.array(steps),
        "factors": np.array(factors),
        "n_pixels_side": np.array(n_pixels_side),
        "hypopy": np.array(hypopy_vals),
        "crt": np.array(crt_vals),
        "reference": reference,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_convergence(results):
    steps = results["steps"]
    reference = results["reference"]
    has_ref = reference is not None

    fig, axes = plt.subplots(1, 2 if has_ref else 1, figsize=(12 if has_ref else 6, 4.5))
    ax0 = axes[0] if has_ref else axes

    ax0.plot(steps, results["hypopy"], "o-", label="HypoPy", color="#2a78d6")
    ax0.plot(steps, results["crt"], "s-", label="CRT", color="#1baf7a")
    if has_ref:
        ax0.axhline(reference, color="black", linestyle="--", linewidth=1, label="Referenz")
    ax0.set_xlabel("Verfeinerungsschritt")
    ax0.set_ylabel("Porengröße [µm]")
    ax0.set_title(f"Konvergenz der Porengröße ({results['shape']})")
    ax0.legend()

    if has_ref:
        err_hypopy = np.abs(results["hypopy"] - reference) / reference
        err_crt = np.abs(results["crt"] - reference) / reference
        ax1 = axes[1]
        ax1.plot(steps, err_hypopy, "o-", label="HypoPy", color="#2a78d6")
        ax1.plot(steps, err_crt, "s-", label="CRT", color="#1baf7a")
        ax1.set_xlabel("Verfeinerungsschritt")
        ax1.set_ylabel("relativer Fehler")
        ax1.set_yscale("log")
        ax1.set_title("Relativer Fehler vs. Referenz")
        ax1.legend()

    fig.tight_layout()
    plt.show()


def main():
    results = run_study()
    print(f"Shape: {results['shape']}")
    for step, f, n, h, c in zip(results["steps"], results["factors"], results["n_pixels_side"],
                                 results["hypopy"], results["crt"]):
        print(f"  step {step} (1/{f}): {n}x{n} px   HypoPy={h:.4f} µm   CRT={c:.4f} µm")
    if results["reference"] is not None:
        print(f"  Referenz: {results['reference']:.4f} µm")

    plot_convergence(results)


if __name__ == "__main__":
    main()
