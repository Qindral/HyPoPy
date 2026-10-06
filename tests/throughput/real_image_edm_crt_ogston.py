# -*- coding: utf-8 -*-
"""
Applies the same three pore-size methods from synthetic_edm_vs_montecarlo.py
(EDM, Covering Radius Transform, Ogston-weighted Monte-Carlo) to a REAL SEM
image, instead of a synthetic circle/rectangle.

Pipeline:
  1. Read the raw (unnormalized) pixel values via PIL -- NOT
     Analysis_neu.load_image_into_array(), which divides by the image max
     and would make an absolute threshold like 25800 meaningless.
  2. Read the pixel scale (um/px) via Analysis_neu.extract_scale_info(),
     which already knows how to pull this from FEI-SEM tag blocks, OME-XML,
     or standard TIFF resolution tags.
  3. Threshold at THRESHOLD (dark = pore, i.e. pore = image <= THRESHOLD --
     matches Analysis_neu.threshold_single_mask's pores_bright=False branch).
  4. Clean up with Analysis_neu._cleanup_binary() (3x3 morphological
     close+open, then remove 1-pixel islands) -- the raw threshold mask is
     visibly grain-noisy (a real SEM image, unlike the noiseless synthetic
     shapes), and EDM/CRT would otherwise be dominated by that speckle
     rather than the actual fiber-network pore structure.
  5. Run EDM, CRT, and Ogston-weighted Monte-Carlo (imported directly from
     synthetic_edm_vs_montecarlo.py -- same functions, no reimplementation),
     PLUS Analysis_neu's own real pipeline (process_single_file's 'dummy
     image' path -- the same one every synthetic_*.py script in this repo
     uses) on the identical cleaned mask, and report mean pore DIAMETER
     +/- std for all four.

  Note on scale: edm_map/edm_vals (the per-pixel arrays used for the map,
  histogram, min/max and the EDM-vs-CRT max identity check) use the plain,
  always-valid radius-to-diameter factor of 2 -- the SAME convention as
  crt_map/crt_vals, so the two are directly, pixel-for-pixel comparable
  (and edm_vals.max() == crt_vals.max() exactly). sedm.EDM_CORRECTION_FACTOR
  (=6) is only ever applied to the AGGREGATE MEAN of raw pixel distances,
  as edm_diam_corrected below -- the same correction
  Analysis_neu._compute_pore_stats applies (mean diameter =
  6*pixelwidth*mean(dist_px), calibrated so a well-resolved CIRCULAR pore's
  mean converges to its true diameter -- see synthetic_pore_sweep.py's disk
  sanity check, and EDM_CORRECTION_FACTOR's own docstring in
  synthetic_edm_crt_ogston.py for why it must NOT be applied to the whole
  per-pixel array). Since the dummy-image path runs the identical formula
  on the identical mask, edm_diam_corrected and Analysis_neu are expected
  to land within Monte-Carlo/floating-point noise of each other here,
  essentially as a cross-check that this script's from-scratch EDM matches
  the project's own implementation.
"""

import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt  # no matplotlib.use("Agg") -- see
                                  # synthetic_edm_vs_montecarlo.py: this
                                  # displays (plt.show()), doesn't save
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "software"))
import Analysis_neu as an
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic_edm_crt_ogston as sedm
# hypopy_pore_analysis.py (sibling module in tests/throughput/) is the single
# canonical entry point into Analysis_neu.py's real pipeline -- see its
# module docstring. Analysis_neu itself (`an`) is still used directly here
# for extract_scale_info()/_cleanup_binary(), which are preprocessing steps,
# not the pore-size/EDM method itself.
import hypopy_pore_analysis as hpa

IMAGE_PATH = r"E:\PhD Data Analysis\SPT 2025 II\SEM Dis_images\20mg_50nm_350kx_011.tif"
THRESHOLD = 19900  # dark = pore, i.e. pore where raw pixel value <= THRESHOLD

MC_TRIES = 20000
RNG_SEED = 42


def load_raw_and_scale(path):
    with Image.open(path) as img:
        raw = np.array(img)
    dx_res, dy_res = an.extract_scale_info(path)
    if dx_res != dy_res:
        raise ValueError(f"X/Y scale mismatch: dx={dx_res}, dy={dy_res}")
    pw = 1.0 / dx_res  # um/px
    return raw, pw


def main():
    raw, pw = load_raw_and_scale(IMAGE_PATH)
    print(f"Bild: {IMAGE_PATH}")
    print(f"  Rohdaten: {raw.shape[1]}x{raw.shape[0]} px, dtype={raw.dtype}, "
          f"min={raw.min()}, max={raw.max()}")
    print(f"  Pixelgroesse: {pw:.6f} um/px  (Sichtfeld: {raw.shape[1]*pw:.3f} x {raw.shape[0]*pw:.3f} um)")

    raw_mask = (raw <= THRESHOLD).astype(np.uint8)
    porosity_raw = 100.0 * raw_mask.mean()
    print(f"  Threshold={THRESHOLD} (dunkel=Pore): roh-Porositaet={porosity_raw:.1f} %")

    mask_img = an._cleanup_binary(raw_mask)
    porosity_clean = 100.0 * mask_img.mean()
    print(f"  nach Closing+Opening+Kleinobjekt-Entfernung: Porositaet={porosity_clean:.1f} %")

    mask = mask_img > 0

    # --- Method 1: EDM -- plain factor-2 per-pixel local diameter (directly
    # comparable to CRT below); the mean-only correction_factor=6 is applied
    # separately, further down, to the AGGREGATE mean only (see module docstring) ---
    dist_px = distance_transform_edt(mask)
    edm_map = np.zeros(mask.shape)
    edm_map[mask] = dist_px[mask] * pw * 2.0
    edm_vals = edm_map[mask]
    edm_diam_corrected = edm_vals.mean() * (sedm.EDM_CORRECTION_FACTOR / 2.0) if edm_vals.size else 0.0
    edm_std_corrected = edm_vals.std() * (sedm.EDM_CORRECTION_FACTOR / 2.0) if edm_vals.size else 0.0

    # --- Method 2: Covering Radius Transform ---
    frames, _, _ = sedm.covering_radius_fill_sequence(mask_img)
    crt_map = frames[-1] * pw * 2.0 if frames else np.zeros(mask.shape)
    crt_vals = crt_map[mask]

    print(f"\n  EDM (local):  n={edm_vals.size:8d}  mean={edm_vals.mean():7.4f} um  "
          f"std={edm_vals.std():7.4f} um  max={edm_vals.max():7.4f} um  "
          f"| mean-corrected={edm_diam_corrected:7.4f} um")
    print(f"  CRT:  n={crt_vals.size:8d}  mean={crt_vals.mean():7.4f} um  "
          f"std={crt_vals.std():7.4f} um  max={crt_vals.max():7.4f} um")

    # --- Method 3: Ogston-weighted Monte-Carlo ---
    # Candidate radius range calibrated to what's actually observed here (the
    # synthetic script's default 0.5-50 um range is meaningless at this
    # image's sub-micron scale) -- from ~1 pixel up to a bit past the
    # largest EDM diameter actually seen, so the acceptance curve isn't
    # artificially truncated.
    mc_diam_min = pw
    mc_diam_max = edm_vals.max() * 1.05
    rng = np.random.default_rng(RNG_SEED)
    mc_mean_r, mc_std_r, mc_n, bin_centers, p_hat = sedm.montecarlo_ogston_weighted_radius_um(
        mask_img, pw, MC_TRIES, mc_diam_min, mc_diam_max, rng)

    print(f"  MC:   n_akzeptiert={mc_n:8d}/{MC_TRIES}  "
          f"(Kandidaten-Range {mc_diam_min:.4f}-{mc_diam_max:.4f} um)")

    # --- Method 4: Analysis_neu's real pipeline, on the SAME cleaned mask ---
    # (the 'dummy image' path skips file-loading/scale-extraction/opening --
    # opening is already done above -- and goes straight into the same
    # _compute_pore_stats() used everywhere else in this project).
    dx_res = 1.0 / pw
    an_result = hpa.analyze_binary(mask_img, dx_res)
    an_diam_um = an_result["pore_diameter_um"]
    an_std_um = an_result["pore_diameter_std_um"]

    print("\nMittlerer Porendurchmesser (reale SEM-Aufnahme):")
    print(f"  {'EDM':12s}: d = {edm_diam_corrected*1000:7.2f} +/- {edm_std_corrected*1000:6.2f} nm  "
          f"({edm_diam_corrected:.4f} +/- {edm_std_corrected:.4f} um)  (mean-corrected, x{sedm.EDM_CORRECTION_FACTOR/2:.0f})")
    print(f"  {'CRT':12s}: d = {crt_vals.mean()*1000:7.2f} +/- {crt_vals.std()*1000:6.2f} nm  "
          f"({crt_vals.mean():.4f} +/- {crt_vals.std():.4f} um)")
    print(f"  {'Monte-Carlo':12s}: d = {mc_mean_r*2*1000:7.2f} +/- {mc_std_r*2*1000:6.2f} nm  "
          f"({mc_mean_r*2:.4f} +/- {mc_std_r*2:.4f} um)  (Ogston-Gewichtung)")
    print(f"  {'Analysis_neu':12s}: d = {an_diam_um*1000:7.2f} +/- {an_std_um*1000:6.2f} nm  "
          f"({an_diam_um:.4f} +/- {an_std_um:.4f} um)  (correction_factor=6)")
    print("  Erwartungswert (Referenz): ca. 56 nm")
    sedm.check_edm_crt_max_identity(edm_vals, crt_vals)

    # --- Visualizations (shown, not saved) ---
    label = os.path.splitext(os.path.basename(IMAGE_PATH))[0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    axes[0].imshow(raw, cmap="gray")
    axes[0].set_title("Rohbild")
    axes[0].axis("off")
    axes[1].imshow(mask_img, cmap="gray")
    axes[1].set_title(f"Maske (Threshold={THRESHOLD}, bereinigt)")
    axes[1].axis("off")
    fig.suptitle(label)

    fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
    ax2.hist(edm_vals, bins=60, density=True, alpha=0.5, color="#2a78d6", label=f"EDM (n={edm_vals.size})")
    ax2.hist(crt_vals, bins=60, density=True, alpha=0.5, color="#1baf7a",
              label=f"Covering Radius Transform (n={crt_vals.size})")
    ax2.set_xlabel("Lokaler Porendurchmesser [µm]")
    ax2.set_ylabel("Dichte")
    ax2.set_title(f"{label}: EDM vs. CRT")
    ax2.legend()
    # characteristic point per method -- EDM uses the mean-corrected value
    # (edm_vals.mean() itself is the deliberately UNcorrected, CRT-comparable
    # local diameter, see module docstring), CRT uses its own mean directly
    # (no correction needed), Monte-Carlo uses the Ogston-corrected diameter,
    # not a raw accepted-sample mean (see
    # synthetic_edm_crt_ogston.plot_histogram's docstring for why)
    sedm.mark_characteristic_point(ax2, edm_diam_corrected, "#2a78d6", f"{edm_diam_corrected*1000:.0f} nm")
    sedm.mark_characteristic_point(ax2, crt_vals.mean(), "#1baf7a", f"{crt_vals.mean()*1000:.0f} nm")
    sedm.mark_characteristic_point(ax2, mc_mean_r * 2.0, "#eb6834", f"{mc_mean_r*2000:.0f} nm")

    sedm.plot_ogston_acceptance(label, bin_centers, p_hat)

    mc_vals_dummy, n_accepted, mc_coords = sedm.montecarlo_diameters_um(
        mask_img, pw, MC_TRIES, mc_diam_min, mc_diam_max, np.random.default_rng(RNG_SEED))
    # typical-pore-size reference circle on each panel, sized to THAT
    # panel's OWN method's characteristic diameter (not one shared value) --
    # EDM uses the mean-corrected value (edm_vals.mean() itself is the
    # uncorrected, CRT-comparable local diameter), CRT its own mean directly.
    sedm.plot_final_maps(label, mask_img, mask, edm_map, crt_map, mc_coords, mc_vals_dummy,
                         typical_diameters_um=(edm_diam_corrected, crt_vals.mean(), mc_mean_r * 2.0), pw=pw)

    plt.show()


if __name__ == "__main__":
    main()
