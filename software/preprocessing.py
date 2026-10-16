"""Optional image preprocessing before thresholding (stored per image with the thresholds).

Order (ORDER):
  1. Gaussian blur (Weichzeichner), sigma in pixels.
  2. Unsharp mask (Schärfen): image + amount * (image - Gaussian(image, SHARPEN_RADIUS_PX)).
  3. Rolling-ball background subtraction, light background: the bright
     background is levelled to a uniform white, so pores (dark) keep their
     depth relative to the local background. Implemented like ImageJ's
     "Subtract Background ... light background": invert, subtract the
     rolling-ball background, invert back. For large radii the image is
     shrunk before the ball is rolled (as ImageJ does) and the background is
     interpolated back to full size.
  4. Contrast filter: CLAHE (contrast-limited adaptive histogram equalisation,
     skimage.exposure.equalize_adapthist) with clip limit contrast_clip; the
     result is mapped back to the image's intensity range. Local contrast is
     raised, so faint fibre edges separate equally in dark and bright regions
     (a global, monotonic contrast stretch would not change any threshold mask).
     Added later as the last step; older entries have it off and stay valid.
Entries stored with an earlier order (rolling ball first, before 2026-10-08
19:45) are recognised by the missing/old ORDER value and must be re-checked.

All parameters 0 = step off; with all steps off the image is returned unchanged,
so thresholds set without preprocessing remain valid. Intensities stay in the
units of the original image (thresholds are set on the processed image).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.restoration import rolling_ball
from skimage.transform import resize

SHARPEN_RADIUS_PX = 2.0
ORDER = "Weichzeichner>Schaerfen>RollingBall"
DEFAULTS = {"rolling_ball_px": 0.0, "blur_sigma_px": 0.0, "sharpen_amount": 0.0, "contrast_clip": 0.0}


def params_from(entry):
    """Preprocessing parameters of a stored entry/row; missing values mean 'off'."""
    out = {}
    for key, default in DEFAULTS.items():
        try:
            value = float(entry.get(key, default)) if hasattr(entry, "get") else float(getattr(entry, key, default))
        except (TypeError, ValueError):
            value = default
        out[key] = 0.0 if value != value else value  # NaN -> off
    return out


def is_active(params):
    return any(params.get(k, 0) for k in DEFAULTS)


def background_light(image, radius):
    """Rolling-ball background of a light-background image (same shape, same units)."""
    image = np.asarray(image, dtype=np.float64)
    top = image.max()
    inverted = top - image
    shrink = max(1, int(radius // 10))  # ImageJ-like shrinking for speed
    if shrink > 1:
        small = inverted[::shrink, ::shrink]
        bg_small = rolling_ball(small, radius=radius / shrink)
        bg = resize(bg_small, image.shape, order=1, preserve_range=True, anti_aliasing=False)
        bg = np.minimum(bg, inverted)  # background never above the image (as rolling_ball)
    else:
        bg = rolling_ball(inverted, radius=radius)
    return top - bg


def apply(image, rolling_ball_px=0.0, blur_sigma_px=0.0, sharpen_amount=0.0, contrast_clip=0.0):
    """Preprocessed image as float32 (unchanged values if all steps are off)."""
    out = np.asarray(image, dtype=np.float64)
    if not (rolling_ball_px or blur_sigma_px or sharpen_amount or contrast_clip):
        return out.astype(np.float32)
    if blur_sigma_px:
        out = ndi.gaussian_filter(out, blur_sigma_px)
    if sharpen_amount:
        out = out + sharpen_amount * (out - ndi.gaussian_filter(out, SHARPEN_RADIUS_PX))
    if rolling_ball_px:
        # light background: corrected = image + (white - local background) -> background becomes white
        top = out.max()
        out = out + (top - background_light(out, rolling_ball_px))
        out = np.minimum(out, top)
    if contrast_clip:
        lo, hi = out.min(), out.max()
        if hi > lo:
            norm = (out - lo) / (hi - lo)
            out = equalize_adapthist(norm, clip_limit=contrast_clip) * (hi - lo) + lo
    return out.astype(np.float32)


def needs_review(entry):
    """Stored with active preprocessing but in an earlier processing order."""
    order = entry.get("vv_reihenfolge") if hasattr(entry, "get") else None
    return is_active(params_from(entry)) and order != ORDER
