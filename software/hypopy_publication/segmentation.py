"""HyPoPy's EDT-peak/watershed method, shared with its legacy analysis."""

import warnings
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label
from skimage.segmentation import watershed
from kneed import KneeLocator


def edt_watershed(mask, distance=None, footprint=None, *, ensure_coverage=True,
                  exclude_border=False):
    """Return labels and resolved peak footprint; never silently lose a component.

    Automatic peak suppression retains HyPoPy's knee heuristic. Fixed footprints
    are preferable for controlled comparisons and can be specified explicitly.
    Legacy callers disable coverage repair and retain their old peak behavior.
    """
    mask = np.asarray(mask, dtype=bool)
    if distance is None:
        distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), int(footprint or 87)
    candidates = np.concatenate((np.arange(3, 10), np.arange(2, 10) ** 2 + 6))

    def peaks(size):
        return peak_local_max(distance, footprint=np.ones((int(size), int(size))),
                              labels=mask.astype(np.uint8), exclude_border=exclude_border)

    if footprint is None:
        counts = [len(peaks(size)) for size in candidates]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="kneed")
            knee = KneeLocator(candidates, counts, curve="convex", direction="decreasing").elbow
        footprint = int(knee if knee is not None else candidates[-1])
    coords = peaks(footprint)
    seeds = np.zeros(mask.shape, dtype=bool)
    seeds[tuple(coords.T)] = True
    if ensure_coverage:
        components = label(mask, connectivity=1)
        seeded = set(np.unique(components[seeds]))
        for component_id, slices in enumerate(ndi.find_objects(components), 1):
            if slices is None or component_id in seeded:
                continue
            local = np.where(components[slices] == component_id, distance[slices], -1)
            pos = np.unravel_index(np.argmax(local), local.shape)
            seeds[tuple(s.start + p for s, p in zip(slices, pos))] = True
    markers, _ = ndi.label(seeds)
    return watershed(-distance, markers, mask=mask), int(footprint)


def segment(image, settings, pixel_size=None):
    """Threshold in native intensity units; optionally use legacy midpoint mode.

    range: min <= intensity <= max (polarity is irrelevant).
    midpoint: <= midpoint for dark pores, >= midpoint for bright pores.
    binary: nonzero foreground, exactly one or two distinct input values.
    """
    from Analysis_neu import threshold_range_mask, threshold_single_mask, _cleanup_binary

    work = np.asarray(image, dtype=float)
    if settings.gaussian_sigma_px:
        work = ndi.gaussian_filter(work, settings.gaussian_sigma_px)
    if settings.threshold_mode == "binary":
        if settings.gaussian_sigma_px or np.unique(image).size > 2:
            raise ValueError("Binary mode requires an unsmoothed binary image")
        threshold_mask = work > 0
    elif settings.threshold_mode == "range":
        threshold_mask = threshold_range_mask(work, settings.threshold_min,
                                              settings.threshold_max).astype(bool)
    else:
        threshold_mask = threshold_single_mask(
            work, (settings.threshold_min + settings.threshold_max) / 2,
            settings.pores_bright).astype(bool)
    pore_mask = (_cleanup_binary(threshold_mask.astype(np.uint8)).astype(bool)
                 if settings.cleanup else threshold_mask.copy())
    sampling = (pixel_size[1], pixel_size[0]) if pixel_size else (1.0, 1.0)
    distance = ndi.distance_transform_edt(np.pad(pore_mask, 1), sampling=sampling)[1:-1, 1:-1]
    labels, footprint = edt_watershed(pore_mask, distance, settings.peak_footprint_px)
    return threshold_mask, pore_mask, distance, labels, footprint
