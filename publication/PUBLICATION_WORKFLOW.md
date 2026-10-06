# HyPoPy publication workflow

The publication extension preserves the original GUI and analysis entry points. Start `python software/UI2.py` and choose **Publication analysis**, or use the CLI below. No inferential statistics are run. Pores are nested within SEM images, images within samples, and samples within conditions; images from the same sample are not automatically independent.

## Existing architecture and integration

| Existing code | Responsibility | Change |
| --- | --- | --- |
| `software/UI2.py: AnalysisApp`, `ThresholdDialog` | File/folder selection, threshold previews, Tkinter result display | Adds a publication window with multiple images, per-image metadata/settings, boundary preview and batch export. Original actions remain available. |
| `software/Analysis_neu.py: threshold_range_mask`, `threshold_single_mask`, `_cleanup_binary` | Thresholding and optional 3×3 morphological cleanup | Reused directly by the new workflow. |
| `software/Analysis_neu.py: _compute_pore_stats` | EDT, peak-footprint knee selection, watershed, pixel-based statistics and sampling | Extracted the detector to a shared function. Legacy parameters retain old peak behavior; fixed omission of the final watershed label. |
| `software/Analysis_neu.py: analyze_binary_image`, `process_unthresholded_file` | Legacy plots and return dictionaries | Retained; final-label coloring fixed in both plotting paths. |
| `software/Analysis_neu.py: analyze`, `_save_figure` | Legacy dispatch and dated output folders | Added `publication` dispatch; new structured exports have their own module. |

New modules are in `software/hypopy_publication/`: `settings`, `calibration`, `segmentation`, `measurements`, `quality_control`, `statistics`, `plotting`, `export`, `workflow`, and `gui`. Quantitative calculations are independent of plotting. The shared EDT/watershed detector avoids a second implementation of HyPoPy's peak-selection heuristic.

## Run it

Use the existing environment, or install `requirements-publication.txt` into a Python 3.10+ environment with Tk support. The implementation was tested with the repository's Python 3.12 environment; every output records exact installed versions and source hashes.

```powershell
.\.venv\Scripts\python.exe software\UI2.py
.\.venv\Scripts\python.exe software\publication_analysis.py --manifest publication/example_manifest.json --output <results-folder>
.\.venv\Scripts\python.exe software\publication_analysis.py --reproduce <results-folder>\analysis_settings.json --output <replay-results-folder>
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The example threshold is **provisional**: 0–13435 in the TIFF's native 16-bit intensity units, where 13435 is its 30th percentile. It demonstrates execution and requires scientific validation of the overlay. `Example` is an unassigned demonstration condition, not inferred experimental metadata. Sample ID is unknown. The original image has no visible annotation strip; no crop is applied. No threshold is automatically optimized to produce a desired result.

In the GUI:

1. Add one or several images. A selected existing file/folder can prepopulate the list.
2. Set condition and optional sample ID for each image. Reuse a sample ID for images from the same physical sample, within its condition. IDs are not inferred from filenames.
3. Review thresholds and calibration. Blank X/Y calibration fields read specimen metadata; manual calibration requires both dimensions. Defaults select dark intensities up to the 30th percentile, minimum 9 pixels, border exclusion, and no smoothing or morphological cleanup.
4. Preview the exact segmentation. Cyan boundaries are retained pores; orange boundaries are excluded objects. Inspect raw pore IDs after export if manual exclusions are needed.
5. Optionally specify a representative image, crop bottom rows, use a fixed peak footprint, or enable threshold sensitivity. Edited settings are saved when switching images.
6. Analyze/export all images into a new dated folder. Manifests can be saved/loaded to reuse per-image settings.

The CLI accepts a list of `{path, condition, sample, settings}` entries or an object with an `images` list. Relative input paths resolve against the manifest location. An existing nonempty output folder is rejected, avoiding stale figures and accidental overwrites. An interrupted or failed export retains an explicitly named `.incomplete-*` folder for diagnosis.

Programmatic use:

```python
from hypopy_publication.workflow import run_batch

result = run_batch([
    {"path": "image1.tif", "condition": "20 mg", "sample": "S1",
     "settings": {"threshold_min": 0, "threshold_max": 13435}},
    {"path": "image2.tif", "condition": "20 mg", "sample": "S1",
     "settings": {"threshold_min": 0, "threshold_max": 14000}},
], output="HyPoPy_Results")
```

`Analysis_neu.analyze({"methods": {"mode": "publication"}, "images": entries, "output": folder}, plot=True)` is also supported. `--no-figures` exports tables, masks and provenance without rendering figures.

## Measurement definitions and units

- **Detected pore**: one watershed region, prior to object-level QC. Segmentation uses the same foreground mask for EDT, peaks and watershed. Each foreground connected component gets a seed, including border components. Outside the analyzed crop is background for EDT.
- **Equivalent diameter**: `2 * sqrt(area / pi)`, based on raster area. Exported in pixels and nm; areas in px² and µm². Its median is the main size statistic.
- **Maximum-inscribed diameter**: twice the maximum EDT **within each watershed object**. In a 2D image this is a disk/circle, not a measured 3D sphere. The EDT measures distances to background pixel centres, so small objects have discretization error.
- **Legacy mask maximum**: twice the maximum whole-mask EDT inside each watershed region, retained as `mask_max_edt_diameter_nm`. A circle in this definition can cross an artificial watershed boundary. It is therefore distinguished from the within-object maximum.
- **Legacy EDT estimate**: `6 * mean(EDT)` is retained and explicitly labelled, both as a per-object descriptor and a separate whole-mask pixel-weighted summary. It is not equated with equivalent diameter or independent pore replicates.
- **Circularity**: `4*pi*A/P²`. Perimeter uses four-direction Crofton for square pixels and scaled marching-squares contours for rectangular pixels. Pixel-scale shapes can exceed circularity 1; these values are flagged, not clipped.
- **Aspect ratio**: maximum Feret distance divided by minimum convex-hull caliper width, measured from the 0.5-level marching-squares boundary. It is not substituted with an ellipse axis ratio. Raster size affects the result, including departures from 1 for small disks.
- Solidity and physical-coordinate eccentricity are also exported. Optional shape columns are detected dynamically by known descriptor names or the `shape_` prefix.
- Calibration supports FEI pixel dimensions, OME physical sizes/units and ImageJ resolution with explicit spatial units. FEI has priority in FEI TIFFs. Generic TIFF inch/cm/DPI tags are not interpreted as specimen calibration. Unknown calibration leaves physical quantities blank; pixel measurements and QC remain available. Rectangular pixels are supported through axis-specific sampling.

Implementation references: [SciPy EDT and sampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html) and [scikit-image measurement definitions](https://scikit-image.org/docs/stable/api/skimage.measure.html). Feret minimum is implemented from convex-hull edge normals because `regionprops` supplies only maximum Feret diameter.

## Threshold semantics and reproducibility

The current GUI's old `low/high` values are **two candidate single thresholds**, not an intensity range; its primary mask uses their midpoint. New settings make this distinction explicit:

- `range` (default): `threshold_min <= intensity <= threshold_max`; polarity is irrelevant.
- `midpoint`: dark pores have intensity ≤ midpoint, bright pores ≥ midpoint, matching the old threshold convention.
- `binary`: nonzero foreground in a one-/two-value input. No smoothing is allowed. For black pores, invert the binary image before using this mode or use range mode.

All thresholds use native grayscale intensity units. RGB is converted by the recorded luminance formula; no hidden 8-bit normalization occurs. Optional Gaussian smoothing precedes thresholding. Optional legacy close/open cleanup runs after thresholding and before object detection; counts of connected components and added/removed pixels are recorded. The default disables cleanup so small detected pores remain auditable in the raw table.

Settings JSON records exact thresholds, calibration, crop, smoothing, cleanup, area limits, border rule, manual exclusions, resolved peak footprint, source image SHA256, software versions, source hashes, UTC date and statistical definitions. Replay verifies source hashes and uses resolved calibration/footprints. Relocated files can be accommodated by editing only `Image_path` in the JSON; their content hash must still match. Identical numerical replay requires the recorded software versions and code. The manifest records source hashes but does not package an entire executable environment.

Threshold sensitivity scales both selected bounds by `1 + percent/100` without clipping. Thus a bound of zero stays zero. It recomputes count, density, size, shape and QC; 0% uses the exact primary result. Calibration, preprocessing and the primary resolved peak footprint remain fixed. Output records actual tested thresholds and valid counts. Variants are not replicates and never replace the primary analysis. Manual pore IDs do not survive changed segmentations: manual exclusions apply only at 0%, and a comparability warning is exported when they exist. Binary input does not support threshold sensitivity.

## Hierarchical statistics

The raw CSV includes **every detected object**, even excluded objects, with `retained`, `exclusion_reason`, `QC_flags`, identity and measurements. Summaries use only retained objects. Missing/nonfinite descriptors are omitted only from the relevant descriptor's statistics; every metric has its own finite-value `n` column. Undefined values export as blank, including SD for fewer than two observations and sizes for empty images. SD always uses `ddof=1`.

Each image records total detected, excluded, retained, density, calibration and analyzed dimensions. Density uses retained pores divided by the full analyzed crop area. Summary columns include median, mean, SD, Q25/Q75/IQR, minimum and maximum for available sizes and shapes. Exclusion reason counts can overlap; `N_excluded` counts unique objects and `N_detected = N_excluded + N_pores`.

Condition summaries describe **image-level medians/densities with equal image weights**, not thousands of pooled pores. They report `N_pores`, `n_images`, known `n_samples`, and `n_images_without_sample`. Sample summaries first aggregate images within each known sample. Additional condition columns aggregate those sample means with equal sample weights. Unknown sample IDs are not fabricated into independent samples, and partial metadata is explicitly counted. Report independent samples only when the experiment establishes independence of those sample IDs.

Quality flags include empty masks, missing calibration, border objects, undersized objects, very large watershed objects or connected foreground regions, nonfinite shape descriptors and count anomalies. Defaults flag <5 or >10000 retained pores; conditions with ≥4 images also use a 1.5-IQR count warning. Flags do not delete images. Very large regions are warnings unless an explicit maximum-area exclusion is set. No automatic inferential tests or mixed-effects models are fitted.

## Outputs and figure interpretation

`Raw_Data/HyPoPy_Pore_Data.csv`; image, sample and condition CSVs in `Summary/`; masks and uint32 labels in `Segmentation/`; figure sets in `Figures/`; sensitivity CSV/figures in `Threshold_Sensitivity/`; plus `analysis_settings.json`, `Data_Dictionary.json`, and `Figure_Captions.txt`.

Every scientific figure has PDF, SVG and 600-dpi PNG. Segmentation overlays are generated for every image; representative images also receive four-panel validation figures. Automatic representatives minimize distance to the condition median of image-level equivalent-diameter medians, preferring calibrated images; manual choices override this within a condition. Stable image IDs resolve ties. Empty images are not automatically selected. Missing calibration never produces an invented scale bar.

Density, median diameter and morphology comparisons show one point per SEM image, plus median and IQR across image values. Replication labels distinguish pores, images and known samples. Calibrated and pixel-space diameter figures are separate. Pooled histograms have shared bins and per-condition probability-density normalization; ECDFs avoid binning. Distribution plots and morphology maps are explicitly **descriptive pore-level** views. They weight pores equally, so pore-rich/larger images contribute more; use the image/sample summaries for experimental variability. Fonts use Open Sans when available, otherwise DejaVu Sans. Scatter layers may be rasterized inside otherwise vector figures to bound file size.

## Scientific concerns found in the legacy implementation

1. Missing calibration falls back to 1 pixel = 1 µm; generic resolution tags can also be treated as pixels/µm without reading their units. The new workflow rejects that fallback. Existing legacy commands retain their historic behavior for compatibility and should not supply publication units without independent calibration checks.
2. `6 * mean(EDT)` is geometry dependent and pixel weighted, not a general pore-diameter estimator. It must not be presented as equivalent diameter or 3D sphere size. The new exports identify it explicitly and use actual object measurements as primary outputs.
3. Random groups of 100 pore pixels are repeatedly averaged in the legacy sampling plot. This is not a pore-size distribution or experimental replication. The new histogram and ECDF use individual retained pores and label nesting.
4. The legacy unthresholded result averages two threshold estimates and reports their spread. That spread is threshold sensitivity, not between-image/sample variability. The new workflow analyzes one chosen mask and reports sensitivity separately.
5. The legacy watershed uses an original mask alongside an EDT from a cleaned mask, can leave components without markers, and suppresses border peaks. Publication mode uses a consistent mask and coverage repair. Counts may therefore differ, even with similar thresholds.
6. Legacy maximum-diameter and color-map loops omitted the highest watershed label. All three affected loops are fixed. Other legacy calculations and entry points remain available.
7. The automatic knee-selected footprint is a heuristic in pixels and can vary across images or magnifications. Fix the footprint for controlled studies where appropriate; all resolved values are recorded. Threshold sensitivity alone does not test segmentation-footprint robustness.
8. Excluding all border objects biases count density downwards and can alter size distributions. This configurable policy is explicit, but it is not an unbiased stereological counting frame. Pore density refers to retained segmented objects in the analyzed 2D field.
9. Two-dimensional SEM morphology does not directly establish three-dimensional pore connectivity, pore volume, or hydrated structure. Threshold, preparation and segmentation validity still require experimental judgment.

## Validation performed

Seventeen automated tests cover analytic/synthetic size invariants, anisotropic calibration, FEI-independent OME and display-DPI handling, border/noise exclusion accounting, empty masks, invalid settings, marker coverage, dynamic and nonfinite shape descriptors, sample/image weighting, representative overrides, unchanged primary results during sensitivity, hash-verified replay, duplicate-image rejection, mixed-calibration multi-condition export and all three figure formats. PNG resolution is checked to be at least 300 dpi.

Additional hidden Tkinter checks exercised initial image loading, condition/sample persistence, asynchronous analysis, queue delivery, segmentation-canvas rendering and busy-state restoration. A comparison against the original Git version confirmed unchanged legacy watershed labels, pixel diameters, summary values and seeded random sampling, with the formerly omitted final pore restored.

The supplied FEI TIFF completed the full export including five threshold variants, and the overlays and scientific plots were visually reviewed. At the provisional 0–13435 threshold, 9,135 objects were detected, 7,921 uniquely excluded, and 1,214 retained (one image, sample count unknown). Counts by exclusion reason overlap. The overlay reveals substantial splitting of some apparent pores at the automatic 10-pixel footprint. These values demonstrate the pipeline and **do not validate the biological pore definition or threshold/footprint choices**. Between-sample variability cannot be estimated from this one-image demonstration.
