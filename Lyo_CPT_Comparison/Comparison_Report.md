# Lyo–CPT SEM comparison

## Scope and selection

The input contains 80 image files (74 TIFF, 6 PNG). The comparison retains the shared nominal 20mg_50nm designation: three lyo bulk overviews, two lyo injection overviews, and two CPT overviews. TIFFs with valid instrument calibration and a readable overview field were selected after contact-sheet inspection. The lyo overview images have 27 nm/px sampling and a 41.44 µm field; CPT overview images have 13.5 nm/px sampling and a 20.72 µm field. The factor of two in linear sampling is retained in the interpretation. See `Selected_Images.csv` for exact filenames, calibration, native-image hashes, Otsu thresholds, crops, pixel sizes and FOVs.

The other 73 images and derivatives are listed, with a reason, in `Image_Selection_Audit.csv`. Different particle/loading labels, unidentified CPT files, screenshot/cutout PNGs, and matched-material images at detail magnifications outside the primary overview stratum were excluded from the quantitative subset. Their filenames, thumbnails and metadata remain in `Image_Inventory.csv` and `Review/`; these exclusions mean ‘not used for this comparison’, not necessarily ‘bad quality’.

## Method

The 7 images are analyzed separately with their FEI pixel calibration. The bottom acquisition strip is cropped per image. A native-intensity Otsu threshold is applied after a Gaussian filter of 0.027 µm. Both comparison groups use an equivalent-diameter cutoff of 0.135 µm, corresponding to a 25 px² minimum for the 27 nm/px lyo images and approximately 100 px² for the 13.5 nm/px CPT images. EDT peak suppression is held at approximately 0.405 µm. All settings, exclusions, individual pores, image summaries and threshold variants are exported.

## Image-level results

           Condition  n_images n_samples  N_pores  N_detected  mean_image_pore_density_per_um2  sd_image_pore_density_per_um2  mean_image_median_diameter_um  sd_image_median_diameter_um  median_image_median_diameter_um                                                                        images_and_samples_note
     CPT (20mg_50nm)         2   unknown     1756        5141                         3.225122                       0.961033                       0.290515                     0.055829                         0.290515 SD is across SEM images; images have unknown sample identity and are not verified independent.
Lyo bulk (20mg_50nm)         3   unknown     1822        4369                         0.530491                       0.178053                       0.371089                     0.046822                         0.386275 SD is across SEM images; images have unknown sample identity and are not verified independent.
 Lyo inj (20mg_50nm)         2   unknown     1085        1943                         0.473860                       0.021617                       0.404040                     0.087178                         0.404040 SD is across SEM images; images have unknown sample identity and are not verified independent.

Each point in the comparison figures represents one SEM image. `N_pores` counts pore objects nested within images. Sample IDs were not present, so the number of independent samples is unknown. Pore counts are not treated as experimental replicates, and no inferential test is performed.

## Visual comparison and limits

The selected lyo overview fields show coarser, heterogeneous sheet/fibre structure with broad dark openings and local particle-rich regions. The two CPT overviews show a finer, denser, more uniformly entangled mesh. Lyo bulk and injection fields share similar nominal acquisition settings, while the selected CPT FOV is roughly half as wide and the pixels are roughly twice as fine. A 0.135 µm common feature cutoff and calibrated areas make the image summaries more comparable, but preparation, contrast and surface relief remain confounders. The grouped description is descriptive and does not establish a causal treatment effect.

The overlays are the acceptance check: reject a selected field if its cyan pore boundaries follow the SEM texture rather than visible voids. Otsu is a reproducible starting threshold, not a guarantee that SEM contrast separates true pores from fibres or charging. Sensitivity exports show whether this segmentation changes under ±5% and ±10% threshold variations. The Lyo and CPT image groups have unknown, potentially shared samples; report `n_images` separately from unknown `n_samples`.

## Outputs

See `Raw_Data/HyPoPy_Pore_Data.csv`, `Summary/HyPoPy_Image_Summary.csv`, `Summary/HyPoPy_Condition_Summary.csv`, `Segmentation/`, `Figures/`, `Threshold_Sensitivity/`, `analysis_settings.json`, `Data_Dictionary.json` and `Figure_Captions.txt`.
