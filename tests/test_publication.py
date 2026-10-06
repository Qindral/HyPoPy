"""Synthetic scientific invariants and end-to-end publication regression tests."""

from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.draw import disk
from tifffile import imwrite

SOFTWARE_DIR = Path(__file__).resolve().parents[1] / "software"
if str(SOFTWARE_DIR) not in sys.path:
    sys.path.insert(0, str(SOFTWARE_DIR))

from hypopy_publication.settings import AnalysisSettings
from hypopy_publication.segmentation import edt_watershed
from hypopy_publication.measurements import measure_pores
from hypopy_publication.quality_control import apply_qc
from hypopy_publication.statistics import describe, hierarchical_summaries, image_statistics, select_representatives
from hypopy_publication.calibration import read_calibration
from hypopy_publication.workflow import analyze_image, run_batch, reproduce, threshold_sensitivity


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.mask = np.zeros((100, 120), dtype=np.uint8)
        for center, radius in [((25, 25), 10), ((65, 75), 15)]:
            rr, cc = disk(center, radius, shape=self.mask.shape)
            self.mask[rr, cc] = 1
        self.path = self.root / "sem.example.png"
        Image.fromarray(self.mask * 255).save(self.path)
        self.settings = AnalysisSettings(threshold_min=100, threshold_max=255, min_area_px=1,
                                         pixel_size_x_um=0.01, pixel_size_y_um=0.01, peak_footprint_px=9)

    def tearDown(self):
        self.temp.cleanup()

    def test_equivalent_diameter_area_density_and_inscribed_disk(self):
        result = analyze_image(self.path, self.settings)
        self.assertEqual(result.summary["N_pores"], 2)
        self.assertAlmostEqual(result.summary["analyzed_area_um2"], 1.2)
        self.assertAlmostEqual(result.summary["pore_density_um2"], 2 / 1.2)
        p = result.pores.iloc[0]
        self.assertAlmostEqual(p.equivalent_diameter_nm, 2000 * np.sqrt(p.area_um2 / np.pi))
        self.assertAlmostEqual(p.max_inscribed_diameter_nm, 200, places=8)
        # Caliper extrema on a 20-pixel raster disk differ by up to ~2 pixels.
        self.assertLess(abs(p.aspect_ratio - 1), 0.1)
        self.assertLess(abs(p.circularity - 1), 0.1)

    def test_anisotropic_area_feret_and_edt(self):
        result = analyze_image(self.path, replace(self.settings, pixel_size_y_um=0.02))
        self.assertAlmostEqual(result.summary["analyzed_area_um2"], 2.4)
        self.assertTrue((result.pores.aspect_ratio > 1.8).all())
        self.assertTrue((result.pores.aspect_ratio < 2.2).all())
        self.assertTrue(np.isfinite(result.pores.circularity).all())

    def test_qc_exclusions_are_preserved_and_counts_reconcile(self):
        mask = self.mask.copy()
        mask[0:6, 100:108] = 1
        mask[90, 100] = 1
        Image.fromarray(mask * 255).save(self.path)
        result = analyze_image(self.path, replace(self.settings, min_area_px=3))
        self.assertEqual(len(result.pores), 4)
        self.assertEqual(result.summary["N_pores"], 2)
        self.assertEqual(result.summary["N_excluded"], 2)
        self.assertEqual(result.summary["N_excluded_border"], 1)
        self.assertEqual(result.summary["N_excluded_below_min_area"], 1)
        self.assertEqual(result.summary["N_detected"], result.summary["N_pores"] + result.summary["N_excluded"])

    def test_empty_and_single_pore_statistics_are_not_zero_filled(self):
        result = analyze_image(self.path, replace(self.settings, threshold_min=256, threshold_max=300))
        self.assertEqual(result.summary["N_pores"], 0)
        self.assertEqual(result.summary["pore_density_um2"], 0)
        self.assertTrue(np.isnan(result.summary["median_equivalent_diameter_nm"]))
        self.assertTrue(np.isnan(describe([5])["sd"]))

    def test_missing_calibration_and_display_dpi(self):
        path = self.root / "dpi.tif"
        imwrite(path, self.mask * 255, resolution=(192, 192), resolutionunit="INCH")
        self.assertEqual(read_calibration(path), (None, "missing"))
        result = analyze_image(path, replace(self.settings, pixel_size_x_um=None, pixel_size_y_um=None))
        self.assertTrue(np.isnan(result.summary["pore_density_um2"]))
        self.assertTrue(np.isnan(result.summary["median_equivalent_diameter_nm"]))
        self.assertTrue(np.isfinite(result.summary["median_equivalent_diameter_px"]))

    def test_ome_calibration(self):
        path = self.root / "ome.ome.tif"
        imwrite(path, self.mask, ome=True, metadata={"axes": "YX", "PhysicalSizeX": 2,
                "PhysicalSizeY": 3, "PhysicalSizeXUnit": "nm", "PhysicalSizeYUnit": "nm"})
        size, source = read_calibration(path)
        self.assertEqual(size, (0.002, 0.003))
        self.assertIn("OME", source)

    def test_threshold_semantics_and_crop(self):
        image = np.tile(np.array([0, 50, 100, 150, 200], dtype=np.uint8), (20, 1))
        Image.fromarray(image).save(self.path)
        s = replace(self.settings, threshold_min=50, threshold_max=150, crop_bottom_px=2, exclude_border=False)
        result = analyze_image(self.path, s)
        self.assertEqual(result.threshold_mask.sum(), 54)
        self.assertEqual(result.summary["height_px"], 18)
        self.assertEqual(result.summary["original_height_px"], 20)
        midpoint = analyze_image(self.path, replace(s, threshold_mode="midpoint"))
        np.testing.assert_array_equal(midpoint.threshold_mask, image[:-2] <= 100)

    def test_marker_coverage_including_full_foreground(self):
        mask = np.ones((10, 10), dtype=bool)
        labels, _ = edt_watershed(mask, footprint=9)
        self.assertTrue((labels > 0).all())
        mask = np.eye(8, dtype=bool)
        labels, _ = edt_watershed(mask, footprint=87)
        np.testing.assert_array_equal(labels > 0, mask)

    def test_hierarchy_is_image_weighted_and_sample_means_equal_weighted(self):
        images = pd.DataFrame({"Condition": ["A"] * 3, "Sample": ["s1", "s1", "s2"],
                               "N_pores": [1, 1000, 1], "N_detected": [1, 1000, 1],
                               "pore_density_um2": [1., 3., 8.], "median_equivalent_diameter_nm": [10., 20., 90.]})
        samples, conditions = hierarchical_summaries(images)
        c = conditions.iloc[0]
        self.assertEqual(c.n_images, 3)
        self.assertEqual(c.n_samples, 2)
        self.assertEqual(c.N_pores, 1002)
        self.assertAlmostEqual(c.mean_image_median_equivalent_diameter_nm, 40)
        self.assertAlmostEqual(c.mean_sample_mean_image_median_equivalent_diameter_nm, 52.5)
        self.assertAlmostEqual(c.sd_image_median_equivalent_diameter_nm, np.std([10, 20, 90], ddof=1))

    def test_partial_sample_ids_and_representative_override(self):
        images = pd.DataFrame({"Condition": ["A"] * 3, "Sample": ["s1", None, "s2"], "N_pores": [1] * 3,
                               "N_detected": [1] * 3, "Image_ID": ["a", "b", "c"],
                               "median_equivalent_diameter_nm": [10., 20., 100.],
                               "median_equivalent_diameter_px": [1., 2., 10.]})
        _, conditions = hierarchical_summaries(images)
        self.assertEqual(conditions.iloc[0].n_images_without_sample, 1)
        auto = select_representatives(images)
        self.assertEqual(auto.loc[auto.Representative_image, "Image_ID"].tolist(), ["b"])
        manual = select_representatives(images, ["c"])
        self.assertEqual(manual.loc[manual.Representative_image, "Image_ID"].tolist(), ["c"])

    def test_nonfinite_shape_is_flagged_without_losing_pore(self):
        result = analyze_image(self.path, self.settings)
        pores = result.pores.copy()
        pores.loc[0, "circularity"] = np.inf
        pores["shape_custom"] = [2.0, np.nan]
        pores = apply_qc(pores, self.settings, self.mask.size)
        summary = image_statistics(pores, result.summary)
        self.assertEqual(summary["N_pores"], 2)
        self.assertEqual(summary["n_circularity"], 1)
        self.assertEqual(summary["n_shape_custom"], 1)
        self.assertIn("nonfinite_circularity", pores.QC_flags.iloc[0])

    def test_sensitivity_leaves_primary_unchanged(self):
        result = analyze_image(self.path, replace(self.settings, sensitivity_percent=[-5, 5]))
        before = result.settings.to_dict()
        table = threshold_sensitivity(result)
        self.assertEqual(result.settings.to_dict(), before)
        primary = table[table.threshold_variation_percent == 0].iloc[0]
        self.assertEqual(primary.N_pores, result.summary["N_pores"])
        self.assertEqual(len(table), 3)
        self.assertEqual(table.resolved_peak_footprint_px.nunique(), 1)

    def test_roundtrip_tables_masks_manifest_hash_verification(self):
        output = self.root / "results"
        entries = [{"path": str(self.path), "condition": "A", "sample": "s1", "settings": self.settings.to_dict()}]
        batch = run_batch(entries, output, figures=False)
        self.assertEqual(len(pd.read_csv(output / "Raw_Data/HyPoPy_Pore_Data.csv")), 2)
        replay = reproduce(output / "analysis_settings.json", self.root / "replay", figures=False)
        for col in ("N_pores", "median_equivalent_diameter_nm", "median_circularity"):
            np.testing.assert_allclose(batch["images"][col], replay["images"][col])
        self.assertTrue(list((output / "Segmentation").glob("*_labels.tif")))
        with self.assertRaises(ValueError):
            run_batch(entries, output, figures=False)
        Image.fromarray(np.zeros_like(self.mask)).save(self.path)
        with self.assertRaisesRegex(ValueError, "Input image changed"):
            reproduce(output / "analysis_settings.json", self.root / "invalid", figures=False)

    def test_all_empty_export_with_figures(self):
        output = self.root / "empty"
        settings = replace(self.settings, threshold_min=256, threshold_max=300)
        run_batch([{"path": str(self.path), "settings": settings.to_dict()}], output, figures=True)
        self.assertTrue((output / "Figures/Pore_Density.svg").exists())
        self.assertTrue(list((output / "Segmentation").glob("sem.example_*_overlay.png")))

    def test_multiple_conditions_samples_and_missing_calibration_export(self):
        entries = []
        for i, (condition, sample) in enumerate([("A", "s1"), ("A", "s1"), ("B", None)]):
            path = self.root / f"batch_{i}.png"
            Image.fromarray(self.mask * 255).save(path)
            settings = self.settings if condition == "A" else replace(self.settings, pixel_size_x_um=None, pixel_size_y_um=None)
            entries.append({"path": str(path), "condition": condition, "sample": sample, "settings": settings.to_dict()})
        output = self.root / "multiple"
        result = run_batch(entries, output, figures=True)
        conditions = result["conditions"].set_index("Condition")
        self.assertEqual(conditions.loc["A", "n_images"], 2)
        self.assertEqual(conditions.loc["A", "n_samples"], 1)
        self.assertEqual(conditions.loc["A", "N_pores"], 4)
        self.assertEqual(conditions.loc["B", "n_image_pore_density_um2"], 0)
        self.assertTrue(np.isnan(conditions.loc["B", "n_samples"]))
        self.assertEqual(len(result["pores"]), 6)
        for stem in ("Pore_Density", "Pore_Size_Image_Level", "Pore_Size_Distribution", "Pore_Size_ECDF",
                     "Pore_Shape", "Pore_Morphology_Map", "Pore_Size_Distribution_Pixels"):
            for extension in ("pdf", "svg", "png"):
                self.assertTrue((output / "Figures" / f"{stem}.{extension}").exists())
        with Image.open(output / "Figures/Pore_Density.png") as png:
            self.assertGreaterEqual(png.info["dpi"][0], 300)

    def test_duplicate_images_and_invalid_settings_rejected(self):
        entry = {"path": str(self.path)}
        with self.assertRaises(ValueError):
            run_batch([entry, entry], self.root / "duplicate", figures=False)
        for settings in (replace(self.settings, threshold_min=300), replace(self.settings, pixel_size_x_um=-1),
                         replace(self.settings, min_area_px=1.5), replace(self.settings, sensitivity_percent=[-100])):
            with self.assertRaises(ValueError):
                settings.validate()

    def test_legacy_includes_last_watershed_pore(self):
        from Analysis_neu import _compute_pore_stats
        result = _compute_pore_stats(self.mask, self.mask, 100)
        self.assertEqual(len(result["labels_max_ws"]), int(result["labels_ws"].max()))
        self.assertGreater(len(result["labels_max_ws"]), 0)


if __name__ == "__main__":
    unittest.main()
