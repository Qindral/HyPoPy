"""Create visual montages for the EDM convergence study.

The script writes three kinds of figures:

* one montage showing every analytic shape at every raster resolution,
* one figure per shape comparing raw EDT with the continuous distance field,
* one figure per shape comparing raw, corrected, and subpixel EDT fields.

Run from the repository root with:

    python tests/throughput/edm_convergence_visualization.py
"""

from __future__ import annotations

import argparse
import gc
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _edm_convergence_study_impl as study


def _coordinates(resolution: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = (np.arange(resolution, dtype=float) + 0.5) / resolution
    return coordinates[None, :], coordinates[:, None]


def _mask_and_exact_field(shape, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = _coordinates(resolution)
    exact_field = np.maximum(shape.signed_distance(x, y), 0.0)
    return shape.mask(x, y), exact_field


def _edt_field(mask: np.ndarray, resolution: int, corrected: bool = False) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    field = distance_transform_edt(padded)[1:-1, 1:-1] / resolution
    if corrected:
        field = np.maximum(field - 0.5 / resolution, 0.0)
    return field


def _draw_image(axis, image: np.ndarray, title: str, vmax: float, cmap: str = "viridis") -> None:
    axis.imshow(
        image,
        origin="lower",
        extent=(0.0, 1.0, 0.0, 1.0),
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    axis.set_title(title, fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])


def create_shape_montage(shapes, resolutions: tuple[int, ...], output_dir: str) -> None:
    figure, axes = plt.subplots(
        len(shapes),
        len(resolutions),
        figsize=(2.5 * len(resolutions), 2.5 * len(shapes)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, shape in enumerate(shapes):
        for column, resolution in enumerate(resolutions):
            mask, _ = _mask_and_exact_field(shape, resolution)
            axis = axes[row, column]
            axis.imshow(
                mask,
                origin="lower",
                extent=(0.0, 1.0, 0.0, 1.0),
                interpolation="nearest",
                cmap="gray_r",
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
            )
            axis.set_title(f"{shape.name}\n{resolution}×{resolution}", fontsize=8)
            axis.set_xticks([])
            axis.set_yticks([])
            del mask
    figure.suptitle("Analytische Formen als Binärmaske bei steigender Auflösung")
    figure.savefig(os.path.join(output_dir, "shape_resolution_montage.png"), dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_raw_vs_continuous(shape, resolutions: tuple[int, ...], output_dir: str) -> None:
    figure, axes = plt.subplots(
        2,
        len(resolutions),
        figsize=(2.7 * len(resolutions), 5.8),
        squeeze=False,
        constrained_layout=True,
    )
    reference = shape.continuous_mean()
    vmax = max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]) / 2.0
    for column, resolution in enumerate(resolutions):
        mask, exact_field = _mask_and_exact_field(shape, resolution)
        raw_field = _edt_field(mask, resolution)
        _draw_image(axes[0, column], raw_field, f"EDT raw\n{resolution}×{resolution}", vmax)
        _draw_image(axes[1, column], exact_field, f"kontinuierlich\nJ={reference:.5f}", vmax)
        del mask, exact_field, raw_field
    figure.suptitle(f"{shape.name}: diskrete EDM gegenüber kontinuierlicher Distanzfunktion")
    figure.colorbar(
        axes[1, -1].images[0],
        ax=axes.ravel().tolist(),
        shrink=0.75,
        label="Distanz zur Kontur",
    )
    figure.savefig(
        os.path.join(output_dir, f"{shape.name}_raw_vs_continuous.png"),
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def create_method_comparison(shape, resolution: int, factors: tuple[int, ...], output_dir: str) -> None:
    panels: list[tuple[str, np.ndarray]] = []
    mask, exact_field = _mask_and_exact_field(shape, resolution)
    panels.append(("EDT raw", _edt_field(mask, resolution)))
    panels.append(("EDT korrigiert", _edt_field(mask, resolution, corrected=True)))
    for factor in factors:
        refined_resolution = resolution * factor
        refined_mask, _ = _mask_and_exact_field(shape, refined_resolution)
        panels.append((f"Subpixel raw {factor}×{factor}", _edt_field(refined_mask, refined_resolution)))
        del refined_mask
    panels.append(("kontinuierlich", exact_field))
    vmax = max(float(np.max(image)) for _, image in panels)
    columns = 3
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 4.2 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, (title, image) in zip(axes.ravel(), panels):
        _draw_image(axis, image, title, vmax)
    for axis in axes.ravel()[len(panels) :]:
        axis.axis("off")
    figure.suptitle(f"{shape.name}: Methodenvergleich bei {resolution}×{resolution}")
    figure.colorbar(
        axes.ravel()[0].images[0],
        ax=axes.ravel().tolist(),
        shrink=0.75,
        label="Distanz zur Kontur",
    )
    figure.savefig(
        os.path.join(output_dir, f"{shape.name}_method_comparison.png"),
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)
    del mask, exact_field, panels
    gc.collect()


def parse_args() -> argparse.Namespace:
    available_shapes = [shape.name for shape in study.build_shapes()]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=int,
        default=[50, 100, 200, 400, 800, 1600],
    )
    parser.add_argument("--method-resolution", type=int, default=200)
    parser.add_argument("--subpixel-factors", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--shapes", nargs="+", choices=available_shapes, default=None)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "edm_convergence_outputs"),
    )
    return parser.parse_args()


def run(arguments: argparse.Namespace) -> None:
    shapes = study.build_shapes()
    selected = set(arguments.shapes) if arguments.shapes else None
    if selected:
        shapes = [shape for shape in shapes if shape.name in selected]
    os.makedirs(arguments.output_dir, exist_ok=True)
    resolutions = tuple(arguments.resolutions)
    factors = tuple(arguments.subpixel_factors)
    create_shape_montage(shapes, resolutions, arguments.output_dir)
    for shape in shapes:
        create_raw_vs_continuous(shape, resolutions, arguments.output_dir)
        create_method_comparison(shape, arguments.method_resolution, factors, arguments.output_dir)
        print(f"created figures for {shape.name}", flush=True)


if __name__ == "__main__":
    run(parse_args())
