"""Convergence study for the mean Euclidean distance to a shape boundary.

The script compares four numerical variants on the same analytic geometry:

* raw pixel-centre EDT,
* EDT with the first-order ``-0.5 h`` boundary correction,
* refined EDT on 2x2, 3x3, ... subpixels,
* a continuous reference obtained analytically or by high-accuracy quadrature.

The default domain is the unit square.  Every resolution represents the same
physical shape, so ``h = 1 / resolution``.  Results are written as CSV files
and PNG figures.  The reported functional is the physical mean distance
``J = integral(d) / area``.  Use ``--scale 6`` to also match the production
metric used by ``Analysis_neu.py``.

Example:

    python tests/throughput/_edm_convergence_study_impl.py
    python tests/throughput/_edm_convergence_study_impl.py --resolutions 50 100 200 400
"""

from __future__ import annotations

import argparse
import gc
import math
import os
from dataclasses import dataclass
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.ndimage import distance_transform_edt


DOMAIN_MIN = 0.0
DOMAIN_MAX = 1.0
DEFAULT_RESOLUTIONS = (50, 100, 200, 400, 800, 1600)
DEFAULT_SUBPIXEL_FACTORS = (2, 3, 4)


@dataclass(frozen=True)
class ShapeSpec:
    name: str
    family: str
    bounds: tuple[float, float, float, float]
    mask: Callable[[np.ndarray, np.ndarray], np.ndarray]
    signed_distance: Callable[[np.ndarray, np.ndarray], np.ndarray]
    area: float
    perimeter: float
    curvature_scale: float
    continuous_mean: Callable[[], float]

    @property
    def perimeter_area_ratio(self) -> float:
        return self.perimeter / self.area


def _circle_functions(cx: float, cy: float, radius: float):
    def signed_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return radius - np.hypot(x - cx, y - cy)

    def mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return signed_distance(x, y) >= 0.0

    return mask, signed_distance


def _rectangle_functions(cx: float, cy: float, half_width: float, half_height: float):
    def signed_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.minimum(half_width - np.abs(x - cx), half_height - np.abs(y - cy))

    def mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return signed_distance(x, y) >= 0.0

    return mask, signed_distance


def _stadium_functions(x0: float, x1: float, cy: float, radius: float):
    def signed_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        distance_to_segment = np.where(
            x < x0,
            np.hypot(x - x0, y - cy),
            np.where(x > x1, np.hypot(x - x1, y - cy), np.abs(y - cy)),
        )
        return radius - distance_to_segment

    def mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return signed_distance(x, y) >= 0.0

    return mask, signed_distance


def _union_circle_functions(
    circles: tuple[tuple[float, float, float], ...],
):
    def signed_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        distances = [radius - np.hypot(x - cx, y - cy) for cx, cy, radius in circles]
        return np.maximum.reduce(distances)

    def mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return signed_distance(x, y) >= 0.0

    return mask, signed_distance


def _circle_mean(radius: float) -> float:
    return radius / 3.0


def _rectangle_mean(half_width: float, half_height: float) -> float:
    def inner(y: float) -> float:
        split = max(0.0, min(half_width, half_width - half_height + y))
        value = quad(
            lambda x: min(half_width - x, half_height - y),
            0.0,
            half_width,
            points=[split] if 0.0 < split < half_width else None,
            epsabs=1e-11,
            epsrel=1e-11,
        )[0]
        return value

    moment_quarter = quad(
        inner,
        0.0,
        half_height,
        epsabs=1e-10,
        epsrel=1e-10,
    )[0]
    return 4.0 * moment_quarter / (4.0 * half_width * half_height)


def _stadium_mean(x0: float, x1: float, cy: float, radius: float) -> float:
    segment_length = x1 - x0

    def slice_moment(y: float) -> float:
        delta_y = y - cy
        half_span = math.sqrt(max(0.0, radius * radius - delta_y * delta_y))
        left, right = x0 - half_span, x1 + half_span
        parts = [
            quad(
                lambda x: radius - math.hypot(x - x0, delta_y),
                left,
                x0,
                epsabs=1e-10,
                epsrel=1e-10,
            )[0],
            (x1 - x0) * (radius - abs(delta_y)),
            quad(
                lambda x: radius - math.hypot(x - x1, delta_y),
                x1,
                right,
                epsabs=1e-10,
                epsrel=1e-10,
            )[0],
        ]
        return sum(parts)

    moment = quad(
        slice_moment,
        cy - radius,
        cy + radius,
        epsabs=1e-8,
        epsrel=1e-9,
        points=[cy],
        limit=200,
    )[0]
    area = 2.0 * radius * segment_length + math.pi * radius * radius
    return moment / area


def _union_circle_area_and_perimeter(
    radius: float, separation: float
) -> tuple[float, float]:
    if separation >= 2.0 * radius:
        return 2.0 * math.pi * radius * radius, 4.0 * math.pi * radius
    intersection = (
        2.0 * radius * radius * math.acos(separation / (2.0 * radius))
        - 0.5 * separation * math.sqrt(4.0 * radius * radius - separation * separation)
    )
    union_area = 2.0 * math.pi * radius * radius - intersection
    alpha = math.acos(separation / (2.0 * radius))
    union_perimeter = 4.0 * math.pi * radius - 4.0 * radius * alpha
    return union_area, union_perimeter


def _union_circle_mean(
    circles: tuple[tuple[float, float, float], ...],
) -> float:
    if len(circles) != 2:
        raise ValueError("The continuous union reference currently supports two circles.")
    (cx1, cy1, radius1), (cx2, cy2, radius2) = circles
    if abs(radius1 - radius2) > 1e-12 or abs(cy1 - cy2) > 1e-12:
        raise ValueError("The continuous union reference expects equal, horizontal circles.")
    radius = radius1
    y_min = min(cy1, cy2) - radius
    y_max = max(cy1, cy2) + radius

    def intervals(y: float) -> list[tuple[float, float]]:
        result = []
        for cx, cy, _ in circles:
            span_squared = radius * radius - (y - cy) ** 2
            if span_squared >= 0.0:
                span = math.sqrt(span_squared)
                result.append((cx - span, cx + span))
        return sorted(result)

    def merged_intervals(y: float) -> list[tuple[float, float]]:
        current = intervals(y)
        if not current:
            return []
        merged = [[current[0][0], current[0][1]]]
        for left, right in current[1:]:
            if left <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], right)
            else:
                merged.append([left, right])
        return [(left, right) for left, right in merged]

    def slice_moment(y: float) -> float:
        merged = merged_intervals(y)
        if not merged:
            return 0.0
        total = 0.0
        for left, right in merged:
            points = [left, right, cx1, cx2]
            points = sorted(point for point in points if left <= point <= right)
            for start, stop in zip(points[:-1], points[1:]):
                if stop <= start:
                    continue
                midpoint = (start + stop) / 2.0
                if max(
                    radius - math.hypot(midpoint - cx, y - cy)
                    for cx, cy, _ in circles
                ) <= 0.0:
                    continue
                total += quad(
                    lambda x: max(
                        radius - math.hypot(x - cx, y - cy)
                        for cx, cy, _ in circles
                    ),
                    start,
                    stop,
                    epsabs=1e-9,
                    epsrel=1e-9,
                )[0]
        return total

    area, _ = _union_circle_area_and_perimeter(radius, abs(cx2 - cx1))
    moment = quad(
        slice_moment,
        y_min,
        y_max,
        epsabs=1e-7,
        epsrel=1e-8,
        points=[cy1, cy2],
        limit=300,
    )[0]
    return moment / area


def _ellipse_mean(
    half_width: float, half_height: float, quadrature_order: int = 180
) -> float:
    radial_nodes, radial_weights = np.polynomial.legendre.leggauss(quadrature_order)
    angular_nodes, angular_weights = np.polynomial.legendre.leggauss(quadrature_order * 4)
    radial = (radial_nodes + 1.0) / 2.0
    radial_weight = radial_weights / 2.0
    angles = math.pi * (angular_nodes + 1.0)
    angle_weight = angular_weights * math.pi
    radius_grid, angle_grid = np.meshgrid(radial, angles, indexing="ij")
    x = half_width * radius_grid * np.cos(angle_grid)
    y = half_height * radius_grid * np.sin(angle_grid)
    distance = _ellipse_boundary_distance(x, y, half_width, half_height)
    weights = radial_weight[:, None] * angle_weight[None, :] * radius_grid
    moment = float(np.sum(distance * weights))
    return moment / math.pi


def _ellipse_boundary_distance(
    x: np.ndarray,
    y: np.ndarray,
    half_width: float,
    half_height: float,
) -> np.ndarray:
    """Return distance to an axis-aligned ellipse boundary for interior points."""
    x_abs = np.abs(np.asarray(x, dtype=float))
    y_abs = np.abs(np.asarray(y, dtype=float))
    parameter = np.arctan2(half_width * y_abs, half_height * x_abs)
    difference = half_height * half_height - half_width * half_width
    for _ in range(24):
        sin_t, cos_t = np.sin(parameter), np.cos(parameter)
        gradient = difference * sin_t * cos_t + half_width * x_abs * sin_t - half_height * y_abs * cos_t
        hessian = difference * (cos_t * cos_t - sin_t * sin_t) + half_width * x_abs * cos_t + half_height * y_abs * sin_t
        parameter = np.clip(parameter - gradient / np.maximum(np.abs(hessian), 1e-15), 0.0, math.pi / 2.0)
    boundary_x = half_width * np.cos(parameter)
    boundary_y = half_height * np.sin(parameter)
    return np.hypot(boundary_x - x_abs, boundary_y - y_abs)


def build_shapes() -> list[ShapeSpec]:
    shapes: list[ShapeSpec] = []

    for radius in (0.08, 0.14, 0.22):
        cx, cy = 0.5, 0.5
        mask, signed_distance = _circle_functions(cx, cy, radius)
        area = math.pi * radius * radius
        shapes.append(
            ShapeSpec(
                name=f"circle_R{radius:g}",
                family="circle",
                bounds=(cx - radius, cy - radius, cx + radius, cy + radius),
                mask=mask,
                signed_distance=signed_distance,
                area=area,
                perimeter=2.0 * math.pi * radius,
                curvature_scale=1.0 / radius,
                continuous_mean=lambda radius=radius: _circle_mean(radius),
            )
        )

    cx, cy = 0.5, 0.5
    ellipse_a, ellipse_b = 0.28, 0.16
    ellipse_mask, ellipse_signed_distance = _circle_functions(cx, cy, 1.0)

    def ellipse_implicit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 1.0 - np.sqrt(((x - cx) / ellipse_a) ** 2 + ((y - cy) / ellipse_b) ** 2)

    ellipse_mask = lambda x, y: ellipse_implicit(x, y) >= 0.0
    ellipse_signed_distance = lambda x, y: np.where(
        ellipse_implicit(x, y) >= 0.0,
        _ellipse_boundary_distance(x - cx, y - cy, ellipse_a, ellipse_b),
        -_ellipse_boundary_distance(x - cx, y - cy, ellipse_a, ellipse_b),
    )
    ellipse_perimeter = math.pi * (3.0 * (ellipse_a + ellipse_b) - math.sqrt((3.0 * ellipse_a + ellipse_b) * (ellipse_a + 3.0 * ellipse_b)))
    shapes.append(
        ShapeSpec(
            name="ellipse",
            family="ellipse",
            bounds=(cx - ellipse_a, cy - ellipse_b, cx + ellipse_a, cy + ellipse_b),
            mask=ellipse_mask,
            signed_distance=ellipse_signed_distance,
            area=math.pi * ellipse_a * ellipse_b,
            perimeter=ellipse_perimeter,
            curvature_scale=ellipse_a / (ellipse_b * ellipse_b),
            continuous_mean=lambda: _ellipse_mean(ellipse_a, ellipse_b),
        )
    )

    rect_cx, rect_cy = 0.5, 0.5
    rect_a, rect_b = 0.30, 0.20
    rect_mask, rect_signed_distance = _rectangle_functions(rect_cx, rect_cy, rect_a, rect_b)
    shapes.append(
        ShapeSpec(
            name="rectangle",
            family="rectangle",
            bounds=(rect_cx - rect_a, rect_cy - rect_b, rect_cx + rect_a, rect_cy + rect_b),
            mask=rect_mask,
            signed_distance=rect_signed_distance,
            area=4.0 * rect_a * rect_b,
            perimeter=8.0 * (rect_a + rect_b) / 2.0,
            curvature_scale=0.0,
            continuous_mean=lambda: _rectangle_mean(rect_a, rect_b),
        )
    )

    stadium_x0, stadium_x1, stadium_cy, stadium_radius = 0.30, 0.70, 0.5, 0.12
    stadium_mask, stadium_signed_distance = _stadium_functions(
        stadium_x0, stadium_x1, stadium_cy, stadium_radius
    )
    stadium_area = 2.0 * stadium_radius * (stadium_x1 - stadium_x0) + math.pi * stadium_radius**2
    shapes.append(
        ShapeSpec(
            name="stadium",
            family="stadium",
            bounds=(stadium_x0 - stadium_radius, stadium_cy - stadium_radius, stadium_x1 + stadium_radius, stadium_cy + stadium_radius),
            mask=stadium_mask,
            signed_distance=stadium_signed_distance,
            area=stadium_area,
            perimeter=2.0 * (stadium_x1 - stadium_x0) + 2.0 * math.pi * stadium_radius,
            curvature_scale=1.0 / stadium_radius,
            continuous_mean=lambda: _stadium_mean(stadium_x0, stadium_x1, stadium_cy, stadium_radius),
        )
    )

    circles = ((0.40, 0.5, 0.18), (0.60, 0.5, 0.18))
    union_mask, union_signed_distance = _union_circle_functions(circles)
    union_area, union_perimeter = _union_circle_area_and_perimeter(0.18, 0.20)
    shapes.append(
        ShapeSpec(
            name="two_overlapping_circles",
            family="two_circles",
            bounds=(0.22, 0.32, 0.78, 0.68),
            mask=union_mask,
            signed_distance=union_signed_distance,
            area=union_area,
            perimeter=union_perimeter,
            curvature_scale=1.0 / 0.18,
            continuous_mean=lambda: _union_circle_mean(circles),
        )
    )
    return shapes


def raster_mask(shape: ShapeSpec, resolution: int) -> np.ndarray:
    coordinates = (np.arange(resolution, dtype=float) + 0.5) / resolution
    x = coordinates[None, :]
    y = coordinates[:, None]
    return shape.mask(x, y)


def edt_mean(mask: np.ndarray, pixel_size: float, correction: bool) -> float:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    distances = distance_transform_edt(padded)[1:-1, 1:-1]
    values = distances[mask]
    if correction:
        values = np.maximum(values - 0.5, 0.0)
    return float(np.mean(values) * pixel_size)


def measure_resolution(
    shape: ShapeSpec,
    resolution: int,
    subpixel_factors: Iterable[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    reference = shape.continuous_mean()
    base_mask = raster_mask(shape, resolution)
    base_values = {
        "raw_edt": edt_mean(base_mask, 1.0 / resolution, correction=False),
        "corrected_edt": edt_mean(base_mask, 1.0 / resolution, correction=True),
    }
    del base_mask
    gc.collect()

    for method, value in base_values.items():
        rows.append(_result_row(shape, resolution, 1, method, value, reference))

    for factor in subpixel_factors:
        refined_resolution = resolution * factor
        refined_mask = raster_mask(shape, refined_resolution)
        raw_value = edt_mean(refined_mask, 1.0 / refined_resolution, correction=False)
        corrected_value = edt_mean(refined_mask, 1.0 / refined_resolution, correction=True)
        del refined_mask
        gc.collect()
        rows.append(_result_row(shape, resolution, factor, "subpixel_raw", raw_value, reference))
        rows.append(_result_row(shape, resolution, factor, "subpixel_corrected", corrected_value, reference))
    return rows


def _result_row(
    shape: ShapeSpec,
    resolution: int,
    factor: int,
    method: str,
    value: float,
    reference: float,
) -> dict[str, float | int | str]:
    error = value - reference
    return {
        "shape": shape.name,
        "family": shape.family,
        "resolution": resolution,
        "h": 1.0 / resolution,
        "subpixel_factor": factor,
        "method": method,
        "value": value,
        "reference": reference,
        "error": error,
        "absolute_error": abs(error),
        "perimeter_area": shape.perimeter_area_ratio,
        "curvature_scale": shape.curvature_scale,
    }


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([np.ones_like(x), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    prediction = design @ coefficients
    residual = float(np.sum((y - prediction) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0.0 else 1.0
    return float(coefficients[1]), r_squared


def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    summary: list[dict[str, float | int | str]] = []
    for (shape, method), group in results.groupby(["shape", "method"]):
        group = group.sort_values("h")
        valid = group[group["absolute_error"] > 1e-14]
        if len(valid) >= 2:
            order, order_r2 = _linear_fit(
                np.log(valid["h"].to_numpy()),
                np.log(valid["absolute_error"].to_numpy()),
            )
            order = -order
        else:
            order, order_r2 = float("nan"), float("nan")

        h = group["h"].to_numpy()
        error = group["error"].to_numpy()
        p_over_a = float(group["perimeter_area"].iloc[0])
        linear_coefficient, linear_r2 = _linear_fit(h, error)
        quadratic_coefficient, quadratic_r2 = _linear_fit(h * h, error)
        normalized_coefficient, normalized_r2 = _linear_fit(p_over_a * h, error)
        summary.append(
            {
                "shape": shape,
                "method": method,
                "estimated_order": order,
                "order_r_squared": order_r2,
                "linear_coefficient": linear_coefficient,
                "linear_r_squared": linear_r2,
                "quadratic_coefficient": quadratic_coefficient,
                "quadratic_r_squared": quadratic_r2,
                "p_over_a_h_coefficient": normalized_coefficient,
                "p_over_a_h_r_squared": normalized_r2,
            }
        )
    return pd.DataFrame(summary)


def plot_results(results: pd.DataFrame, output_dir: str, scale: float) -> None:
    os.makedirs(output_dir, exist_ok=True)
    shape_names = list(results["shape"].drop_duplicates())
    method_names = list(results["method"].drop_duplicates())
    colors = {
        "raw_edt": "#1f77b4",
        "corrected_edt": "#d62728",
        "subpixel_raw": "#2ca02c",
        "subpixel_corrected": "#9467bd",
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for axis, shape in zip(axes.ravel(), shape_names):
        subset = results[results["shape"] == shape]
        for method in method_names:
            method_subset = subset[subset["method"] == method].sort_values("h")
            if method_subset.empty:
                continue
            label = method.replace("_", " ")
            if method_subset["subpixel_factor"].nunique() > 1:
                label = f"{label} (f={','.join(map(str, sorted(method_subset['subpixel_factor'].unique())))})"
            axis.plot(
                method_subset["h"],
                method_subset["value"] * scale,
                marker="o",
                markersize=3,
                color=colors.get(method, None),
                label=label,
            )
        reference = float(subset["reference"].iloc[0]) * scale
        axis.axhline(reference, color="black", linestyle="--", linewidth=1, label="continuous reference")
        axis.set_xscale("log")
        axis.invert_xaxis()
        axis.set_title(shape)
        axis.set_xlabel("h = pixel width")
        axis.set_ylabel("mean distance")
        axis.grid(alpha=0.2)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.savefig(os.path.join(output_dir, "values_vs_resolution.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for axis, shape in zip(axes.ravel(), shape_names):
        subset = results[results["shape"] == shape]
        for method in method_names:
            method_subset = subset[subset["method"] == method].sort_values("h")
            if method_subset.empty:
                continue
            axis.loglog(
                method_subset["h"],
                method_subset["absolute_error"].clip(lower=1e-15),
                marker="o",
                markersize=3,
                color=colors.get(method, None),
                label=method.replace("_", " "),
            )
        axis.set_title(shape)
        axis.set_xlabel("h")
        axis.set_ylabel("absolute error")
        axis.grid(alpha=0.2, which="both")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.savefig(os.path.join(output_dir, "absolute_error_vs_resolution.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    final_resolution = results["resolution"].max()
    final = results[results["resolution"] == final_resolution].copy()
    final["normalized_error"] = final["error"] / (final["perimeter_area"] * final["h"])
    fig, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for method in method_names:
        subset = final[final["method"] == method]
        if subset.empty:
            continue
        axis.scatter(
            subset["curvature_scale"],
            subset["normalized_error"],
            label=method.replace("_", " "),
            color=colors.get(method, None),
        )
    axis.axhline(0.0, color="black", linewidth=1)
    axis.set_xlabel("curvature scale")
    axis.set_ylabel("error / ((P/A) h)")
    axis.set_title(f"Normalized error at resolution {final_resolution}")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.savefig(os.path.join(output_dir, "error_vs_curvature_normalized.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    shapes = build_shapes()
    selected_shapes = set(args.shapes) if args.shapes else {shape.name for shape in shapes}
    shapes = [shape for shape in shapes if shape.name in selected_shapes]
    if not shapes:
        raise ValueError("No requested shape is available.")

    rows: list[dict[str, float | int | str]] = []
    for shape in shapes:
        print(f"{shape.name}: continuous reference = {shape.continuous_mean():.10f}")
        for resolution in args.resolutions:
            print(f"  resolution {resolution} ...", flush=True)
            rows.extend(measure_resolution(shape, resolution, args.subpixel_factors))

    results = pd.DataFrame(rows)
    summary = make_summary(results)
    os.makedirs(args.output_dir, exist_ok=True)
    results.to_csv(os.path.join(args.output_dir, "edm_convergence_results.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "edm_convergence_summary.csv"), index=False)
    plot_results(results, args.output_dir, args.scale)

    scaled = results.copy()
    scaled["value"] *= args.scale
    scaled["reference"] *= args.scale
    scaled["error"] *= args.scale
    scaled["absolute_error"] *= args.scale
    scaled.to_csv(os.path.join(args.output_dir, "edm_convergence_results_scaled.csv"), index=False)
    return results, summary


def parse_args() -> argparse.Namespace:
    available = [shape.name for shape in build_shapes()]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=int,
        default=list(DEFAULT_RESOLUTIONS),
        help="Square grid sizes representing the same physical domain.",
    )
    parser.add_argument(
        "--subpixel-factors",
        nargs="+",
        type=int,
        default=list(DEFAULT_SUBPIXEL_FACTORS),
        help="Subpixel refinement factors, for example: 2 3 4.",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        choices=available,
        default=None,
        help="Restrict the run to selected analytic shapes.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "edm_convergence_outputs"),
        help="Directory for CSV files and figures.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Optional multiplicative scale, e.g. 6 for the production metric.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments)
