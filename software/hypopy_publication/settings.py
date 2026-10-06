"""Validated, JSON-serializable analysis settings (lengths in micrometres)."""

from dataclasses import asdict, dataclass, field
import math


@dataclass
class AnalysisSettings:
    threshold_min: float = 0.0
    threshold_max: float = 127.0
    threshold_mode: str = "range"
    pores_bright: bool = False
    pixel_size_x_um: float | None = None
    pixel_size_y_um: float | None = None
    min_area_px: int = 9
    max_area_px: int | None = None
    exclude_border: bool = True
    excluded_pore_ids: list[int] = field(default_factory=list)
    gaussian_sigma_px: float = 0.0
    cleanup: bool = False
    peak_footprint_px: int | None = None
    large_region_fraction: float = 0.25
    low_count_warning: int = 5
    high_count_warning: int = 10000
    crop_bottom_px: int = 0
    sensitivity_percent: list[float] = field(default_factory=list)
    representative: bool = False

    def validate(self):
        for name in ("pores_bright", "exclude_border", "cleanup", "representative"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false")
        for name in ("threshold_min", "threshold_max", "gaussian_sigma_px", "large_region_fraction"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.threshold_min > self.threshold_max:
            raise ValueError("threshold_min must be <= threshold_max")
        if self.threshold_mode not in ("range", "midpoint", "binary"):
            raise ValueError("threshold_mode must be range, midpoint or binary")
        if (self.pixel_size_x_um is None) != (self.pixel_size_y_um is None):
            raise ValueError("Provide both X and Y pixel sizes, or neither")
        for value in (self.pixel_size_x_um, self.pixel_size_y_um):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Pixel sizes must be finite and positive")
        for name in ("min_area_px", "crop_bottom_px", "low_count_warning", "high_count_warning"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("max_area_px", "peak_footprint_px"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or int(value) != value or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        if self.max_area_px is not None and self.max_area_px < self.min_area_px:
            raise ValueError("Maximum area must be >= minimum area")
        if self.gaussian_sigma_px < 0 or not 0 < self.large_region_fraction <= 1:
            raise ValueError("Invalid smoothing sigma or large-region fraction")
        if self.high_count_warning < self.low_count_warning:
            raise ValueError("High count warning must be >= low count warning")
        if any(not math.isfinite(p) or p <= -100 for p in self.sensitivity_percent):
            raise ValueError("Sensitivity percentages must be finite and > -100")
        if any(isinstance(p, bool) or int(p) != p or p < 1 for p in self.excluded_pore_ids):
            raise ValueError("Excluded pore IDs must be positive integers")
        return self

    def to_dict(self):
        return asdict(self)
