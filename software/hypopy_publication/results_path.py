"""Default output location for this workstation's HyPoPy result exports."""

from datetime import datetime
from pathlib import Path


DEFAULT_RESULTS_ROOT = Path(
    r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\HyPoPy Results"
)


def new_results_dir(prefix="HyPoPy_Results"):
    """Return a unique timestamped result directory outside the source repo."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RESULTS_ROOT / f"{prefix}_{stamp}"
