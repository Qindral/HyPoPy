"""HyPoPy and local thickness on the example pore (tests/fixtures/Excample Pore.png) at 1/5.5 um per pixel.

The PNG stores the pore in the alpha channel (opaque = pore, transparent = background, RGB is black
everywhere); pore = alpha >= 128. HyPoPy is checked against Analysis_neu's own dummy-image path.

Outputs: tests/throughput/outputs/method_benchmark/example_pore.png and example_pore.csv
Run:     .venv\\Scripts\\python.exe tests\\throughput\\example_pore.py
"""
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "software"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import io
import local_thickness as lt
import hypopy_pore_analysis as hpa
from hypopy_publication.edge_correction import wall_distance

IMAGE = HERE.parents[0] / "fixtures" / "Excample Pore.png"
OUT = HERE / "outputs" / "method_benchmark"
DX_RES = 5.5  # px per um
PIXEL_UM = 1 / DX_RES


def load_mask(path=IMAGE):
    image = io.imread(path)
    return image[..., 3] >= 128 if image.ndim == 3 and image.shape[2] == 4 else image[..., :3].mean(-1) < 128 \
        if image.ndim == 3 else image < 128


def analyse(mask):
    start = time.perf_counter()
    edm = ndi.distance_transform_edt(mask)
    hypopy_um = 6 * wall_distance(edm)[mask].mean() * PIXEL_UM
    t_hypopy = time.perf_counter() - start
    start = time.perf_counter()
    thick = lt.local_thickness(mask).astype(float)
    t_lt = time.perf_counter() - start
    legacy = hpa.analyze_binary(mask.astype(np.uint8), DX_RES)["pore_diameter_um"]
    assert abs(legacy - hypopy_um) < 1e-6, (legacy, hypopy_um)
    values = thick[mask] * PIXEL_UM
    row = {"pixels": int(mask.sum()), "area_um2": mask.sum() * PIXEL_UM ** 2,
           "HyPoPy_um": hypopy_um, "LT_mean_um": values.mean(), "LT_median_um": np.median(values),
           "largest_inscribed_circle_um": 2 * edm.max() * PIXEL_UM,
           "equivalent_circle_diameter_um": 2 * np.sqrt(mask.sum() / np.pi) * PIXEL_UM,
           "HyPoPy/LT": hypopy_um / values.mean(), "HyPoPy_s": t_hypopy, "LT_s": t_lt}
    return row, edm, thick


def figure(mask, thick, row):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    ax = axes[0]
    ax.imshow(mask, cmap="gray", interpolation="nearest")
    bar_um = 10
    h, w = mask.shape
    ax.plot([w - 15 - bar_um * DX_RES, w - 15], [h - 15, h - 15], color="white", lw=3)
    ax.text(w - 15 - bar_um * DX_RES / 2, h - 22, f"{bar_um} µm", color="white", ha="center", va="bottom", fontsize=9)
    ax.set_title(f"Example pore (1/{DX_RES:g} µm per pixel)")
    ax.axis("off")
    ax = axes[1]
    shown = np.where(mask, thick * PIXEL_UM, np.nan)
    image = ax.imshow(shown, cmap="viridis", interpolation="nearest")
    fig.colorbar(image, ax=ax, label="local thickness [µm]", shrink=0.85)
    ax.set_title("Local thickness map")
    ax.axis("off")
    ax = axes[2]
    ax.hist(thick[mask] * PIXEL_UM, bins=40, color="0.8", weights=np.full(mask.sum(), 100 / mask.sum()),
            label="local thickness (pixel share)")
    for key, label, color, style in (("HyPoPy_um", "HyPoPy", "black", "-"),
                                     ("LT_mean_um", "Local thickness, mean", "tab:blue", "-"),
                                     ("LT_median_um", "Local thickness, median", "tab:blue", ":"),
                                     ("largest_inscribed_circle_um", "Largest inscribed circle", "tab:red", "--")):
        ax.axvline(row[key], color=color, ls=style, lw=2, label=f"{label}: {row[key]:.2f} µm")
    ax.set_xlabel("pore diameter [µm]")
    ax.set_ylabel("pore area [%]")
    ax.set_title("Mean pore size")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "example_pore.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mask = load_mask()
    row, edm, thick = analyse(mask)
    pd.DataFrame([row]).to_csv(OUT / "example_pore.csv", index=False, encoding="utf-8-sig")
    figure(mask, thick, row)
    for key, value in row.items():
        print(f"{key:32s} {value:.4g}")
    print("Exported:", OUT)


if __name__ == "__main__":
    main()
