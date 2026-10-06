"""Inventory and contact sheets for the read-only Lyo/CPT SEM comparison."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "software"))
import re
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tifffile import TiffFile
from scipy.ndimage import laplace, gaussian_filter
from hypopy_publication.calibration import read_calibration

SOURCE = Path(r"H:\Daten Promotion Sicherung\SEM")
OUT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\HyPoPy Results")


def inventory():
    (OUT / "Review").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(sorted(SOURCE.rglob("*"))):
        if path.suffix.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
            continue
        method = "Lyo" if "Lyophilisation" in path.parts else "CPT"
        match = re.search(r"(\d+mg)_(\d+nm)", path.name, re.I)
        material = "_".join(match.groups()) if match else "unknown"
        row = {"path": str(path), "relative_path": str(path.relative_to(SOURCE)), "filename": path.name,
               "method": method, "material": material,
               "form": "bulk" if "_bulk_" in path.name else "inj" if "_inj_" in path.name else "unknown",
               "extension": path.suffix.lower(), "derived_name": any(s in path.stem.lower() for s in ("cutout", "_lyo")),
               "folder": str(path.parent.relative_to(SOURCE))}
        try:
            with Image.open(path) as image:
                raw = np.array(image)
            if raw.ndim == 3:
                raw = np.dot(raw[..., :3], [0.2126, 0.7152, 0.0722])
            scale, source = read_calibration(path)
            row.update(width_px=raw.shape[1], height_px=raw.shape[0], calibration_source=source,
                       pixel_size_um=scale[0] if scale else None,
                       width_um=raw.shape[1] * scale[0] if scale else None,
                       height_um=raw.shape[0] * scale[1] if scale else None,
                       dtype=str(raw.dtype), low=float(np.percentile(raw, 1)), high=float(np.percentile(raw, 99)))
            if path.suffix.lower() in (".tif", ".tiff"):
                with TiffFile(path) as tif:
                    metadata = tif.fei_metadata or {}
                    row["date"] = metadata.get("User", {}).get("Date")
                    row["voltage"] = metadata.get("EBeam", {}).get("HV")
                    row["working_distance_m"] = metadata.get("EBeam", {}).get("WD")
            norm = np.clip((raw.astype(float) - row["low"]) / max(row["high"] - row["low"], 1e-9), 0, 1)
            row["robust_contrast"] = row["high"] - row["low"]
            row["relative_high_frequency"] = float(np.std(norm - gaussian_filter(norm, 1)))
            row["dark_fraction"] = float((norm < 0.15).mean())
            row["bright_fraction"] = float((norm > 0.95).mean())
            preview = Image.fromarray((norm * 255).astype(np.uint8)).convert("RGB")
            preview.thumbnail((500, 340))
            row["review_id"] = f"I{len(rows) + 1:03d}"
            preview.save(OUT / "Review" / (row["review_id"] + ".jpg"), quality=92)
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "Image_Inventory.csv", index=False, encoding="utf-8-sig")
    for (method, material), group in frame.groupby(["method", "material"]):
        for batch, start in enumerate(range(0, len(group), 12), 1):
            subset = group.iloc[start:start + 12]
            sheet = Image.new("RGB", (1500, 430 * ((len(subset) + 2) // 3)), "white")
            draw = ImageDraw.Draw(sheet)
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
            except OSError:
                font = ImageFont.load_default()
            for j, (_, row) in enumerate(subset.iterrows()):
                x, y = (j % 3) * 500, (j // 3) * 430
                thumb = OUT / "Review" / f"{row.review_id}.jpg"
                if thumb.exists():
                    sheet.paste(Image.open(thumb), (x, y))
                width = f"{row.width_um:.3g} um" if pd.notna(row.get("width_um")) else "uncalibrated"
                label = f"{row.review_id} | {row.filename}\nFOV {width} | {row.get('folder', '')}"
                draw.text((x + 5, y + 345), label, fill="black", font=font)
            sheet.save(OUT / "Review" / f"Contact_{method}_{material}_{batch:02d}.jpg", quality=94)
    print(frame.groupby(["method", "material", "extension"]).size().to_string())
    print(frame.loc[frame.extension.isin([".tif", ".tiff"]), ["review_id", "method", "filename", "pixel_size_um", "width_um"]].to_string(index=False))


if __name__ == "__main__":
    inventory()
