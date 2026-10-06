"""CLI: python software/publication_analysis.py --manifest images.json --output <results-folder>."""

import argparse
import json
from pathlib import Path
from hypopy_publication.workflow import run_batch, reproduce
from hypopy_publication.results_path import new_results_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="JSON list of image entries, or {images: [...]}.")
    source.add_argument("--reproduce", type=Path, help="Previously exported analysis_settings.json")
    parser.add_argument("--output", default=new_results_dir(), type=Path)
    parser.add_argument("--no-figures", action="store_true", help="Export tables, settings and masks only")
    args = parser.parse_args()
    if args.reproduce:
        result = reproduce(args.reproduce, args.output, not args.no_figures)
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        entries = manifest["images"] if isinstance(manifest, dict) else manifest
        for entry in entries:
            path = Path(entry["path"])
            if not path.is_absolute():
                entry["path"] = str(args.manifest.resolve().parent / path)
        result = run_batch(entries, args.output, not args.no_figures, progress=lambda msg: print(msg, flush=True))
    print(result["images"][["Condition", "Sample", "Image", "N_detected", "N_excluded", "N_pores", "pore_density_um2", "median_equivalent_diameter_nm", "QC_flags"]].to_string(index=False))
    print("Exported:", result["output"])


if __name__ == "__main__":
    main()
