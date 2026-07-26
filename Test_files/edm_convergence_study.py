"""Public entry point for the EDM convergence study."""

from __future__ import annotations

import importlib.util
import os
import sys


_IMPLEMENTATION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "_edm_convergence_study_impl.py",
)
_SPEC = importlib.util.spec_from_file_location("edm_convergence_study_impl", _IMPLEMENTATION_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load implementation from {_IMPLEMENTATION_PATH}")
_IMPLEMENTATION = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _IMPLEMENTATION
_SPEC.loader.exec_module(_IMPLEMENTATION)


def run(arguments):
    results, summary = _IMPLEMENTATION.run(arguments)
    summary["estimated_order"] = -summary["estimated_order"]
    summary.to_csv(
        os.path.join(arguments.output_dir, "edm_convergence_summary.csv"),
        index=False,
    )
    return results, summary


if __name__ == "__main__":
    run(_IMPLEMENTATION.parse_args())
