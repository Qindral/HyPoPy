# HyPoPy application

`UI2.py` is the desktop entry point, `Analysis_neu.py` contains the legacy
analysis workflow, and `hypopy_publication/` provides the publication-oriented
batch workflow. Run the GUI from the repository root with
`python software/UI2.py`.

By default, analysis exports go to the workstation result directory configured
in `hypopy_publication/results_path.py`. The command-line interface accepts
`--output` to override that location.
