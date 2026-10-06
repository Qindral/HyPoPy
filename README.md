# HyPoPy

HyPoPy measures pore geometry in two-dimensional SEM images. The desktop
application and its analysis package are kept together in `software/`.

Start the GUI with:

```powershell
python software/UI2.py
```

Publication analysis is available from the GUI or the command line:

```powershell
python software/publication_analysis.py --manifest publication/example_manifest.json --output <results-folder>
```

Automated tests and numerical validation/throughput experiments are grouped
under `tests/`. Run automated tests with `python -m unittest discover -s tests`.
The small SEM example is in `tests/fixtures/`.

Default analysis exports are written to the configured HyPoPy Results folder
on the E: drive, outside the repository; the location is defined in
`software/hypopy_publication/results_path.py`.

See [the publication workflow and reproducibility guide](publication/PUBLICATION_WORKFLOW.md).
