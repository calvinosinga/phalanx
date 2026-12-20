# Contributing

Use a virtual environment in the Phalanx checkout.

```sh
python -m pip install -e '.[viz,test,docs]'
python -m pytest -q tests
python -m mkdocs build --strict
python -m mkdocs serve
```

Keep NumPy containers importable without graphics packages. Put new visualization behavior behind the public Scene API and cover it with a small array-based test. When changing timing, test nonuniform times, nonzero window starts, missing samples and the final snapshot. Run the gallery scripts with ParaView and FFmpeg when changing the renderer.

The project uses one distribution. A future OI implementation should accept arrays without importing Scene, ParaView or SPARTA. Keep simulation-specific field mapping in adapters.

## Before publication

- Confirm ownership and license authority with the advisor and UMD as appropriate. Replace the draft with an approved LICENSE and update package metadata.
- Confirm redistribution rights and attribution for the Erebos extract and movie. If clearance is unavailable, exclude them and update the gallery and tests.
- Confirm the distribution name is available, check author and citation details, and test the built wheel in a clean environment.

## Repository layout

- `src/phalanx/` contains the installed package. Its `__init__.py` defines the public imports.
- `tests/` exercises the package through those imports.
- `examples/` contains standalone scripts and small example inputs.
- `docs/` contains the MkDocs source and gallery media.

The root `__init__.py` supports earlier `tools.phalanx` imports when this checkout is nested in dynsub. Setuptools only discovers packages under `src/`. Use `import phalanx` in new standalone code. A future OI subpackage can live under `src/phalanx/oi/` when implementation begins.
