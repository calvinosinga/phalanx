# Phalanx

Pipeline for Halo Animation & Lineage Assessment in N-body eXperiments

[**Documentation**](https://www.calvinosinga.com/phalanx/) · [Catalog tutorial](docs/tutorial.md) · [Jupyter notebook](docs/hierarchy.ipynb)

Phalanx connects orbital history to the three-dimensional motion of halos in cosmological simulations. When a satellite enters a cluster with its group, does it keep the group as its parent? Replay the encounters under different hierarchy rules, then rotate the system in ParaView to see what a single projection hides.

## Design philosophy

Phalanx separates the measured tracks, the rules used to interpret them and the choices made for display. You can change one while holding the others fixed.

- **Catalogs.** Start from NumPy arrays or adapt SPARTA/MORIA output. Keep branch IDs, lifetimes, periodic positions and snapshot times together.
- **Orbital hierarchies.** Detect pericenters from supplied tracks or replay recorded events. Compare first, order and recent assignments on the same encounters. Inspect direct parents and ultimate hosts without starting a renderer.
- **Visualization.** Select a small system from the full calculation. Layer trajectories, radii, parent arrows and event markers, choose a reference halo and frame the orbit. Interpolation smooths the display while the original measurements remain available to inset plots.

Save an interactive ParaView scene for exploration, a contact sheet for framing checks or an MP4 for presentations. You can also visualize tracks directly without running the hierarchy algorithm.

## Get started

**Development preview.** Install from a checkout of this directory with Python 3.10 or newer.

```sh
python -m pip install '.[oi,viz]'
python -c "import phalanx; print(phalanx.check_environment())"
python examples/orbit.py
```

The last command requires ParaView's `pvpython` and FFmpeg on PATH. It writes `orbit.mp4` in the current directory. The base install (`python -m pip install .`) needs only NumPy.

- [Catalog tutorial](docs/tutorial.md) and [Jupyter notebook](docs/hierarchy.ipynb)
- [Explore the animation in ParaView](docs/paraview.md) with `scene.save_paraview("inspection")` and **File → Load State**.
- [First animation](docs/index.md)
- [Data and timing](docs/data.md)
- [Orbital hierarchies](docs/oi.md)
- [Scene API](docs/api.md)
- [Gallery](docs/gallery.md)
- [Lower-level API](docs/advanced.md)
- [Contributing and local documentation](CONTRIBUTING.md)

The proposed BSD-3-Clause license is pending ownership review. Example data and movies require separate redistribution clearance.

## Local documentation

Edit the Markdown files in `docs/` and the navigation in `mkdocs.yml`. Install `python -m pip install '.[docs]'` once. From this directory run `python -m mkdocs serve` for live updates at http://127.0.0.1:8000/ or `python -m mkdocs build --strict` to generate `site/index.html` and the other HTML pages. Open the generated index directly in a browser. Rebuilding replaces the contents of site/.

## Publishing documentation

With GitHub Pages configured to use GitHub Actions, each push to `main` builds and publishes the site. To redeploy manually, open [Deploy documentation](https://github.com/calvinosinga/phalanx/actions/workflows/docs.yml), select **Run workflow** and choose `main`. Only the generated `site/` directory is published.
