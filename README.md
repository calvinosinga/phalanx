# Phalanx

Visualize halo orbits, group infall and changes in parentage from cosmological simulations. Start with NumPy arrays or an existing SPARTA/MORIA interface. Phalanx renders through ParaView and encodes movies with FFmpeg.

**Development preview.** Install from a checkout of this directory with Python 3.10 or newer.

```sh
python -m pip install '.[viz]'
python -c "import phalanx; print(phalanx.check_environment())"
python examples/orbit.py
```

The last command requires ParaView's `pvpython` and FFmpeg on PATH. It writes `orbit.mp4` in the current directory. The base install (`python -m pip install .`) needs only NumPy.

- [First animation](docs/index.md)
- [Data and timing](docs/data.md)
- [Orbital hierarchies](docs/oi.md)
- [Scene API](docs/api.md)
- [Gallery](docs/gallery.md)
- [Lower-level API](docs/advanced.md)
- [Contributing and local documentation](CONTRIBUTING.md)

The proposed BSD-3-Clause license is pending ownership review. Example data and movies require separate redistribution clearance.
