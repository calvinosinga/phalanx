# Phalanx

Pipeline for Halo Animation & Lineage Assessment in N-body eXperiments

Phalanx connects orbital history to the three-dimensional motion of halos in cosmological simulations. When a satellite enters a cluster with its group, does it keep the group as its parent? Replay the encounters under different hierarchy rules, then rotate the system in ParaView to see what a single projection hides.

## Design philosophy

Phalanx separates the measured tracks, the rules used to interpret them and the choices made for display. You can change one while holding the others fixed.

- **Catalogs.** Start from NumPy arrays or adapt SPARTA/MORIA output. Keep branch IDs, lifetimes, periodic positions and snapshot times together.
- **Orbital hierarchies.** Detect pericenters from supplied tracks or replay recorded events. Compare first, order and recent assignments on the same encounters. Inspect direct parents and ultimate hosts without starting a renderer.
- **Visualization.** Select a small system from the full calculation. Layer trajectories, radii, parent arrows and event markers, choose a reference halo and frame the orbit. Interpolation smooths the display while the original measurements remain available to inset plots.

Save an interactive ParaView scene for exploration, a contact sheet for framing checks or an MP4 for presentations. You can also visualize tracks directly without running the hierarchy algorithm.

**Start here** with the [catalog tutorial](tutorial.md), [interactive ParaView guide](paraview.md) or [gallery](gallery.md). For a minimal example, follow the orbit below.

## Your first halo orbit

Start with a host at rest and a satellite moving across the plane of the sky. This example needs no catalog or simulation software.

### Install

From the Phalanx checkout, use Python 3.10 or newer.

```sh
python -m pip install '.[viz]'
python -c "import phalanx; print(phalanx.check_environment())"
```

The diagnostic prints paths. A missing entry appears as `None`. Install [ParaView](https://www.paraview.org/download/) and put the directory containing `pvpython` on PATH for previews and movies. Install [FFmpeg](https://ffmpeg.org/download.html) with libx264 for movies. Use your normal Python interpreter for the following script. Phalanx starts ParaView separately.

### Build a scene

```python
import numpy as np
from phalanx import Halo, System, Scene

t = np.linspace(0, 6, 25)
z = np.zeros_like(t)
p = np.column_stack((3*np.cos(t), 2*np.sin(t), .4*np.sin(t)))
host = Halo(0, np.zeros_like(p), z, time=t, radius=1.)
satellite = Halo(1, p, z, time=t)
scene = Scene(System([host, satellite], boxsize=100.), origin=0, steps=3)
scene.boundary(0)
scene.locator(1, size=.12, color="skyblue")
scene.trajectory(1, color="skyblue", trail=10)
scene.marker(1, 6, size=.08)
scene.pause(6, seconds=.5)
scene.camera.orbital_plane(1, 0)
print(scene.validate())
```

The pale sphere shows the host radius. The blue dot has an illustrative size. The gold marker stays where the satellite was at sample 6. This synthetic path illustrates the API and makes no dynamical prediction.

### Check the framing before rendering

```python
scene.contact_sheet([0, 6, 12, 18, 24], path="check.png")
scene.render("orbit.mp4", fps=24)
```

If ParaView is unavailable, use `scene.export("orbit-cache")` to create geometry and manifests for later rendering on another machine. Choose a dedicated export directory. Reruns replace Phalanx outputs. See the [gallery](gallery.md) for the complete movie and a real group infall.
