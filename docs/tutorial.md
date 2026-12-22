# From a tracer catalog to an interactive hierarchy

When a small halo passes a group and the group passes a cluster, who is its parent? Follow three synthetic tracks, compare three answers and inspect the geometry in ParaView.

[Download the runnable notebook](hierarchy.ipynb). From a Phalanx checkout, install `python -m pip install -e '.[oi,viz]' jupyterlab` and run `jupyter lab docs/hierarchy.ipynb`. Use a writable working directory. The final cells detect available executables. The analysis runs without ParaView, FFmpeg or SPARTA.

## 1. Make a tiny input file

This cell creates the example offline. Skip it for an existing file with the same keys. The tracks are straight lines chosen to separate the encounters in time. They are illustrative, not a gravitational simulation. Coordinates are comoving kpc/h at zero redshift, radii physical kpc/h and velocities km/s. The time step is 0.1 kpc/h divided by 1 km/s.

```python
from pathlib import Path
import numpy as np

work = Path("phalanx-tutorial")
work.mkdir(exist_ok=True)
path = work / "tracers.npz"
s = np.arange(17)
shape = (3, len(s))
pos = np.full((*shape, 3), 1000.)
pos[1, :, 0] += 35 * (s - 10)
pos[1, :, 1] += 50
pos[0] = pos[1]
pos[0, :, 0] += 12 * (s - 4)
pos[0, :, 1] += 14
vel = np.gradient(pos, axis=1) * 10
def constant(values):
    return np.broadcast_to(np.array(values)[:, None], shape)

np.savez(path, ids=[11, 22, 33], alive=np.ones(shape, bool),
         position=pos, velocity=vel, radius=constant([8., 22., 100.]),
         vmax=constant([60., 180., 480.]), v200m=constant([50., 150., 400.]),
         time=s / 10, redshift=np.zeros(len(s)), boxsize=2000.)
```

## 2. Open the catalog and choose tracking starts

Rows are stable branches. Columns are snapshots. The group (22) is both a potential anchor for the tracer (11) and a tracer of the cluster (33). Pair indices are row numbers. Print IDs to identify the objects.

```python
from phalanx.data import HaloCatalog

with np.load(path) as data:
    catalog = HaloCatalog(**dict(data))
pairs = catalog.find_pairs(radius_factor=2.)
ids = catalog.ids
for t, h, start in zip(pairs.tracer_idx, pairs.anchor_idx, pairs.ifl_snap):
    print(f"{ids[t]} enters 2 R200m of {ids[h]} at sample {start}")
```

The search uses the first sampled inward crossing and ranks branches by Vmax. For known tracking starts, supply a PairCatalog instead. For MORIA, replace the file reader with HaloCatalog.from_sparta(smi) using an initialized interface. Include every branch that could affect parentage.

## 3. Detect passages and replay the same events

The speed cut uses the anchor's V200m. A radial event marks an outgoing sample. An angular lower limit indicates evidence for a passage without a resolved radial turn. Inspect the method before interpreting timing.

```python
from phalanx.oi import Hierarchy, SpartaDetector

events = SpartaDetector().detect(catalog, pairs, fields="all")
for t, h, snap, method in zip(events.tracer_idx, events.anchor_idx,
                               events.snap, events.method):
    print(f"{ids[t]} around {ids[h]} at {snap} ({method})")

results = {key: Hierarchy.from_events(catalog, events, prescription=key)
           for key in ("first", "order", "recent")}
for key, result in results.items():
    print(key, "direct", result.pid[0], "ultimate", result.upid[0])
```

## 4. Draw the hierarchy

A negative parent ID here means no parent. At sample 9, order and recent assign 11 directly to 33. First keeps 22 as its parent. At sample 11, 22 becomes a child of 33, so 11 has direct parent 22 and ultimate host 33 under first. Change the prescription and rerun from here. The visualization uses existing assignments without running the detector again.

```python
from phalanx import Scene, check_environment

choice = "first"
system = catalog.to_system(ids, pericenters=events, hierarchy=results[choice])
scene = Scene(system, origin=33)
scene.boundary(33, opacity=.12)
scene.boundary(22, color="orange", opacity=.2)
for hid, color in [(11, "skyblue"), (22, "orange"), (33, "white")]:
    scene.locator(hid, size=5, color=color)
    if hid != 33:
        scene.trajectory(hid, color=color, width=3., trail=6)
        scene.parent_arrows(hid, field="pid", color="white")
scene.camera.orbital_plane(22, 33)
print(scene.validate())
```

Try field="upid" to point at the ultimate host. The dots are fixed-size locators. The translucent spheres show physical radii.

## 5. Add context and inspect the scene

Mark the first passage of 11 around 22. Measure their separation using the same periodic displacement as the detector. The gold inset summarizes the pair. It does not encode either object's trajectory.

```python
sample = int(events.snap[(events.tracer_idx == 0) & (events.anchor_idx == 1)][0])
scene.marker(11, sample, size=4, color="gold")
distance = [np.linalg.norm(catalog.displacement(0, 1, i))
            for i in range(catalog.nsnap)]
scene.history(distance, ylabel="11–22 separation [kpc/h]")
scene.pause(sample, seconds=.5)
tools = check_environment()
if tools["pvpython"]:
    from IPython.display import display
    display(scene.contact_sheet([sample, 10, 14], max_size=420))
else:
    print("Add pvpython to PATH for previews and interactive states.")
```

![The group and tracer at samples 5, 10 and 14](gallery/hierarchy.png)

The white arrow at sample 14 connects the orange group to the cluster. The tracer still points to the group. The stationary gold marker records the earlier encounter.

## 6. Choose an output

Load the saved scene.pvsm in ParaView using File → Load State. Play the timeline and rotate the view to check whether the apparent encounters survive a change of projection. Keep the geometry directory alongside the state. The inset and presentation pause belong to the movie.

```python
if tools["pvpython"]:
    print(scene.save_paraview(work / choice))
else:
    scene.export(work / choice)
```

Set make_movie to True to encode a separate MP4. Rerunning the output cells replaces the corresponding example outputs.

```python
make_movie = False
if make_movie and tools["pvpython"] and tools["ffmpeg"]:
    scene.render(work / f"{choice}.mp4", fps=5)
```
