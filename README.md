# Phalanx

Pipeline for Halo Animation & Lineage Assessment in N-body eXperiments (phalanx) is a tool for visualizing halo systems and interactions, assessing differences in subhalo definitions, and comparing methods of calculating halo trajectories. Generally, the pipeline is broken down into four steps:
1. Create container objects that store the halo data
2. Select a way to display the data and style it
3. Export the cached objects into VTK (visualization toolkit) files
4. Render and save the animation using the VTK files

Currently, phalanx only uses paraview to create animations but will become compatible other plotting softwares.

# Step 1: What to Show
## Loading Functions
An assortment of functions that can quickly create data containers compatible with phalanx from halo catalogs are provided in the load_*.py files. Each catalog is organized differently, so the functions are designed to operate on a particular catalog that is specified in the latter half of the file name. Currently, loading functions are only provided for sparta/moria catalogs.

Example usage:
```python
from sparta_tools import sparta, moria, utils
    
mor = moria.load('moria.hdf5')
spa = sparta.load('sparta.hdf5', res_match = ['ifl', 'tjy', 'oct'])
smi = utils.SMInterface(spa, mor)

import phalanx.load_sparta as ls

host_halo = ls.makeHalo(smi, host_id)
sub_halo = ls.makeHalo(smi, halo_id)
ls.addCat(smi, [host_halo, sub_halo]) # adds all catalog fields for each halo
ls.addPeri(smi, [sub_halo]) # adds pericenter events (see below) to each halo
```
## Containers 
There are three kinds of data containers: Event, Halo, and System. An Event (has several subclasses) indicates when something happens to a halo and contains specifications for how/when that event should be marked. A Halo object contains the data relevant to a single halo. A System contains methods that require interfacing between halos.
```python
from phalanx.containers import System
sys = System([host_halo, sub_halo], spa['simulation']['box_size'] * 1e3) # convert box size to kpc/h
# adjust halo positions to be wrt the center of mass of the system
sys.setCoMOrigin() 
```

Phalanx handles periodic boundary conditions when constructing a `System`. Each
halo retains its untouched catalog positions alongside a PBC-normalized base
trajectory. Changing between simulation-, halo-, center-of-mass-, and custom
origins always rebuilds from that base, so coordinate transformations do not
accumulate.

# Step 2: How to Display it

## Scene
An assortment of scenes are provided for common use cases. Use the functions each scene provides to determine what aspects of the data should be shown. 

```python
from phalanx.scenes import HostView
hv = HostView(sys, host_halo.hid) # scene that centers on a specific halo
hv.setAnimSnap(150, 192) # set what snapshots we want to animate
hv.showTjys() # show tjys of other halos
hv.showHostBoundary() # show boundary of pov halo
hv.showOrigin() # show center of pov halo
hv.addEvents() # show events that are contained in each halo
hv.autoCam() # automatically find the optimal camera settings to display info
```

### Coordinate frames and aligned cameras

Systems retain metadata describing their coordinate units, origin convention,
origin reference, time dependence, and axis basis. A scene combines that
metadata with its display units through `getCoordinateFrame()`.

After configuring one reference camera, copy it to other scenes with:

```python
left.autoCam(overwrite=True)
right.align_camera_to(left)
```

Camera settings live in a typed `CameraSpec`, while the exact selected frame
sequence lives in a `Timeline`. The scenes may contain different halos and
different trajectories: alignment does not compare their objects or positions.
It always rejects different animation ranges or frame counts. Coordinate-frame
differences warn by default; use `on_coordinate_mismatch="error"` for a strict
comparison workflow or `"ignore"` when the mismatch is intentional.

Custom origins can provide a semantic name so separately constructed systems
can identify a shared frame:

```python
system.setCustomOrigin(origin, frame_id="pair_center")
```

`CoordinateFrame` records the length-unit label, comoving/physical scaling,
semantic origin, time dependence, and axis basis. Custom origins require an
explicit `frame_id`, preventing unrelated anonymous frames from appearing
compatible.

Scene subclasses no longer inherit coordinate choices from one another.
`MultiView` and `SubhaloView` begin in the system frame; callers explicitly
select units and an origin. `HierarchyView(system, parent_key)` represents one
multilevel parent definition and can show all in-system links with
`showHierarchyArrows()`. `setAnimToUnionLifetime()` is available on every
scene.

## Interpolation

Scenes can be resampled onto a denser time grid before graphics are added. This
is useful for smoother diagnostic animations. Interpolation must be done in physical
simulation time (`snap_t`).

```python
from phalanx.interpolate import resampleScene

hv = HostView(sys, host_halo.hid)
hv.setAnimSnap(150, 192)
hv = resampleScene(hv, steps_per_interval=4)

# Add graphics after interpolation so every graphic uses the resampled time grid.
hv.showTjys()
hv.showRedshift()
hv.autoCam()
```

Continuous fields such as position, radius, mass, and velocity are linearly
interpolated in `snap_t`. Categorical fields such as `pid`, `upid`, and `status`
are held fixed at their previous source-snapshot value. If the halos were not
loaded with `snap_t` or graphics objects are already created, interpolation raises an error.

Interpolation is currently incompatible with 2D insets.

## 2D Insets

A scene can optionally render one frame-aligned Matplotlib inset. A custom inset
callback receives an axes and an `InsetFrame` containing the scene, frame index,
snapshot/timestep, simulation time, and redshift:

```python
def draw_inset(ax, frame):
    halo = frame.scene.sys.getHalo(sub_halo.hid)
    snaps = np.arange(frame.snapshot + 1)
    ax.plot(snaps, halo.mass[:frame.snapshot + 1])
    ax.set_ylabel("Mass")

hv.addInset(draw_inset, location="lower_right")
```

For a cumulative single-series plot, `addHistoryInset` supplies consistent dark
styling and freezes the limits, tick locations, and tick labels across all frames:

```python
halo = hv.sys.getHalo(sub_halo.hid)
hv.addHistoryInset(
    halo.mass,
    xlabel="Snapshot",
    ylabel="Mass",
    yscale="log",
    yticks=[1e10, 1e11, 1e12],  # optional override
)
```

The input arrays must span the scene's complete timeline. Insets are rendered
during export and overlaid during the normal ffmpeg movie-assembly step.

## Graphics
The Scene class hosts a list of Graphic objects, which contain instructions and stylings for the different visual elements shown within the animation.

Most scene helpers return graphics that can be styled immediately:

```python
hv = HostView(sys, host_halo.hid)
hv.setAnimSnap(150, 192)

host_boundary = hv.addSphere(host_halo.hid)
host_boundary.setOpacity(0.2)
host_boundary.setColor((0.2, 0.4, 1.0))

sub_tjy = hv.addTjy(sub_halo.hid)
sub_tjy.setLineWidth(3)
sub_tjy.setColor((1.0, 0.2, 0.2))
sub_tjy.setLabel(f"subhalo {sub_halo.hid}")
sub_tjy.setShowPoints(True)

hv.showRedshift()
hv.autoCam(padding_frac=0.1)
```

# Step 3: Export

Paraview expects the data to be input as visual toolkit files (VTK), so we export the data into VTKs and style instructions into JSONs. The stylings are applied during the render stage.

```python
from phalanx.export import export
export(hv, f'/Users/cosinga/code/orb_algo/{host_id}_{halo_id}_hv')
```

# Step 4: Render
Create the animation
```python
from phalanx.render_pv import render
render('/Users/cosinga/code/orb_algo/2328507_1061_hv', 10, True, True)
```
