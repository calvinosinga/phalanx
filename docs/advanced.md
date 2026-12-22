# Lower-level API

Existing workflows can continue using these modules. The interpolation restriction below applies to the lower-level scene builder. Use the public Scene.inset wrapper for interpolated callbacks.

# Step 1: What to Show
## Input conventions

Supply comoving positions and box lengths, physical radii, and one common
length unit throughout. For example, the SPARTA loader multiplies positions
in comoving Mpc/h by 1000 to match radii in physical kpc/h. Use
`scene.setUnits("phy")` or `scene.setUnits("com")` before framing the camera.
Both the camera and geometry apply the same redshift conversion.

Use unique integer halo IDs. Each position array has shape (N, 3), and
redshift, time, mass, radius and lifetime masks have N entries. A generic
`Halo` infers existence from finite coordinates, including zero and negative
values. Pass `alive=` for finite sentinels. Include `mask_alive` in the MORIA
field list when using `makeHalo`. Periodic unwrapping assumes a displacement
under half a box per axis between successive detections, including across gaps.

## Loading Functions
An assortment of functions that can quickly create data containers compatible with phalanx from halo catalogs are provided in the load_*.py files. Each catalog is organized differently, so the functions are designed to operate on a particular catalog that is specified in the latter half of the file name. Currently, loading functions are only provided for sparta/moria catalogs.

Example usage:
```python
from sparta_tools import sparta, moria, utils
    
mor = moria.load('moria.hdf5')
spa = sparta.load('sparta.hdf5', res_match = ['ifl', 'tjy', 'oct'])
smi = utils.SMInterface(spa, mor)

import phalanx.viz.load_sparta as ls

host_halo = ls.makeHalo(smi, host_id)
sub_halo = ls.makeHalo(smi, halo_id)
ls.addCat(smi, [host_halo, sub_halo]) # adds all catalog fields for each halo
ls.addPeri(smi, [sub_halo]) # adds pericenter events (see below) to each halo
```
## Containers 
There are three kinds of data containers: Event, Halo, and System. An Event (has several subclasses) indicates when something happens to a halo and contains specifications for how/when that event should be marked. A Halo object contains the data relevant to a single halo. A System contains methods that require interfacing between halos.
```python
from phalanx.viz.containers import System
sys = System([host_halo, sub_halo], spa['simulation']['box_size'] * 1e3) # convert box size to kpc/h
# adjust halo positions to be wrt the center of mass of the system
sys.setCoMOrigin() 
```

Phalanx handles periodic boundary conditions when constructing a `System`. Each
halo retains its untouched catalog positions alongside a PBC-normalized base
trajectory. Changing between simulation-, halo-, center-of-mass-, and custom
origins always rebuilds from that base, so coordinate transformations do not
accumulate.

### Missing reference halos

`HostView(system, host_id, missing="error")` and
`system.setHaloOrigin(host_id, missing="error")` check the selected window
when computing bounds, retrieving graphics or resampling. A shorter animation
can exclude missing snapshots. To check directly, use `system.checkOrigin(start, stop)`.

- `error` requires a live reference throughout the window.
- `mask` hides geometry where the reference is absent.
- `interpolate` fills bounded origin gaps linearly in simulation time, or
  snapshot index if no explicit time was supplied.
- `hold` uses the most recent known position. Leading gaps still raise an error.

Estimating a reference position does not change the halo's catalog lifetime.

# Step 2: How to Display it

## Scene
An assortment of scenes are provided for common use cases. Use the functions each scene provides to determine what aspects of the data should be shown. 

```python
from phalanx.viz.scenes import HostView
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

`setAnimSnap(start, stop)`, `setTjySnaps(start, stop)` and
`setDisplayRange(start, stop)` exclude the stop snapshot.
`setDisplaySnaps(first, last)` includes both endpoints, so
`setDisplaySnaps(5, 5)` displays just snapshot 5. A trajectory can stay
visible after its last point. Events require an actual live snapshot.

The default `gap_policy="preserve"` keeps missing snapshots and adjoining
intervals empty. Cumulative trails retain earlier segments without joining
across the gap. Choose `"bridge"` to interpolate between detections and
hold the previous live category, or `"error"` to reject internal lifetime
gaps in the requested window. This choice is independent of the origin policy.

Scenes can be resampled onto a denser time grid before graphics are added. This
is useful for smoother diagnostic animations. Interpolation must be done in physical
simulation time (`snap_t`).

```python
from phalanx.viz.interpolate import resampleScene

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

The lower-level resampleScene and addInset methods cannot be combined. Use the public Scene.inset callback for interpolated movies.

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
from phalanx.viz.export import export
export(hv, f'{host_id}_{halo_id}_hv')
```

# Step 4: Render
Create the animation
```python
from phalanx.viz.render_pv import render
render('2328507_1061_hv', 10, True, True)
```

## Validation and previews

After adding graphics and choosing the camera, inspect the scene before
writing a full animation. These examples use a scene containing snapshots
150 through 191.

```python
from phalanx import checkEnvironment

print(checkEnvironment())
report = hv.validate()
print(report)
report.require_valid()
hv.preview(165, max_size=512, path="snapshot.png")
hv.contact_sheet([150, 165, 180, 191], columns=2, path="sheet.png")
```

The report exposes `errors`, `warnings`, and `info` lists. Export automatically
rejects errors and emits warnings. Use `scene.validate(strict=True)` or
`export(scene, directory, strict=True)` to reject warnings too. Framing checks
estimate clipping for trajectories and spheres with static parallel cameras.
Inspect previews for perspective views, dynamic cameras, labels and insets.

Previews return Pillow images. Omit `path` to keep the image in memory.
Set `max_size=2048` for a larger still. The size is the longest edge in pixels,
rounded to even dimensions. Use scene indices, which are frame indices after
resampling. The same camera applies across all panels. Dynamic cameras also
load the two animation endpoints to preserve keyframe timing. Previews use
temporary geometry, Pillow and pvpython. They do not need FFmpeg.

`checkEnvironment()` reports module locations and executable paths. A missing
entry is `None`. It does not start ParaView or test graphics drivers.

## Safe reruns and independent encoding

```python
from phalanx.viz.export import export
from phalanx.viz.render_pv import encodeMovie, render, require_tools

require_tools("pvpython", "ffmpeg")
export(hv, "example")
render("example", fps=10, cleanup_frames=False)
encodeMovie("example", fps=20, movie_path="example/faster.mp4")
```

Use a dedicated directory for each scene. Export builds geometry, insets
and the frame manifest in a temporary sibling directory before swapping
them into place. This requires room for both versions. A successful export
replaces the prior geometry that a saved ParaView state may reference.
Keep the old directory intact if you need to reproduce that state.

ParaView writes new screenshots under `.rendering-*` until the sequence
is complete. A failed full render leaves partial frames there. FFmpeg
writes a temporary movie beside the destination and replaces the movie
only after success. Process failures raise `RenderError`. If encoding fails,
fix the cause and run `encodeMovie` on the same directory before re-exporting.
Use it only with the corresponding manifest and inset files. It keeps frames
by default. Full `render` cleans up frames by default after a successful encode.

## Status and styling

`makeStatus` compares original parent IDs across adjacent live snapshots.
For a one-snapshot subhalo phase it assigns 23. A parent switch takes
precedence over an imminent return to host status. Ghost classifications
take precedence, with 32 for a ghost switching parents. Use `Apo(snap)`
for known apocenters. Automatic SPARTA apocenter loading is unsupported.

`SubhaloView.colorByHalo()` applies to existing and future trajectories,
spheres and host-linked event markers. Apply individual overrides after
adding a graphic. Conflicting assignments to the same arrow style key
raise an error.
