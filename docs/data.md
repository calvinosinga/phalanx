# Data and timing

## From a catalog

Create one `Halo(hid, pos, redshift, time=..., alive=..., radius=...)` per track. Use a stable integer ID across snapshots. Align all halos on the same grid before constructing a System.

| Input | Convention |
| --- | --- |
| pos | N by 3 comoving coordinates |
| boxsize | Positive comoving length or three side lengths |
| radius | Physical radius at each snapshot, required for a boundary |
| redshift | N finite values above −1 |
| time | N strictly increasing times, required for interpolation |
| alive | N booleans. Supply this when missing entries have finite sentinels |

Keep one length unit throughout. For positions in comoving Mpc/h and radii in physical kpc/h, multiply positions and box size by 1000. The length_unit label records your choice. It does no conversion. Phalanx uses the scale factor for both camera and geometry. Unwrapping assumes motion under half a box per axis between detections, even across gaps.

For SPARTA/MORIA, load only the tracks and fields you need. Include mask_alive. Given an existing SMInterface called smi, use `from phalanx import from_sparta` and `halo = from_sparta(smi, halo_id, default_position="x_mor")` for a renamed position field. This adapter converts comoving Mpc/h to comoving kpc/h. Add catalog radii separately with `halo.addField("radius", radii)`.

## Missing hosts

With `origin=host_id`, the default missing policy raises an error if the origin is undefined in the window. Shorten the window or specify one of these choices.

- `missing="mask"` hides geometry when the origin is unavailable.
- `missing="interpolate"` estimates positions inside bounded gaps in time.
- `missing="hold"` keeps the last measured origin. It needs an earlier detection.

## Native times and rendered frames

A window of `start=2, stop=5, steps=3` shows samples 2, 3 and 4. They land on movie frames 0, 3 and 6 before pauses. The public API takes original array indices. Map simulation snapshot labels to those indices first.

Interpolated positions use linear segments in simulation time. Gaps in a track remain gaps. Equal numbers of frames per interval give uneven playback in physical time when catalog cadence varies. A pause repeats an existing image in the movie only.

## Insets

```python
scene.history(radial_velocity, ylabel="Radial velocity [km/s]")
```

Supply the full native series, including samples outside the window. Dots mark measurements and a vertical line tracks the displayed time. To add an estimated point, choose method="linear", "nearest", "previous" or pass a function taking (values, frame). Linear interpolation can hide extrema. Parent IDs and event counts typically need a step function. A scene with interpolation warns when its inset is attached.

For a custom inset, use the bracket indices even in sparse previews.

```python
def draw(ax, frame):
    parent = frame.sample(parent_ids, "previous")
    ax.set_axis_off()
    ax.text(.1, .5, f"Parent {parent}", color="white")

scene.inset(draw, size=(240, 100), location="upper_left")
```

Choose one inset per scene. The callback also receives frame.time, redshift, previous_snapshot, next_snapshot, fraction and original_times. At a measurement both indices coincide. Keep colors for differences distinct from individual trajectory colors.
