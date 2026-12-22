# Scene API

Import Halo, System and Scene from phalanx. The base package provides containers and environment diagnostics. Install the viz extra for Scene.

```python
scene = Scene(system, origin=None, missing="error", start=0, stop=None,
              steps=1, units="phy", background="#060b14")
```

A scene copies the system. Set the coordinate frame and sampling before adding graphics. Use units="com" for comoving display. See [data and timing](data.md) for conventions.

## Layers

| Call | Result |
| --- | --- |
| `scene.boundary(id, opacity=.15)` | Sphere scaled to the measured radius |
| `scene.locator(id, size=5)` | Moving dot of fixed radius in display units |
| `scene.trajectory(id, width=2, trail=6)` | Last six native intervals. Omit trail to accumulate from the window start |
| `scene.parent_arrows(id, field="pid")` | Link to a parent in the system. Negative IDs mean no parent. Use integer pid or upid for previous-sample interpolation |
| `scene.marker(id, snapshot, size=3)` | Stationary marker from that sample onward |

Use color names, RGB triples in [0, 1] or hex strings. Each call returns the underlying graphic. Inspect `scene.layers` by name. Duplicate layer names raise an error. To change an existing line, call its `setLineWidth(3.)` method.

## Framing and output

- `scene.camera.fit(padding=.1)` uses the principal axes of the visible system. Leave space for large illustrative markers.
- `scene.camera.orbital_plane(satellite, host)` fits a plane through the host using relative positions. A straight radial track cannot define a plane. Use fit instead.
- `scene.validate()` returns a report with errors and warnings. Use `report.require_valid(strict=True)` to reject warnings too.
- `scene.preview(snapshot, path="frame.png")` and `scene.contact_sheet([0, 5], path="sheet.png")` render selected images.
- `scene.pause(snapshot, seconds=1.)` sets additional hold time, rounded to whole frames.
- `scene.save_paraview("inspection")` returns the saved state path. See [interactive ParaView](paraview.md) for loading and playback.
- `scene.render("movie.mp4", fps=24)` stages a temporary export and replaces the movie after successful encoding. Temporary files disappear even on failure.
- `scene.export("cache")` keeps the geometry for debugging or a separate rendering run. Presentation pauses belong to the direct render call.

Use `scene.show_redshift()` for a time label. For animated camera tracks, independent encoding and specialized views, see the [lower-level API](advanced.md).
