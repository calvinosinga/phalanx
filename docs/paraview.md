# Explore the animation in ParaView

An interactive scene is useful when a projected crossing looks like a close encounter. Pause at the crossing, rotate the camera, then step through the neighboring outputs to check whether the tracks actually meet.

## Save a scene from Python

Build a scene with the [first orbit](index.md) or the [catalog tutorial](tutorial.md). With ParaView's pvpython on PATH, run

```python
state = scene.save_paraview("inspection")
print(state)
```

This writes scene.pvsm and the time-dependent geometry under vtp/ in the chosen folder. It skips movie screenshots and encoding. Use a new folder for each version you want to keep. Exporting again replaces the geometry referenced by earlier states.

## Explore the system

1. Start ParaView and choose **File → Load State**. Select **inspection/scene.pvsm**. Use the original paths if the folder is still in place.
2. Press **Play**, pause, then step one frame at a time. The example timeline uses sample indices. With interpolation, the steps include generated frames.
3. Drag in the render view to rotate and scroll to zoom. Try looking along the orbital plane to check projected overlaps.
4. In the **Pipeline Browser**, toggle the eye beside a boundary, trail or arrow to isolate a track. Select a source and adjust its opacity in the display properties.
5. Choose **File → Save State** under a new name to keep the revised view.

Keep the whole export folder. The state references data files. After moving it, use the [ParaView state loader](https://docs.paraview.org/en/latest/UsersGuide/savingResults.html) to locate the files in the new vtp directory. Opening an individual PVD loads one time series without the assembled scene.

## Choose the output you need

| Python call | Result |
| --- | --- |
| `scene.save_paraview("inspection")` | Interactive scene with geometry, styles, camera and time steps |
| `scene.export("cache")` | Geometry and metadata for later processing |
| `scene.render("movie.mp4")` | Encoded movie using temporary files |

Matplotlib insets and pause durations are movie features. Text that the renderer updates per screenshot, such as redshift, stays fixed in the saved state. Use the movie when those annotations are essential.
