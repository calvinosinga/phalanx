"""Read-only scene diagnostics shared by previews and full exports."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

if __package__:
    from .graphics import Arrow, Line, Marker, Sphere
else:
    from graphics import Arrow, Line, Marker, Sphere


@dataclass
class ValidationReport:
    summary: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def __str__(self):
        lines = [self.summary]
        for level, items in (("ERROR", self.errors), ("WARNING", self.warnings), ("INFO", self.info)):
            lines.extend(f"{level}  {item}" for item in items)
        return "\n".join(lines)

    def require_valid(self, strict=False):
        if self.errors or (strict and self.warnings):
            raise ValueError(str(self))


def _check_framing(scene, report):
    """Compare visible centers and sphere extents with a static parallel camera."""
    cam = scene.camera
    if cam.missing_required() or cam.has_dynamic_tracks() or not cam.parallel_projection:
        return
    direction = cam.focus - cam.position
    right = np.cross(direction, cam.view_up)
    if np.linalg.norm(right) == 0:
        report.errors.append("Degenerate camera. Separate position and focus and choose a perpendicular view-up.")
        return
    if cam.parallel_scale is None or cam.view_size is None or min(cam.view_size) <= 0:
        return
    right /= np.linalg.norm(right)
    up = np.cross(right, direction / np.linalg.norm(direction))
    width, height = cam.view_size
    limits = float(cam.parallel_scale) * np.array([width / height, 1])
    for graphic in scene.graphics:
        if not isinstance(graphic, (Sphere, Line)):
            continue
        halo = graphic.halo
        mask = halo.alive & halo.origin_valid
        window = np.arange(len(mask))
        mask &= (window >= scene.start) & (window < scene.stop)
        if isinstance(graphic, Sphere):
            mask &= (window >= graphic.disp_start) & (window <= graphic.disp_stop)
            radius = halo.getDisplayRadius(scene.units)[mask, None]
        else:
            mask &= (window >= graphic.tjy_start) & (window < graphic.tjy_stop)
            radius = 0
        centers = halo.getDisplayPos(scene.units)[mask] - cam.focus
        extent = np.abs(centers @ np.column_stack((right, up))) + radius
        if np.any(extent > limits * (1 + 1e-7)):
            report.warnings.append(f"Camera may clip {graphic.getName()}. Increase parallel scale or use autoCam.")


def validate(scene):
    start, stop = scene.start, scene.stop
    report = ValidationReport(
        f"{type(scene).__name__} | {len(scene.sys.halos)} halos | [{start}, {stop}) | "
        f"{stop-start} frames | {scene.getCoordinateFrame().cosmological_scaling} | "
        f"{scene.sys.coordinate_frame.origin_type} origin"
    )
    try:
        scene.sys.checkOrigin(start, stop)
    except ValueError as exc:
        report.errors.append(str(exc))
    if not scene.graphics:
        report.errors.append("No graphics. Add a trajectory, marker or boundary before exporting.")
    camera = scene.camera
    if camera.missing_required():
        report.warnings.append("Camera is incomplete. Call scene.autoCam() or configure it manually.")
    for name in ("position", "focus", "view_up", "parallel_scale", "view_angle", "view_size"):
        value = getattr(camera, name)
        if value is None:
            continue
        values = np.asarray(value)
        if not np.isfinite(values).all():
            report.errors.append(f"Camera {name} contains non-finite values. Check the display bounds.")
        samples = values[:, -1] if values.ndim == 2 else values
        if name in ("parallel_scale", "view_size") and np.any(samples <= 0):
            report.errors.append(f"Camera {name} must be positive. Add padding or set it explicitly.")
    for item in scene.texts:
        if isinstance(item["text"], list) and len(item["text"]) != stop-start:
            report.errors.append("Text length differs from the scene. Add dynamic text after setting the window.")

    names, used, markers = set(), set(), set()
    for graphic in scene.graphics:
        name = graphic.getName()
        if not name or Path(name).name != name or name in (".", ".."):
            report.errors.append(f"Invalid graphic name {name!r}. Use a nonempty filename without a path.")
        if name in names:
            report.errors.append(f"Duplicate graphic name {name!r}. Assign a unique name with setName().")
        names.add(name)
        if hasattr(graphic, "hasLabel") and graphic.hasLabel():
            label = graphic.getLabel()
            if isinstance(label, list) and len(label) != stop-start:
                report.errors.append(f"{name} needs one label per frame. Rebuild labels after setting the window.")
        if isinstance(graphic, Arrow):
            used.update((graphic.halo_from.hid, graphic.halo_to.hid))
            if graphic.mask is None and graphic.disp_start is None:
                report.errors.append(f"{name} needs a display mask or display range.")
        halo = getattr(graphic, "halo", None)
        if halo is None:
            continue
        used.add(halo.hid)
        if len(halo.z) < stop:
            report.errors.append(f"{name} has insufficient snapshots. Match the scene timeline.")
            continue
        if isinstance(graphic, Marker):
            snap = graphic.event.getSnap()
            try:
                halo._checkSnap(snap)
            except ValueError:
                report.errors.append(f"{name} requires a live halo at snapshot {snap}. Check the event.")
                continue
            key = (snap, *halo.pos[snap])
            if key in markers:
                report.warnings.append(f"{name} overlaps another event at {snap}. Adjust marker sizes.")
            markers.add(key)
        if isinstance(graphic, Sphere):
            if not halo.hasField("radius"):
                report.errors.append(f"{name} needs a radius field. Load radii or remove the boundary.")
            else:
                radius = halo.getDisplayRadius(scene.units)
                visible = halo.alive & halo.origin_valid
                snaps = np.arange(len(visible))
                visible &= (snaps >= max(start, graphic.disp_start)) & (snaps < min(stop, graphic.disp_stop + 1))
                if not np.all(np.isfinite(radius[visible]) & (radius[visible] > 0)):
                    report.errors.append(f"{name} has invalid radii. Supply finite positive physical radii.")
        if isinstance(graphic, (Line, Marker, Sphere)):
            if graphic.disp_stop < start or graphic.disp_start >= stop:
                report.info.append(f"{name} is outside the animation window.")
    for halo in scene.sys.halos:
        live = np.flatnonzero(halo.alive[start:stop])
        if live.size and np.any(np.diff(live) > 1):
            report.warnings.append(f"Halo {halo.hid} has lifetime gaps. Check the interpolation gap policy.")
        if not live.size or halo.hid not in used:
            report.info.append(f"Halo {halo.hid} has no live samples or no graphics in this window.")
        for key in ("pid", "upid"):
            if halo.hasField(key):
                parents = halo.getField(key)[start:stop][live]
                absent = np.setdiff1d(parents[parents > 0], scene.sys.hids)
                if absent.size:
                    report.warnings.append(f"Halo {halo.hid} references missing {key} {absent.tolist()}. "
                                           "Include these halos if showing parent links.")
        outside = sum(not start <= e.snap < stop for e in halo.events)
        if outside:
            report.info.append(f"Halo {halo.hid} has {outside} events outside the selected window.")
    if not report.errors:
        _check_framing(scene, report)
    return report
