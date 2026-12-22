"""Snapshot-oriented interface to the ParaView scene builder."""
import copy
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from matplotlib.colors import to_rgb

from .containers import Event
from .graphics import Arrow, Line, Marker, Sphere
from .interpolate import resampleScene
from .scenes import Scene as Builder


@dataclass(frozen=True)
class Frame:
    """Source indices bracket the displayed time, coinciding at measurements."""
    time: float
    redshift: float
    previous_snapshot: int
    next_snapshot: int
    fraction: float
    original_times: np.ndarray

    def sample(self, values, method="previous"):
        """Sample a native series. Custom methods receive (values, frame)."""
        values = np.asarray(values)
        if values.ndim == 0 or len(values) != len(self.original_times):
            raise ValueError("Supply one value per original snapshot")
        if callable(method):
            return method(values, self)
        a, b = values[self.previous_snapshot], values[self.next_snapshot]
        if method == "previous":
            return a
        if method == "nearest":
            return a if self.fraction < .5 else b
        if method == "linear":
            return (1 - self.fraction) * a + self.fraction * b
        raise ValueError("Choose previous, nearest, linear or a callable")


class Camera:
    def __init__(self, builder):
        self._builder = builder

    def fit(self, padding=.1):
        """Frame the full window along the system's principal axes."""
        if not np.isfinite(padding) or padding < 0:
            raise ValueError("padding must be finite and nonnegative")
        self._builder.autoCam(padding_frac=padding, overwrite=True)

    def orbital_plane(self, halo_id, host_id, padding=.1):
        """Look along the normal of the best-fit host-relative orbital plane."""
        s = self._builder
        a, b = (s.sys.getHalo(i) for i in (halo_id, host_id))
        valid = a.alive & b.alive & a.origin_valid & b.origin_valid
        valid[:s.start] = False
        valid[s.stop:] = False
        delta = (a.getDisplayPos(s.units) - b.getDisplayPos(s.units))[valid]
        if len(delta) < 2 or np.linalg.matrix_rank(delta) < 2:
            raise ValueError("Need two non-collinear host-relative positions")
        _, _, axes = np.linalg.svd(delta, full_matrices=len(delta) < 3)
        self.fit(padding)
        lo, hi = s.getViewBox()
        extent = np.linalg.norm(hi - lo) * (1 + 2 * padding)
        s.setCameraPosition(tuple((lo + hi) / 2 + extent * axes[-1]))
        s.setCameraViewUp(tuple(axes[0]))
        s.setCameraParallelScale(float(extent / 2))
        s.setViewSize((1., 1.))


class Scene:
    """Build a visualization using native, zero-based snapshot indices."""
    def __init__(self, system, *, origin=None, missing="error", start=0,
                 stop=None, steps=1, units="phy", background="#060b14"):
        if not isinstance(steps, Integral) or steps < 1:
            raise ValueError("steps must be a positive integer")
        s = Builder(system)
        self.times = system.getTime()
        self.times.setflags(write=False)
        s.setAnimSnap(start, len(self.times) if stop is None else stop)
        self.start, self.stop, self.steps = s.start, s.stop, int(steps)
        if origin is not None:
            s.sys.setHaloOrigin(origin, missing=missing)
        s.setUnits(units)
        s.setBackgroundColor(to_rgb(background))
        self._scene = resampleScene(s, steps_per_interval=steps) if steps > 1 else s
        self.camera = Camera(self._scene)
        self.layers = {}
        self._pauses = {}

    def _index(self, snap):
        if not isinstance(snap, Integral) or not self.start <= snap < self.stop:
            raise ValueError(f"Choose a snapshot in [{self.start}, {self.stop})")
        return self._scene.start + (snap - self.start) * self.steps

    def _add(self, graphic, color, opacity):
        key = graphic.getName()
        if key in self.layers:
            raise ValueError(f"Duplicate layer {key}")
        graphic.setColor(to_rgb(color))
        graphic.setOpacity(float(opacity))
        self._scene.addGraphic(graphic)
        self.layers[key] = graphic
        return graphic

    def trajectory(self, halo_id, *, color="white", width=2., trail=None, opacity=1.):
        """Trail length is measured in original snapshot intervals."""
        line = Line(self._scene.sys.getHalo(halo_id))
        line.setLineWidth(float(width))
        line.setDisplayRange(line.halo._first, self._scene.stop)
        line.tjy_start = max(line.tjy_start, self._scene.start)
        if trail is not None:
            if not isinstance(trail, Integral) or trail < 1:
                raise ValueError("trail must be a positive integer")
            line.trail_frames = trail * self.steps
        return self._add(line, color, opacity)

    def boundary(self, halo_id, *, color="white", opacity=.15):
        """Show the catalog radius."""
        return self._add(Sphere(self._scene.sys.getHalo(halo_id)), color, opacity)

    def locator(self, halo_id, *, size, color="white", opacity=1.):
        """Show a moving dot of constant display radius."""
        if not np.isfinite(size) or size <= 0:
            raise ValueError("size must be finite and positive")
        h = copy.copy(self._scene.sys.getHalo(halo_id))
        h.fields = h.fields.copy()
        h.addField("radius", size if self._scene.units == "phy" else size / (1 + h.z))
        return self._add(Sphere(h, name=f"locator_{halo_id}"), color, opacity)

    def parent_arrows(self, halo_id, *, field="pid", color="white", width=2.):
        """Connect a child to its current parent. Negative IDs mean no parent."""
        s = self._scene
        child = s.sys.getHalo(halo_id)
        parents = np.asarray(child.getField(field))
        if parents.shape != child.alive.shape or parents.dtype.kind not in "iu":
            raise ValueError("Parent IDs must be a one-dimensional integer series")
        visible = child.alive & child.origin_valid & (parents >= 0) & (parents != halo_id)
        visible[:s.start] = False
        visible[s.stop:] = False
        targets = [s.sys.getHalo(i) for i in np.unique(parents[visible])]
        arrows = []
        for target in targets:
            arrow = Arrow(child, target, name=f"parent_{halo_id}_{target.hid}_{field}")
            arrow.setDisplayMask(visible & (parents == target.hid))
            arrow.setNorm(s._getDefaultArrowSize())
            arrow.setLineWidth(float(width))
            arrows.append(self._add(arrow, color, 1.))
        return arrows

    def show_redshift(self, **options):
        """Display the redshift of the current frame."""
        self._scene.showRedshift(**options)

    def marker(self, halo_id, snapshot, *, size, color="gold", shape="sphere"):
        """Mark the event location from the specified snapshot onward."""
        g = Marker(self._scene.sys.getHalo(halo_id), Event(self._index(snapshot)))
        g.setSize(float(size))
        g.setShape(shape)
        g.setDisplayRange(g.event.snap, self._scene.stop)
        return self._add(g, color, 1.)

    def inset(self, draw, **options):
        """Install a single draw(ax, frame) callback."""
        def adapted(ax, raw):
            offset, remainder = divmod(raw.snapshot - self._scene.start, self.steps)
            left = self.start + offset
            draw(ax, Frame(raw.time, raw.redshift, left, left + int(remainder > 0),
                           remainder / self.steps, self.times))

        adapted.handles_interpolation = True
        self._scene.addInset(adapted, **options)
        if self.steps > 1:
            warnings.warn("Interpolated scene with inset. Check each quantity's sampling "
                          "method. Avoid interpolating IDs, counts or discrete events.",
                          UserWarning, stacklevel=2)

    def history(self, values, *, ylabel, method=None, color="gold", **options):
        """Plot measured points by default, optionally adding sampled values."""
        values = np.asarray(values)
        if values.shape != self.times.shape:
            raise ValueError("Expected one scalar per original snapshot")
        if method is not None and not callable(method) and method not in ("linear", "previous", "nearest"):
            raise ValueError("Choose linear, previous, nearest or a callable")

        def draw(ax, frame):
            window = slice(self.start, self.stop)
            ax.plot(self.times[window], values[window], ".", color=color)
            ax.axvline(frame.time, color="white", lw=1)
            if method is not None:
                ax.scatter(frame.time, frame.sample(values, method), color=color)
            ax.set(xlabel="Time", ylabel=ylabel)
            ax.tick_params(colors="white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.set_facecolor("#060b14")
        self.inset(draw, **options)

    def pause(self, snapshot, seconds=1.):
        """Add presentation time to a native snapshot in render()."""
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be positive and finite")
        self._pauses[self._index(snapshot) - self._scene.start] = float(seconds)

    def validate(self, strict=False):
        return self._scene.validate(strict=strict)

    def preview(self, snapshot, **kwargs):
        return self._scene.preview(self._index(snapshot), **kwargs)

    def contact_sheet(self, snapshots, **kwargs):
        return self._scene.contact_sheet([self._index(s) for s in snapshots], **kwargs)

    def export(self, directory, *, strict=False):
        from .export import export
        if self._scene.camera.missing_required():
            self.camera.fit()
        export(self._scene, directory, strict=strict)

    def save_paraview(self, directory, *, strict=False):
        """Write persistent geometry and a ParaView state without encoding a movie."""
        from . import render_pv
        render_pv.require_tools("pvpython")
        root = Path(directory).resolve()
        self.export(root, strict=strict)
        render_pv._run(["pvpython", render_pv.__file__, str(root), "--state-only"],
                       "ParaView state export", root)
        return root / "scene.pvsm"

    def render(self, path, *, fps=24):
        """Render directly to MP4 with temporary geometry."""
        from .render_pv import render
        with TemporaryDirectory(prefix="phalanx-") as tmp:
            self.export(tmp)
            render(tmp, fps, movie_path=Path(path), pauses=self._pauses)
        return Path(path)
