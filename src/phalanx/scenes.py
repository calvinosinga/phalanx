try:
    from .graphics import Graphic, Sphere, Line, Marker, Arrow
    from .containers import CoordinateFrame, Halo, Peri, System, Event
    from .specs import CameraSpec, Timeline
    from . import global_names as gn
except ImportError:
    from graphics import Graphic, Sphere, Line, Marker, Arrow
    from containers import CoordinateFrame, Halo, Peri, System, Event
    from specs import CameraSpec, Timeline
    import global_names as gn
from typing import Any, Hashable, List, Union, Optional, Dict, Mapping, Sequence, Tuple
import numpy as np
import copy
import warnings

def _toIterable(var):
    if isinstance(var, (list, tuple, set, np.ndarray)):
        return list(var)
    return [var]

class Scene:
    """
    Class that handles first how to view the data (camera settings, background, lighting, animation snapshots)
    and then what data/graphics get shown. 
    """
    def __init__(self, system : System) -> None:
        if len(system.halos) < 1:
            raise ValueError("system has no halos, nothing to show")
        self.sys = copy.deepcopy(system)
        self.graphics : List[Graphic] = []
        self._halo_colors = None
        self.timeline = Timeline.from_system(self.sys)

        # settings for how to display graphics
        self.units = gn._DEF_UNITS
        # leaving all graphics up permanently can cause the scene to look busy, allow for deletion after
        # halo death
        self.rm_graphics = False  

        # typed render state; dictionaries are created only for serialization
        self.camera = CameraSpec(parallel_projection=True)
        self.background_color = (0.0, 0.0, 0.0)
        self.setBackgroundColor((0, 0, 0)) # want black background for almost all scenes

        # text/legend display properties
        self.texts = []
        self.legend_font_size = 16
        self._inset = None
        self._is_interpolated = False
        return


    # --- Scene Property Methods ---
    @property
    def start(self):
        return self.timeline.start

    @property
    def stop(self):
        return self.timeline.stop

    def setAnimSnap(self, start, stop):
        """Select snapshots in [start, stop), excluding stop."""
        self.timeline = Timeline.from_system(self.sys, start, stop)
        return

    def setAnimToUnionLifetime(self, halo_ids=None):
        """Animate the union of the selected halo lifetimes."""
        halos = (
            self.sys.halos
            if halo_ids is None
            else [self.sys.getHalo(int(hid)) for hid in halo_ids]
        )
        if not halos:
            raise ValueError("at least one halo is required for a union lifetime")
        self.setAnimSnap(
            min(halo._first for halo in halos),
            max(halo._last for halo in halos),
        )
    
    # ---------------------------
    # Serialization to style.json
    # ---------------------------
    def getSceneProps(self) -> Dict:
        """
        Return dict to be serialized under _scene in style.json,
        including the scene-wide text specs under key 'text'.
        """
        props = {
            "start": int(self.start),
            "stop": int(self.stop),
            gn.BACKGROUND_COLOR: self.background_color,
            gn.LEGEND_FONT_SIZE: self.legend_font_size,
            "coordinate_frame": self.getCoordinateFrame().to_dict(),
        }
        props.update(self.camera.to_render_props())
        
        # turn scene properties into lists
        for k,v in props.items():
            if isinstance(v, np.ndarray):
                props[k] = v.tolist() # arrays are not serializable
        
        if self.texts:
            props["text"] = self.texts
        return props

    # ---------------------------
    # Overlays / legend API
    # ---------------------------
    def setLegendFontSize(self, font_size: int) -> None:
        """Set the scene-wide font size for graphic labels in the legend."""
        if isinstance(font_size, (bool, np.bool_)) or not isinstance(
            font_size, (int, np.integer)
        ):
            raise TypeError("legend font size must be an integer")
        if font_size <= 0:
            raise ValueError("legend font size must be positive")
        self.legend_font_size = int(font_size)

    def showRedshift(self,
                     fmt: str = 'z = %.2f',
                     color: tuple = (1.0, 1.0, 1.0),
                     font: int = 12,
                     position: List[float] = [0.05, 0.95]) -> None:
        """
        Create a dynamic scene-wide annotation for redshift.
        Produces a string per animation timestep [start:stop].
        """
        z = np.asarray(self.sys.getZ())
        z_slice = z[self.start:self.stop]
        # Support printf-style or str.format
        texts = []
        for val in z_slice:
            try:
                s = fmt % val
            except TypeError:
                s = fmt.format(val)
            texts.append(s)

        spec = {
            "text": texts,
            "color": list(color),
            "font": int(font),
            "position": list(position),
        }
        self.texts.append(spec)

    def addText(self,
                text: Union[str, List[str]],
                color: tuple = (1.0, 1.0, 1.0),
                font: int = 12,
                position: List[float] = [0.90, 0.95]) -> None:
        """
        Add an arbitrary scene-wide annotation (static string or list per frame).
        """
        if isinstance(text, list):
            # ensure it matches animation length if dynamic
            if len(text) != (self.stop - self.start):
                raise ValueError("Length of dynamic text must equal number of frames (stop-start).")
        self.texts.append({
            "text": text,
            "color": list(color),
            "font": int(font),
            "position": list(position),
        })

    def addInset(self, draw, *, size=(360, 240), location="lower_right", padding=24) -> None:
        """Add the scene's single frame-aligned Matplotlib inset."""
        if self._is_interpolated and not getattr(draw, "handles_interpolation", False):
            raise ValueError("2D insets are not compatible with interpolated scenes")
        if self._inset is not None:
            raise ValueError("phalanx currently supports only one inset per scene")
        try:
            from .insets import InsetSpec
        except ImportError:
            from insets import InsetSpec

        self._inset = InsetSpec(draw=draw, size=size, location=location, padding=padding)

    def addHistoryInset(
        self,
        y,
        x=None,
        *,
        title=None,
        xlabel=None,
        ylabel=None,
        xscale="linear",
        yscale="linear",
        xlim=None,
        ylim=None,
        xticks=None,
        yticks=None,
        grid=True,
        line_kwargs=None,
        marker_kwargs=None,
        size=(360, 240),
        location="lower_right",
        padding=24,
    ) -> None:
        """Add a cumulative history trace with fixed limits and ticks."""
        try:
            from .insets import HistoryInset
        except ImportError:
            from insets import HistoryInset

        draw = HistoryInset(
            self,
            y,
            x,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xscale=xscale,
            yscale=yscale,
            xlim=xlim,
            ylim=ylim,
            xticks=xticks,
            yticks=yticks,
            grid=grid,
            line_kwargs=line_kwargs,
            marker_kwargs=marker_kwargs,
        )
        self.addInset(draw, size=size, location=location, padding=padding)

    def getInset(self):
        """Return the configured inset specification, if any."""
        return self._inset

    # ---------------------------
    # Per-graphic labels from halo fields
    # ---------------------------
    def addFieldsToLabels(self,
                          fmt: str,
                          fields: Union[str, List[str]],
                          halo_ids: Optional[List[int]] = None) -> None:
        """
        Append formatted field values to each matching graphic's label.
        If any field is time-varying, a per-frame label list is created for that graphic.
        Positions will be auto-stacked in render step.
        """
        if isinstance(fields, str):
            field_list = [fields]
        else:
            field_list = list(fields)
        if not field_list:
            raise ValueError("fields must be a non-empty string or list of strings.")
        target_hids = self.sys.hids.tolist() if halo_ids is None else set(halo_ids)
        for g in self.graphics:
            halo = getattr(g, "halo", None)
            if halo is None:
                # graphics that don’t wrap a halo (e.g., Arrow) will reject via NotImplemented in graphic method
                continue
            if (halo.hid not in target_hids):
                continue
            if hasattr(g, "addFieldToLabel") and g.hasLabel():
                g.addFieldToLabel(fmt, field_list, start=self.start, stop=self.stop)
            else:
                warnings.warn(f"Skipping unlabeled graphic {g.getName()}. Call setLabel first.", stacklevel=2)

    # --- Basic camera controls ---

    def getCoordinateFrame(self) -> CoordinateFrame:
        """Return the system frame expressed using this scene's scaling."""
        scaling = "physical" if self.units == "phy" else "comoving"
        return self.sys.coordinate_frame.with_scaling(scaling)

    def align_camera_to(
        self,
        reference: "Scene",
        *,
        on_coordinate_mismatch: str = "warn",
    ) -> None:
        """Use another scene's camera after validating frame synchronization."""
        policies = {"error", "warn", "ignore"}
        if on_coordinate_mismatch not in policies:
            raise ValueError(
                "on_coordinate_mismatch must be one of "
                f"{sorted(policies)}, got {on_coordinate_mismatch!r}"
            )
        if not isinstance(reference, Scene):
            raise TypeError(
                "camera reference must be a Scene, "
                f"got {type(reference).__name__}"
            )
        missing = reference.camera.missing_required()
        if missing:
            raise ValueError(
                "reference scene camera is not fully configured; "
                f"missing {list(missing)}"
            )

        reference.timeline.assert_same_frames(self.timeline)
        differences = reference.getCoordinateFrame().differences(
            self.getCoordinateFrame()
        )
        if differences and on_coordinate_mismatch != "ignore":
            details = ", ".join(
                f"{key}: {left!r} != {right!r}"
                for key, (left, right) in differences.items()
            )
            message = f"coordinate frames do not match ({details})"
            if on_coordinate_mismatch == "error":
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=2)
        self.camera = reference.camera.copy()

    @staticmethod
    def align_cameras(
        reference: "Scene",
        *targets: "Scene",
        on_coordinate_mismatch: str = "warn",
    ) -> None:
        """Align one or more target scenes to a reference camera."""
        if not isinstance(reference, Scene):
            raise TypeError("camera reference must be a Scene")
        for target in targets:
            target.align_camera_to(
                reference,
                on_coordinate_mismatch=on_coordinate_mismatch,
            )

    def setBackgroundColor(self, color):
        """
        Set the scene background color.
        Expects a tuple or list of 3 floats (RGB, 0–1).
        """
        if (isinstance(color, (tuple, list)) and len(color) == 3 
            and all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in color)):
            self.background_color = tuple(float(c) for c in color)
        else:
            raise ValueError("Background color must be a tuple/list of 3 floats in [0,1].")
        return
    
    def setCameraPosition(self, pos: np.ndarray) -> None:
        """
        Accepts:
          - static: np.ndarray of shape (3,), or list/tuple of length 3
          - dynamic: np.ndarray of shape (N, 4) [[t, x, y, z], ...],
                     or list of lists with 4 numbers each
        Stores a NumPy array in the scene's CameraSpec.
        """
        key = gn.CAM_POS

        if isinstance(pos, np.ndarray):
            if pos.ndim == 1 and pos.shape == (3,):
                arr = pos.astype(float, copy=False)
            elif pos.ndim == 2 and pos.shape[1] == 4:
                arr = pos.astype(float, copy=False)
            else:
                raise ValueError("Camera position ndarray must be shape (3,) or (N,4) for dynamic.")
        elif isinstance(pos, (list, tuple)):
            # list/tuple → prefer converting to ndarray
            if len(pos) == 3 and all(isinstance(v, (int, float)) for v in pos):
                arr = np.asarray(pos, dtype=float)
            elif len(pos) > 0 and isinstance(pos[0], (list, tuple)):
                if not all(len(e) == 4 and all(isinstance(v, (int, float)) for v in e) for e in pos):
                    raise ValueError("Dynamic camera position must be [[t, x, y, z], ...].")
                arr = np.asarray(pos, dtype=float)
            else:
                raise ValueError("Camera position must be (3,) or [[t, x, y, z], ...].")
        else:
            raise TypeError("Unsupported type for camera position.")

        self.camera.position = arr.copy()

    def setCameraFocusPoint(self, foc: np.ndarray) -> None:
        """
        static: (3,)
        dynamic: (N,4) [[t, fx, fy, fz], ...]
        """
        key = gn.CAM_FOC

        if isinstance(foc, np.ndarray):
            if foc.ndim == 1 and foc.shape == (3,):
                arr = foc.astype(float, copy=False)
            elif foc.ndim == 2 and foc.shape[1] == 4:
                arr = foc.astype(float, copy=False)
            else:
                raise ValueError("Camera focus ndarray must be shape (3,) or (N,4).")
        elif isinstance(foc, (list, tuple)):
            if len(foc) == 3 and all(isinstance(v, (int, float)) for v in foc):
                arr = np.asarray(foc, dtype=float)
            elif len(foc) > 0 and isinstance(foc[0], (list, tuple)):
                if not all(len(e) == 4 and all(isinstance(v, (int, float)) for v in e) for e in foc):
                    raise ValueError("Dynamic camera focus must be [[t, fx, fy, fz], ...].")
                arr = np.asarray(foc, dtype=float)
            else:
                raise ValueError("Camera focus must be (3,) or [[t, fx, fy, fz], ...].")
        else:
            raise TypeError("Unsupported type for camera focus.")

        self.camera.focus = arr.copy()

    def setCameraViewUp(self, up : np.ndarray) -> None:
        """
        static: (3,)
        dynamic: (N,4) [[t, ux, uy, uz], ...]
        """
        key = gn.CAM_UP

        if isinstance(up, np.ndarray):
            if up.ndim == 1 and up.shape == (3,):
                arr = up.astype(float, copy=False)
            elif up.ndim == 2 and up.shape[1] == 4:
                arr = up.astype(float, copy=False)
            else:
                raise ValueError("Camera view-up ndarray must be shape (3,) or (N,4).")
        elif isinstance(up, (list, tuple)):
            if len(up) == 3 and all(isinstance(v, (int, float)) for v in up):
                arr = np.asarray(up, dtype=float)
            elif len(up) > 0 and isinstance(up[0], (list, tuple)):
                if not all(len(e) == 4 and all(isinstance(v, (int, float)) for v in e) for e in up):
                    raise ValueError("Dynamic camera view-up must be [[t, ux, uy, uz], ...].")
                arr = np.asarray(up, dtype=float)
            else:
                raise ValueError("Camera view-up must be (3,) or [[t, ux, uy, uz], ...].")
        else:
            raise TypeError("Unsupported type for camera view-up.")

        self.camera.view_up = arr.copy()

    def setCameraParallelScale(self, scale: np.ndarray) -> None:
        """
        static: scalar or ndarray shape (1,)
        dynamic: (N,2) [[t, scale], ...]
        """
        key = gn.CAM_ZOOM

        if isinstance(scale, np.ndarray):
            if scale.ndim == 0 or (scale.ndim == 1 and scale.size == 1):
                arr = np.asarray(float(scale), dtype=float)
            elif scale.ndim == 2 and scale.shape[1] == 2:
                arr = scale.astype(float, copy=False)
            else:
                raise ValueError("Parallel scale ndarray must be scalar-like or shape (N,2).")
        elif isinstance(scale, (int, float)):
            arr = np.asarray(float(scale), dtype=float)
        elif isinstance(scale, (list, tuple)):
            if len(scale) > 0 and isinstance(scale[0], (list, tuple)):
                if not all(len(e) == 2 and all(isinstance(v, (int, float)) for v in e) for e in scale):
                    raise ValueError("Dynamic parallel scale must be [[t, scale], ...].")
                arr = np.asarray(scale, dtype=float)
            elif len(scale) == 1 and isinstance(scale[0], (int, float)):
                arr = np.asarray(float(scale[0]), dtype=float)
            else:
                raise ValueError("Parallel scale must be scalar-like or [[t, scale], ...].")
        else:
            raise TypeError("Unsupported type for parallel scale.")

        self.camera.parallel_scale = arr.copy()

    def setCameraViewAngle(self, angle: np.ndarray) -> None:
        """
        Note that this will almost always not be used - for parallel perspective, use the zoom feature
        static: scalar or ndarray shape (1,)
        dynamic: (N,2) [[t, view_angle_degrees], ...]
        """
        key = gn.CAM_ANGLE  # gn.CAM_ANGLE or "camera_view_angle"

        if isinstance(angle, np.ndarray):
            if angle.ndim == 0 or (angle.ndim == 1 and angle.size == 1):
                arr = np.asarray(float(angle), dtype=float)
            elif angle.ndim == 2 and angle.shape[1] == 2:
                arr = angle.astype(float, copy=False)
            else:
                raise ValueError("View angle ndarray must be scalar-like or shape (N,2).")
        elif isinstance(angle, (int, float)):
            arr = np.asarray(float(angle), dtype=float)
        elif isinstance(angle, (list, tuple)):
            if len(angle) > 0 and isinstance(angle[0], (list, tuple)):
                if not all(len(e) == 2 and all(isinstance(v, (int, float)) for v in e) for e in angle):
                    raise ValueError("Dynamic view angle must be [[t, degrees], ...].")
                arr = np.asarray(angle, dtype=float)
            elif len(angle) == 1 and isinstance(angle[0], (int, float)):
                arr = np.asarray(float(angle[0]), dtype=float)
            else:
                raise ValueError("View angle must be scalar-like or [[t, degrees], ...].")
        else:
            raise TypeError("Unsupported type for view angle.")

        self.camera.view_angle = arr.copy()

    def setCameraParallelProjection(self, flag):
        """
        Set camera projection mode: True (parallel) or False (perspective).
        """
        if isinstance(flag, bool):
            self.camera.parallel_projection = flag
        else:
            raise ValueError("Camera parallel projection must be a boolean.")
        return
    
    def setViewSize(self, size):
        if (isinstance(size, (tuple, list)) and len(size) == 2
                and all(isinstance(x, (int, float)) for x in size)):
            self.camera.view_size = tuple(float(value) for value in size)
        else:
            raise ValueError("View size must be tuple/list of 2 numbers.")

    def getViewBox(self): # we default to using system's view box
        self.sys.checkOrigin(self.start, self.stop)
        return self.sys._getRange(self.start, self.stop, self.units)

    # --- Complex Camera Controls ---
    def autoCam(self, padding_frac: float = 0.0, overwrite = False) -> None:
        """
        Pick a camera whose screen plane is spanned by the two PCA axes of
        greatest variance and that tightly encloses every halo, with padding.
        If the user has already set a camera property, we do not overwrite
        their settings.
        """
        mins, maxs = self.getViewBox()
        # 1) Data-driven axes ---------------------------------------------------
        viewDir, viewUp = self.sys._findOptAxis(self.units, slice(self.start, self.stop))        # unit vectors
        right   = np.cross(viewUp, viewDir)              # second in-plane axis

        # 2) Gather the eight AABB corners ------------------------------------
        if not (np.all(np.isfinite(mins)) and np.all(np.isfinite(maxs))):
            raise RuntimeError(
                f"Cannot auto-place camera for snapshots {self.start}:{self.stop}: "
                "view box contains non-finite values."
            )
        corners = np.array([[x, y, z]                    # 8 combinations
                            for x in (mins[0], maxs[0])
                            for y in (mins[1], maxs[1])
                            for z in (mins[2], maxs[2])])

        center = (mins + maxs) / 2.0
        pad    = padding_frac * (maxs - mins).max()

        # 3) Project the corners into the new camera basis --------------------
        # screen plane axes: right (X), viewUp (Y)
        proj_2d = (corners - center) @ np.vstack([right, viewUp]).T  # (8×2)
        width, height = np.ptp(proj_2d, axis=0)               # extents in plane
        width  += 2 * pad
        height += 2 * pad
        parallel_scale = height / 2.0                     # ParaView definition

        # depth along viewDir to avoid near-plane clipping
        depth_extent = np.ptp(np.dot(corners - center, viewDir))
        distance     = depth_extent / 2.0 + pad
        cam_pos      = center + viewDir * distance        # absolute 3-vector
        camera_values = np.concatenate(
            [
                np.asarray(center, dtype=float),
                np.asarray(cam_pos, dtype=float),
                np.asarray(viewUp, dtype=float),
                np.asarray([parallel_scale, width, height], dtype=float),
            ]
        )
        if not np.all(np.isfinite(camera_values)):
            raise RuntimeError(
                f"Cannot auto-place camera for snapshots {self.start}:{self.stop}: "
                "computed camera contains non-finite values."
            )

        # 4) Commit camera & view size ----------------------------------------
        if self.camera.focus is None or overwrite:
            self.setCameraFocusPoint(tuple(center))
        if self.camera.position is None or overwrite:
            self.setCameraPosition(tuple(cam_pos))
        if self.camera.view_up is None or overwrite:
            self.setCameraViewUp(tuple(viewUp))
        if self.camera.parallel_scale is None or overwrite:
            self.setCameraParallelScale(parallel_scale)
        if self.camera.view_size is None or overwrite:
            self.setViewSize((width, height))



    # --- Phase 2 (Graphic creation/manipulation) ---
    
    def validate(self, strict=False):
        """Collect diagnostics without writing files. Strict mode raises on warnings too."""
        if __package__:
            from .validation import validate
        else:
            from validation import validate
        report = validate(self)
        if strict:
            report.require_valid(strict=True)
        return report

    def preview(self, snap, *, max_size=512, path=None):
        """Return a Pillow image of one scene snapshot and optionally save it."""
        if __package__:
            from .preview import snapshots
        else:
            from preview import snapshots
        image, = snapshots(self, [snap], max_size)
        if path is not None:
            image.save(path)
        return image

    def contact_sheet(self, snaps, *, columns=3, max_size=512, path=None):
        """Render selected snapshots with a common camera and snapshot labels."""
        if __package__:
            from .preview import contact_sheet
        else:
            from preview import contact_sheet
        return contact_sheet(self, snaps, columns, max_size, path)

    def getGraphics(self) -> List[Graphic]:
        self.sys.checkOrigin(self.start, self.stop)
        return self.graphics
    
    def addGraphic(self, graphic) -> None:
        graphic.setUnits(self.units)
        if self.rm_graphics and isinstance(graphic, (Marker, Sphere, Line)):
            death_snap = graphic.halo._last
            # only adjust if the graphic stays after death or appears before death
            if (graphic.disp_stop >= death_snap) and (graphic.disp_start < death_snap):
                graphic.setDisplayRange(graphic.disp_start, death_snap)
        if self._halo_colors is not None:
            self._apply_halo_color(graphic)
        self.graphics.append(graphic)
        return
    
    def addEvents(self):
        for h in self.sys.halos:
            events = h.getEvents()
            for ev in events:
                m = Marker(h, ev)
                ds = ev.def_style
                m.setStyle(ev.def_style)
                if gn.SIZE not in ds:
                    m.setSize(self._getDefaultPointSize())
                else:
                    m.setSize(ds[gn.SIZE])
                m.setDisplayRange(ev.getSnap(), self.stop)
                self.addGraphic(m)

        return

    
    def addTjy(self, halo_id) -> Line:
        halo = self.sys.getHalo(halo_id)
        traj = Line(halo)
        # default: only show tjy when halo exists, but keep path until anim ends
        traj.setDisplayRange(halo._first, self.stop)
        self.addGraphic(traj)
        return traj
    
    def addSphere(self, halo_id) -> Sphere:
        halo = self.sys.getHalo(halo_id)
        sphere = Sphere(halo)
        self.addGraphic(sphere)
        return sphere

    def showBoundaries(self, halo_ids):
        """Show translucent spherical boundaries for selected halos."""
        spheres = []
        for halo_id in _toIterable(halo_ids):
            sphere = self.addSphere(halo_id)
            sphere.setOpacity(0.1)
            spheres.append(sphere)
        return spheres
    

    def addSegment(self, halo_id, start, stop):
        halo = self.sys.getHalo(halo_id)
        seg = Line(halo)
        seg.setTjySnaps(start, stop)
        seg.setDisplayRange(start, self.stop)
        seg.setName(f"{seg.getName()}_{start}_{stop}")
        self.addGraphic(seg)
        return seg

    def showTjyByState(
        self,
        halo_id: int,
        states: Sequence[Hashable],
        styles: Mapping[Hashable, Mapping[str, Any]],
        *,
        name_prefix: str = "state",
    ) -> List[Graphic]:
        """Draw a halo trajectory as snapshot-aligned categorical segments.

        Only snapshots inside the scene range where the halo is alive are
        considered. Adjacent line segments share their boundary point so the
        trajectory remains continuous, while gaps in the halo's alive mask are
        never bridged.
        """
        halo = self.sys.getHalo(halo_id)
        if isinstance(states, np.ndarray) and states.ndim != 1:
            raise ValueError("states must be a one-dimensional category array")
        try:
            state_values = list(states)
        except TypeError as exc:
            raise ValueError("states must be a one-dimensional category array") from exc
        if len(state_values) != len(halo.z):
            raise ValueError(
                f"states must have one entry per snapshot ({len(halo.z)}), "
                f"got {len(state_values)}"
            )

        window = np.zeros(len(halo.z), dtype=bool)
        window[max(0, self.start):min(len(window), self.stop)] = True
        visible_snaps = np.flatnonzero(window & halo.getAlive())
        if visible_snaps.size == 0:
            return []

        for snap in visible_snaps:
            category = state_values[int(snap)]
            try:
                hash(category)
            except TypeError as exc:
                raise ValueError(
                    f"state at snapshot {snap} is not a hashable scalar category"
                ) from exc
            if category not in styles:
                raise ValueError(
                    f"no style is defined for trajectory state {category!r} "
                    f"at snapshot {snap}"
                )

        runs = []
        run_start = int(visible_snaps[0])
        previous_snap = run_start
        run_category = state_values[run_start]
        for snap_value in visible_snaps[1:]:
            snap = int(snap_value)
            category = state_values[snap]
            if snap != previous_snap + 1 or category != run_category:
                runs.append((run_start, previous_snap + 1, run_category))
                run_start = snap
                run_category = category
            previous_snap = snap
        runs.append((run_start, previous_snap + 1, run_category))

        existing_names = {graphic.getName() for graphic in self.graphics}

        def unique_name(base: str) -> str:
            name = base
            suffix = 1
            while name in existing_names:
                name = f"{base}_{suffix}"
                suffix += 1
            existing_names.add(name)
            return name

        def category_name(category: Hashable) -> str:
            cleaned = "".join(
                char if char.isalnum() else "_" for char in str(category)
            ).strip("_")
            return cleaned or "category"

        created = []
        safe_prefix = category_name(name_prefix)
        previous_extended_forward = False
        for run_idx, (start, stop, category) in enumerate(runs):
            style = dict(styles[category])
            name_stub = (
                f"{halo_id}_{safe_prefix}_{category_name(category)}_{run_idx}"
            )
            previous_is_adjacent = run_idx > 0 and runs[run_idx - 1][1] == start
            next_is_adjacent = (
                run_idx + 1 < len(runs) and runs[run_idx + 1][0] == stop
            )
            tjy_start = (
                start - 1
                if previous_is_adjacent and not previous_extended_forward
                else start
            )
            tjy_stop = stop
            extended_forward = False
            if tjy_stop - tjy_start == 1 and next_is_adjacent:
                # A single point has no drawable line geometry. Give a
                # boundary singleton the outgoing edge; the following run
                # starts at the shared endpoint so the edge is not duplicated.
                tjy_stop += 1
                extended_forward = True

            if tjy_stop - tjy_start == 1:
                # No adjacent alive snapshot exists, so drawing a line would
                # bridge a genuine lifetime gap. Preserve the isolated state
                # as a point instead.
                event = Event(start, f"{safe_prefix}_{category_name(category)}")
                marker = Marker(
                    halo,
                    event,
                    name=unique_name(f"marker_{name_stub}"),
                )
                marker_style = {
                    key: value
                    for key, value in style.items()
                    if key in {gn.COLOR, gn.OPACITY, gn.LABEL, gn.SHAPE}
                }
                marker_style.setdefault(gn.SHAPE, "sphere")
                marker.setStyle(marker_style)
                marker.setSize(style.get(gn.SIZE, self._getDefaultPointSize()))
                marker.setDisplayRange(start, self.stop)
                self.addGraphic(marker)
                created.append(marker)
                previous_extended_forward = False
                continue

            line = Line(halo, name=unique_name(f"line_{name_stub}"))
            line.setTjySnaps(tjy_start, tjy_stop)
            line.setDisplayRange(start, self.stop)
            line_style = {
                key: value
                for key, value in style.items()
                if key in {
                    gn.COLOR,
                    gn.OPACITY,
                    gn.LABEL,
                    gn.LSTYLE,
                    gn.LWIDTH,
                }
            }
            line.setStyle(line_style)
            if gn.SHOW_POINTS in style:
                line.setShowPoints(style[gn.SHOW_POINTS])
            self.addGraphic(line)
            created.append(line)
            previous_extended_forward = extended_forward

        return created
    
    def addParentArrows(self, halo_id, pid_key = gn.UPID) -> List[Arrow]:
        halo = self.sys.getHalo(halo_id)
        pids = halo.getField(pid_key)
        has_parent = pids > 0
        unq_pids = np.unique(pids[has_parent])
        arr_list = []
        for up in unq_pids:
            phalo = self.sys.getHalo(up)
            arrow = Arrow(halo, phalo)
            arrow.setDisplayMask(pids == up)
            default_name = arrow.getName()
            arrow.setName(default_name + '_' + pid_key)
            arrow.setNorm(self._getDefaultArrowSize())
            arr_list.append(arrow)
            self.addGraphic(arrow)

        return arr_list
    
    def createDeathEvents(self):
        self.sys._createDeathEvents(self.stop)
    
    def _getDefaultPointSize(self):
        mins, maxs = self.getViewBox()
        spans = maxs - mins            # [dx, dy, dz]
        # rank axes by span: [smallest, middle, largest]
        large_ax = np.max(spans)

        return 0.005 * large_ax
    
    def _getDefaultArrowSize(self):
        mins, maxs = self.getViewBox()
        spans = maxs - mins            # [dx, dy, dz]
        # rank axes by span: [smallest, middle, largest]
        large_ax = np.max(spans)

        return 0.02 * large_ax
    
    def deleteGraphicsAfterDeath(self):

        
        self.rm_graphics = True
        for gph in self.graphics:
            # by default, arrows are not drawn when halo dies
            # only need to rm lines, markers and spheres
            if isinstance(gph, (Marker, Sphere, Line)):
                death_snap = gph.halo._last
                gph.setDisplayRange(gph.disp_start, min(death_snap, gph.disp_stop + 1))

        return

    def setUnits(self, utype):
        # save setting for future graphics
        allowed_units = ['phy', 'com']
        if utype in allowed_units:
            self.units = utype
        else:
            raise ValueError(f"{utype} is not allowed unit type ({allowed_units}).")
        # set the units of all previously made graphics
        for gph in self.graphics:
            gph.setUnits(utype)
        return


class HostView(Scene):
    """
    For scenes that involve following a single host/satellites system. Methods are provided to give
    special treatment to the host.
    """
    def __init__(self, system: System, pov_id: int, *, missing="error"):
        super().__init__(system)
        self.pov = self.sys.getHalo(pov_id)
        self.setAnimSnap(self.pov._first, self.pov._last)
        self.sys.setHaloOrigin(self.pov.hid, missing=missing)
        return

    def showHostBoundary(self):
        sphere = self.addSphere(self.pov.hid)
        sphere.setOpacity(0.3)
        return
    
    def showOrigin(self, org_size : float = 0.2):
        """_summary_

        Args:
            org_size (float, optional): size of origin marker, expressed as fraction of
             default calculated by the system. Defaults to 0.2.
        """
        org = Event(self.pov._first, "origin")
        org.def_style = {
            gn.COLOR: (1, 1, 1), # WHITE
            gn.SHAPE: 'sphere',
            gn.SIZE: self._getDefaultPointSize() * org_size
        }
        self.pov.addEvent(org)
        return

    def showTjys(self):
        # show tjys of all halos not pov
        for id_i in self.sys.hids:
            if id_i == self.pov.hid:
                continue
            self.addTjy(id_i)
        return
    
    def showTjyByStatus(self, host_color=None, sub_color=None,
                        alt_sub_color=None, do_ghost=False):
        """
        Draws trajectories of all halos except pov, coloring by host/sub/alt_sub status,
        and optionally applies ghost style overlay (dashed) if status >= 30.
        Single-snapshot segments get a Marker instead of a line (except ghost-only).
        """
        
        if host_color is None:
            host_color = (0.2, 0.4, 1.0)      # medium blue
        if sub_color is None:
            sub_color = (1.0, 0.2, 0.2)       # red
        if alt_sub_color is None:
            alt_sub_color = (1.0, 0.75, 0.79) # pink

        pov_id = self.pov.hid
        for hid in self.sys.hids:
            if hid == pov_id:
                continue

            halo = self.sys.getHalo(hid)
            categories = np.empty(len(halo.z), dtype=object)
            for snap, pid_val in enumerate(halo.pid):
                if pid_val == -1:
                    category = "host"
                elif pid_val == pov_id:
                    category = "sub"
                elif pid_val > 0:
                    category = "alt_sub"
                else:
                    category = "unknown"
                if do_ghost and halo.status[snap] >= 30:
                    category += "_ghost"
                categories[snap] = category

            colors = {
                "host": host_color,
                "sub": sub_color,
                "alt_sub": alt_sub_color,
                "unknown": (1, 1, 1),
            }
            styles = {}
            for category, color in colors.items():
                styles[category] = {gn.COLOR: color, gn.LABEL: category}
                styles[f"{category}_ghost"] = {
                    gn.COLOR: color,
                    gn.LABEL: category,
                    gn.LSTYLE: "dashed",
                }

            graphics = self.showTjyByState(
                int(hid),
                categories,
                styles,
                name_prefix="status",
            )
            # Historically this helper only labeled singleton markers.
            for graphic in graphics:
                if isinstance(graphic, Line):
                    graphic.styles.pop(gn.LABEL, None)
        return
   


class TrackHost(HostView):
    """Host view whose camera follows the host trajectory."""

    def __init__(self, system, pov_id, *, missing="error"):
        self.method = "cam"
        super().__init__(system, pov_id, missing=missing)
        self.autoCam(overwrite=True)
        self._update_camera_track()

    def _update_camera_track(self):
        alive = self.pov.getAlive()
        snaps = np.arange(len(alive))[alive]
        pos = self.pov.getDisplayPos(self.units)[alive]
        view_up = np.asarray(self.camera.view_up, dtype=float)
        if view_up.shape != (3,):
            raise ValueError("TrackHost requires a static camera view-up vector")
        offset = np.repeat(
            (view_up * self.sys.boxsize / 2).reshape(1, 3),
            snaps.size,
            axis=0,
        )
        camera_focus = np.hstack((snaps.reshape(-1, 1), pos))
        camera_position = camera_focus.copy()
        camera_position[:, 1:] += offset
        self.setCameraPosition(camera_position)
        self.setCameraFocusPoint(camera_focus)

    def setUnits(self, utype):
        super().setUnits(utype)
        if self.camera.view_up is not None:
            self._update_camera_track()

    def setCameraViewUp(self, up: np.ndarray) -> None:
        super().setCameraViewUp(up)
        if hasattr(self, "pov") and self.method == "cam":
            self._update_camera_track()

    
class MultiView(Scene):
    """
    For scenes that involve following multiple halos. This is usually intended to 
    assess mergers or interactions between multi-level host-sub systems.
    """
    def __init__(self, system: System):
        super().__init__(system)

        
    def showTjys(self):
        for h in self.sys.halos:
            self.addTjy(h.hid)
        return
    
    
class SubhaloView(Scene):
    """
    For following relationships/interactions of a single subhalo
    """
    def __init__(self, system: System, pov_id:int):
        super().__init__(system)
        self.pov = self.sys.getHalo(pov_id)
        self.astyles = []
        self.setAnimSnap(self.pov._first, self.pov._last)
        return
    
    def setArrowTypeStyle(self, pid_keys, astyle=None, **kwargs):
        if isinstance(pid_keys, str):
            pid_keys = [pid_keys]
        style = copy.deepcopy(astyle or {})
        for keys, existing in [*self.astyles, (pid_keys, style)]:
            if set(keys).intersection(pid_keys):
                for key, value in {**style, **kwargs}.items():
                    if key in existing and not np.array_equal(existing[key], value):
                        raise ValueError(f"Conflicting arrow style {key} for {pid_keys}")
        style.update(kwargs)
        self.astyles.append((pid_keys, style))
        return
    
    def addParentArrows(self, pid_key):
        style = {}
        for ar in self.astyles:
            if pid_key in ar[0]:
                style.update(ar[1])
        arrows = super().addParentArrows(self.pov.hid, pid_key)
        for arr in arrows:
            arr.setStyle(style)
        return arrows

    # --- Methods for applying styles to Traj ---
    def showTjys(self, show_sub = True, id_label = False):
        for h in self.sys.halos:
            if not show_sub and h.hid == self.pov.hid:
                continue
            tjy = self.addTjy(h.hid)
            if id_label:
                tjy.setLabel(f"{h.hid}")
        return
    

    def colorByHalo(self):
        """Apply stable colors to current and subsequently added halo graphics."""
        self._halo_colors = {self.pov.hid: (1, 1, 1)}
        for graphic in self.graphics:
            self._apply_halo_color(graphic)

    def _apply_halo_color(self, graphic):
        if isinstance(graphic, (Line, Sphere)):
            hid = graphic.halo.hid
        elif isinstance(graphic, Marker) and hasattr(graphic.event, "host_id"):
            hid = graphic.event.host_id
        else:
            return
        if hid not in self._halo_colors:
            index = (len(self._halo_colors) - 1) % len(gn.COLOR_CYCLE)
            self._halo_colors[hid] = gn.COLOR_CYCLE[index]
        graphic.setColor(self._halo_colors[hid])

    def showParentDif(self,
                fid_key,
                alt_key,
                agree_col = (1, 1, 1),
                agree_lab = 'Agree',
                host_to_sub_col = (0, 0, 1),
                host_to_sub_lab = 'Host -> Subhalo',
                sub_to_host_col = (1, 0, 0),
                sub_to_host_lab = 'Subhalo -> Host',
                dif_parent_col = (0, 1, 0),
                dif_parent_lab = 'Parent Dif'
            ):

        h = self.pov
        fid_pids = h.getField(fid_key)
        alt_pids = h.getField(alt_key)
        fid_sub = fid_pids > 0
        alt_sub = alt_pids > 0
        same = fid_pids == alt_pids
        hts_mask = (~fid_sub & alt_sub)
        sth_mask = (fid_sub & ~alt_sub)
        dp_mask = (fid_sub & alt_sub & ~same)
        categories = np.zeros(len(h.z), dtype=int)
        categories[hts_mask] = 1
        categories[sth_mask] = 2
        categories[dp_mask] = 3

        colors = [agree_col, host_to_sub_col, sub_to_host_col, dif_parent_col]
        labels = [agree_lab, host_to_sub_lab, sub_to_host_lab, dif_parent_lab]
        styles = {
            category: {
                gn.COLOR: colors[category],
                gn.LABEL: labels[category],
            }
            for category in range(4)
        }
        self.showTjyByState(
            h.hid,
            categories,
            styles,
            name_prefix="parent_difference",
        )
        return


class HierarchyView(Scene):
    """View a multilevel system under one parent-hierarchy definition."""

    def __init__(self, system, parent_key):
        super().__init__(system)
        self.parent_key = str(parent_key)
        for halo in self.sys.halos:
            if not halo.hasField(self.parent_key):
                raise ValueError(
                    f"halo {halo.hid} does not define hierarchy field "
                    f"{self.parent_key!r}"
                )

    def showHierarchyArrows(self, halo_ids=None):
        """Show all time-dependent parent links within the selected system."""
        ids = self.sys.hids if halo_ids is None else halo_ids
        arrows = []
        for halo_id in _toIterable(ids):
            arrows.extend(
                super().addParentArrows(int(halo_id), self.parent_key)
            )
        return arrows

    def showTjys(self):
        trajectories = []
        for halo in self.sys.halos:
            trajectories.append(self.addTjy(halo.hid))
        return trajectories
    
