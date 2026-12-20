import pyvista as pv
try:
    from .containers import Halo, Event
    from . import global_names as gn
except ImportError:
    from containers import Halo, Event
    import global_names as gn
import os
import numpy as np
from typing import Tuple, List, Union
import copy

def _check_color(value):
    """Check if value is a valid RGB or RGBA color."""
    if isinstance(value, (tuple, list, np.ndarray)) and (len(value) == 3 or len(value) == 4):
        if all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in value):
            return True
    raise ValueError(f"Color must be a tuple/list of 3 or 4 floats in [0,1], got {value}")

def _check_positive_float(val, name):
    if not isinstance(val, (int, float)) or val <= 0:
        raise ValueError(f"{name} must be a positive float, got {val}")

class Graphic:
    """Base class for graphics objects in the animation."""

    def __init__(self):
        self.name = ''
        # snapshots that determine when to show the graphic
        self.disp_start = None
        self.disp_stop = None
        self.styles = {}
        self.units = gn._DEF_UNITS

    def setName(self, name: str):
        if name in gn.INT_GRAPHIC_NAMES:
            raise ValueError(f"{name} cannot be used as graphic name, used internally in phalanx")
        self.name = str(name)

    def getName(self) -> str:
        return self.name

    def getStyle(self):
        styles = copy.deepcopy(self.styles)
        if self.disp_start is not None:
            styles['start'] = str(self.disp_start)
        if self.disp_stop is not None:
            styles['stop'] = str(self.disp_stop)
        return styles

    def setStyle(self, sdict: dict) -> None:
        """Apply *sdict* entries to a Graphic object in a unified way."""
        supported = {gn.COLOR, gn.OPACITY, gn.LWIDTH, gn.LSTYLE, gn.LABEL,
                     gn.SHAPE, gn.TIPSIZE, gn.LIGHTING, gn.SIZE, gn.SHOW_POINTS}
        unknown = set(sdict) - supported
        if unknown:
            raise ValueError(f"Unknown graphic style keys: {sorted(unknown)}")
        if gn.SIZE in sdict:
            self.setSize(sdict[gn.SIZE])
        if gn.SHOW_POINTS in sdict:
            self.setShowPoints(sdict[gn.SHOW_POINTS])
        if gn.COLOR in sdict:
            self.setColor(sdict[gn.COLOR])
        if gn.OPACITY in sdict:
            self.setOpacity(sdict[gn.OPACITY])
        if gn.LWIDTH in sdict:
            self.setLineWidth(sdict[gn.LWIDTH])
        if gn.LSTYLE in sdict:
            self.setLineStyle(sdict[gn.LSTYLE])
        if gn.LABEL in sdict:
            self.setLabel(sdict[gn.LABEL])
        if gn.SHAPE in sdict:
            self.setShape(sdict[gn.SHAPE])
        if gn.TIPSIZE in sdict:
            self.setTipsize(sdict[gn.TIPSIZE])
        if gn.LIGHTING in sdict:
            self.setLighting(sdict[gn.LIGHTING])
        
    def _doDisplay(self, snap)-> bool:
        if self.disp_start is None or self.disp_stop is None:
            raise ValueError(f"display timesteps not set for graphic {self.name}")
        return self.disp_start <= snap <= self.disp_stop
    
    def _writeEmptyVTP(self, outdir, snap):
        out = pv.PolyData()
        name = self.getVTPName(snap)
        fname = os.path.join(outdir, name)
        out.save(fname)
        return fname
        
    def setLabel(self, label: str):
        """Set the label for the graphic."""
        self.styles[gn.LABEL] = label
    
    def hasLabel(self):
        return gn.LABEL in self.styles
    
    def getLabel(self):
        return self.styles[gn.LABEL]
    
    def addFieldToLabel(self,
                        fmt: str,
                        fields: List[str],
                        start: int,
                        stop: int) -> None:
        """
        Default implementation for halo-backed graphics.
        Appends formatted field values to label; emits a list if time-varying.
        """
        halo = getattr(self, "halo", None)
        if halo is None:
            raise NotImplementedError(f"{self.__class__.__name__} does not provide a halo to read fields from.")

        arrays = []
        lengths = []
        for fname in fields:
            if hasattr(halo, "getField"):
                arr = halo.getField(fname)
            else:
                arr = halo.fields[fname]
            arr = np.asarray(arr)[start:stop]
            arrays.append(arr)
            lengths.append(arr.shape[0])

        nframes = stop - start
        # If any array has >1 distinct value across frames, treat as dynamic
        is_dynamic = any(len(np.unique(a)) > 1 for a in arrays)

        base = self.getLabel() if self.hasLabel() else None
        if base is None:
            # default base label
            hid = getattr(halo, "id", None)
            base = f"Halo {hid}" if hid is not None else self.name

        def _fmt(vals):
            # Support both printf-style and str.format
            try:
                return fmt % tuple(vals) if len(vals) > 1 else (fmt % vals[0])
            except TypeError:
                return fmt.format(*vals)

        if is_dynamic:
            out = []
            for i in range(nframes):
                vals_i = [a[i] if a.ndim == 1 else a[i] for a in arrays]
                out.append(f"{base}, {_fmt(vals_i)}")
            self.setLabel(out)
        else:
            vals0 = [a[0] if a.ndim == 1 else a[0] for a in arrays]
            self.setLabel(f"{base}, {_fmt(vals0)}")

    def setColor(self, color: Union[tuple, list, np.ndarray]):
        """Set the color for the graphic."""
        _check_color(color)
        self.styles[gn.COLOR] = tuple(float(c) for c in color[:3])
        if len(color) == 4:
            self.setOpacity(float(color[3]))

    def setSize(self, size: float):
        raise NotImplementedError(f"size not compatible for graphic {self.__class__}")

    def setShape(self, shape: str):
        raise NotImplementedError(f"shape not compatible for graphic {self.__class__}")
    
    def setLineStyle(self, linestyle: str):
        raise NotImplementedError(f"linestyle not compatible for graphic {self.__class__}")


    def setLineWidth(self, linewidth: float):
        raise NotImplementedError(f"linewidth not compatible for graphic {self.__class__}")


    def setShowPoints(self, show: bool):
        raise NotImplementedError(f"show_points not compatible for graphic {self.__class__}")

    def setTipsize(self, tipsize: float):
        raise NotImplementedError(f"tip size not compatible for graphic {self.__class__}")

    def setLighting(self, light: bool):
        raise NotImplementedError(f"lighting not compatible with graphic {self.__class__}")
    
    def setDisplayRange(self, start, stop):
        """Use a Python-style half-open interval, like scene and lifetime bounds."""
        self.setDisplaySnaps(start, stop - 1)

    def setDisplaySnaps(self, start, stop):
        """Display from the first through the last snapshot, both inclusive."""
        self.disp_start = start
        self.disp_stop = stop
        return
    
    def _showOnlyInView(self, mins, maxs):
        if not hasattr(self, 'halo'):
            raise NotImplementedError(f"showOnlyInView by default assumes halo attr, DNE in {self.__class__}")
        # Ensure NumPy arrays with shape (3,)
        mins = np.asarray(mins, dtype=float)
        maxs = np.asarray(maxs, dtype=float)

        # Boolean mask: True where the position is inside the box for *all* axes
        pos = self.halo.getDisplayPos(self.units)
        in_box = np.all((pos >= mins) & (pos <= maxs), axis=1)

        # Find the first True; np.flatnonzero avoids the 0-when-all-False pitfall
        hits = np.flatnonzero(in_box)
        if hits.size:
            self.disp_start = int(hits[0])
        else:
            self.disp_start = np.inf # never display
    

    def getVTPName(self, snap):
        return f"{self.getName()}_{snap:04d}.vtp"
    
    def setOpacity(self, opacity: float):
        """Set opacity between 0 and 1."""
        if not isinstance(opacity, (float, int)) or not (0 <= opacity <= 1):
            raise ValueError(f"Opacity must be a float between 0 and 1, got {opacity}")
        self.styles[gn.OPACITY] = float(opacity)
    
    def setUnits(self, utype):
        allowed_units = ['phy', 'com']
        if utype in allowed_units:
            self.units = utype
        else:
            raise ValueError(f"{utype} is not allowed unit type ({allowed_units}).")
        return
    
    """
    All the different start/stops can be a little confusing. Each graphic contains
    its own display start/stop that determines what timesteps we display that
    particular graphic. For example, markers that indicate when/where events happen
    should appear at the timestep they occur and then be maintained afterward. The
    start/stop input into writeVTP delineate the start/stop of the animation. This
    way we only create the VTP files the user desires. Some graphics, like the Line,
    contain their own start/stop that indicate WHAT to display. 
    For example, we sometimes want to create two different line segments from
    the same trajectory that have different stylings -- in this case, we only want
    to display a subset of the full trajectory.
    """
    def writeVTP(self, out_dir, start, stop) -> Tuple[List, List]:
        raise NotImplementedError(f"{type(self).__name__} must implement writeVTP")


class Sphere(Graphic):

    def __init__(self, halo: Halo, name=None):
        super().__init__()
        self.halo = halo
        self.setName(f'sphere_{halo.hid}' if name is None else name)
        # by default, we display the sphere when the halo is alive
        self.setDisplayRange(halo._first, halo._last)
        self.setLighting(True)

    def setLighting(self, light: bool):
        self.styles[gn.LIGHTING] = light
        return
    
    def writeVTP(self, out_dir, start, stop)-> Tuple[List, List]:
        radius = self.halo.getDisplayRadius(self.units)
        position = self.halo.getDisplayPos(self.units)

        fnames = []
        tstep = []
        for isnap in range(start, stop):
            if not (self._doDisplay(isnap) and self.halo.alive[isnap] and self.halo.origin_valid[isnap]):
                fname = self._writeEmptyVTP(out_dir, isnap)
                fnames.append(fname)
                tstep.append(isnap)
                continue
            # Create sphere mesh in pyvista
            if not np.isfinite(radius[isnap]) or radius[isnap] <= 0:
                raise ValueError(f"halo {self.halo.hid} has invalid radius at snap {isnap}")
            sphere = pv.Sphere(radius=radius[isnap], center=position[isnap], theta_resolution=32, phi_resolution=32)
            # Save to VTP
            fname = os.path.join(out_dir, f"{self.getName()}_{isnap:04d}.vtp")
            sphere.save(fname)
            fnames.append(fname)
            tstep.append(isnap)
        return fnames, tstep

class Marker(Graphic):

    def __init__(self, halo: Halo, event: Event, name=None):
        super().__init__()
        self.halo = halo
        halo._checkSnap(event.getSnap(), f"Event {event.name} requires halo {halo.hid} to be alive at {event.getSnap()}")
        self.event = event
        self.setName(f'marker_{halo.hid}_{event.name}' if name is None else name)
        # by default, we display from when event occurs to halo's death
        self.setDisplayRange(self.event.getSnap(), self.halo._last)

    def setSize(self, size: float):
        _check_positive_float(size, "Size")
        self.styles[gn.SIZE] = float(size)

    def setShape(self, shape: str):
        """Set marker shape. Allowed: sphere, cube, cone, arrow, cylinder, point."""
        if shape not in gn.ALLOWED_MARKER_SHAPES:
            raise ValueError(f"Shape '{shape}' not recognized. Allowed: {gn.ALLOWED_MARKER_SHAPES}")
        self.styles[gn.SHAPE] = shape

    def writeVTP(self, out_dir, start, stop):

        pos = self.halo.getDisplayPos(self.units)
        fnames, tsteps = [], []
        center = pos[self.event.getSnap()]
        shape = self.styles.get(gn.SHAPE, 'sphere')
        size = self.styles.get(gn.SIZE, 1)
        for isnap in range(start, stop):
            if not (self._doDisplay(isnap) and self.halo.origin_valid[isnap] and np.isfinite(center).all()):
                fname = self._writeEmptyVTP(out_dir, isnap)
                fnames.append(fname)
                tsteps.append(isnap)            # Marker stays at the event location after it occurs
                continue

            # Create geometry based on shape
            if shape == 'sphere':
                mesh = pv.Sphere(center=center, radius=size)
            elif shape == 'cube':
                mesh = pv.Cube(center=center, x_length=size, y_length=size, z_length=size)
            elif shape == 'cone':
                mesh = pv.Cone(center=center, direction=(0,0,1), height=2*size, radius=size)
            elif shape == 'arrow':
                mesh = pv.Arrow(start=center, direction=(0,0,1), scale=size)
            elif shape == 'cylinder':
                mesh = pv.Cylinder(center=center, direction=(0,0,1), height=2*size, radius=size)
            elif shape == 'point':
                # Represent as a single point (no cells)
                mesh = pv.PolyData(np.array([center]))
            # Save the mesh for this snapshot
            fname = os.path.join(out_dir, self.getVTPName(isnap))
            mesh.save(fname)
            fnames.append(fname); tsteps.append(isnap)
        return fnames, tsteps


class Line(Graphic):

    def __init__(self, halo: Halo, name=None):
        super().__init__()
        self.halo = halo
        self.setName(f'line_{halo.hid}' if name is None else name)
        self.setDisplayRange(self.halo._first, self.halo._last)
        # by default we display full tjy
        self.tjy_start = self.halo._first
        self.tjy_stop = self.halo._last

    def setTjySnaps(self, start, stop):
        self.halo._checkSnap(start)
        if not isinstance(stop, (int, np.integer)) or not start < stop <= self.halo._last:
            raise ValueError(f"invalid exclusive trajectory stop {stop} for start {start}")
        self.tjy_start = start
        self.tjy_stop = stop

    def _doDisplay(self, snap):
        # if the snapshot is before tjy_start, theres nothing to show.
        return super()._doDisplay(snap) and (snap >= self.tjy_start)
    
    def setLineStyle(self, linestyle: str):
        """Allowed: solid, dashed, dotted."""
        if not isinstance(linestyle, str):
            raise TypeError("Linestyle must be a string.")
        if linestyle not in gn.ALLOWED_LINESTYLES:
            raise ValueError(f"Linestyle '{linestyle}' not recognized. Allowed: {gn.ALLOWED_LINESTYLES}")
        self.styles[gn.LSTYLE] = linestyle

    def setLineWidth(self, linewidth: float):
        _check_positive_float(linewidth, "Linewidth")
        self.styles[gn.LWIDTH] = float(linewidth)

    def setShowPoints(self, show: bool):
        if not isinstance(show, bool):
            raise TypeError("show_points must be a boolean.")
        self.styles[gn.SHOW_POINTS] = show
    
    def writeVTP(self, out_dir, start, stop)-> Tuple[List, List]:
        """
        For each snapshot in [start, stop), write a VTP file showing
        the trajectory up to and including that snapshot.
        """
        pos = self.halo.getDisplayPos(self.units)
        fnames = []
        tstep = []
        # A cumulative trail may persist after death, but never join disjoint runs.
        valid = self.halo.alive & self.halo.origin_valid
        valid[:self.tjy_start] = False
        valid[self.tjy_stop:] = False
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        runs = edges.reshape(-1, 2)
        for isnap in range(start, stop):
            parts = []
            if self._doDisplay(isnap) and self.halo.origin_valid[isnap]:
                for first, stop_run in runs:
                    end = min(isnap + 1, stop_run)
                    if getattr(self, "trail_frames", None) is not None:
                        first = max(first, isnap - self.trail_frames)
                    if end - first >= 2:
                        parts.append(pos[first:end])
            if not parts:
                fnames.append(self._writeEmptyVTP(out_dir, isnap))
                tstep.append(isnap)
                continue
            cells = []
            offset = 0
            for part in parts:
                cells.extend([len(part), *range(offset, offset + len(part))])
                offset += len(part)
            pdata = pv.PolyData(np.concatenate(parts))
            pdata.lines = np.asarray(cells)
            fname = os.path.join(out_dir, self.getVTPName(isnap))
            pdata.save(fname)
            fnames.append(fname)
            tstep.append(isnap)
        return fnames, tstep

class Arrow(Graphic):
    def __init__(self, halo_from: Halo, halo_to: Halo, name=None):
        super().__init__()
        self.halo_from = halo_from
        self.halo_to = halo_to
        self.setName(f'arrow_{halo_from.hid}_{halo_to.hid}' if name is None else name)
        self.mask = None
        self.norm = None

    def setNorm(self, norm):
        self.norm = norm
        return
    
    def setDisplayMask(self, mask):
        if len(mask) != len(self.halo_from.z):
            raise ValueError("mask is incorrect size")
        self.mask = mask
        return
    
    def _doDisplay(self, snap):
        for halo in (self.halo_from, self.halo_to):
            if not halo.alive[snap] or not halo.origin_valid[snap]:
                return False
        if self.mask is None:
            return super()._doDisplay(snap)
        return self.mask[snap]
    
    def setLineWidth(self, linewidth: float):
        _check_positive_float(linewidth, "Linewidth")
        self.styles[gn.LWIDTH] = float(linewidth)

    def setTipsize(self, tipsize: float):
        _check_positive_float(tipsize, "Tipsize")
        self.styles[gn.TIPSIZE] = float(tipsize)

    def _showOnlyInView(self, mins, maxs):

        # Ensure NumPy arrays with shape (3,)
        mins = np.asarray(mins, dtype=float)
        maxs = np.asarray(maxs, dtype=float)

        # Boolean mask: True where the position is inside the box for *all* axes
        to_pos = self.halo_to.getDisplayPos(self.units)
        from_pos = self.halo_from.getDisplayPos(self.units)
        to_in_box = np.all((to_pos >= mins) & (to_pos <= maxs), axis=1)
        from_in_box = np.all((from_pos >= mins) & (from_pos <= maxs), axis=1)
        in_box = to_in_box & from_in_box
        # Find the first True; np.flatnonzero avoids the 0-when-all-False pitfall
        hits = np.flatnonzero(in_box)
        if hits.size:
            self.disp_start = int(hits[0])
        else:
            self.disp_start = np.inf # never display
    
    def addFieldToLabel(self, *args, **kwargs):
        raise NotImplementedError("Arrow does not expose a halo; cannot add field-driven labels.")
    
    def writeVTP(self, out_dir, start, stop):
        posA = self.halo_from.getDisplayPos(self.units)
        posB = self.halo_to.getDisplayPos(self.units)
        fnames, tsteps = [], []
        # Determine tip and shaft sizes from styles or defaults
        tip_frac = self.styles.get(gn.TIPSIZE, 0.1)  # fraction of length for arrow tip
        base_tip_radius = 0.2; base_shaft_radius = 0.05  # PyVista defaults
        if gn.LWIDTH in self.styles:
            lw = self.styles[gn.LWIDTH]
            base_tip_radius *= lw
            base_shaft_radius *= lw
        for isnap in range(start, stop):
            if not self._doDisplay(isnap): # throws error if disp snaps not defined
                fname = self._writeEmptyVTP(out_dir, isnap)
                fnames.append(fname)
                tsteps.append(isnap)
                continue
            start_pt = posA[isnap]; end_pt = posB[isnap]
            direction = end_pt - start_pt
            dist = np.linalg.norm(direction)
            if not np.isfinite(dist) or dist == 0:
                fnames.append(self._writeEmptyVTP(out_dir, isnap))
                tsteps.append(isnap)
                continue
            if self.norm is None:
                self.norm = dist
            # Create arrow mesh from start_pt to end_pt
            arrow_mesh = pv.Arrow(start=start_pt, direction=direction, 
                                tip_length=tip_frac, scale=dist,
                                tip_radius=base_tip_radius * (self.norm/dist),
                                shaft_radius=base_shaft_radius * (self.norm/dist))
            fname = os.path.join(out_dir, self.getVTPName(isnap))
            arrow_mesh.save(fname)
            fnames.append(fname); tsteps.append(isnap)
        return fnames, tsteps
