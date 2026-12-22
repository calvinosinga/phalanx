import numpy as np
from numpy.linalg import eigh, norm
from dataclasses import dataclass, replace
try:
    from . import global_names as gn
except ImportError:
    import global_names as gn
from typing import Hashable, List, Optional, Tuple, Union
import warnings


@dataclass(frozen=True)
class CoordinateFrame:
    """Semantic coordinate metadata, independent of the objects being shown."""

    length_unit: str = "catalog"
    cosmological_scaling: str = "comoving"
    origin_type: str = "simulation"
    origin_reference: Optional[Hashable] = None
    origin_time_dependent: bool = False
    origin_frame_id: Optional[str] = None
    basis: Tuple[Tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    def with_scaling(self, scaling: str) -> "CoordinateFrame":
        return replace(self, cosmological_scaling=scaling)

    def differences(self, other: "CoordinateFrame") -> dict:
        """Return a description of each incompatible frame property."""
        if not isinstance(other, CoordinateFrame):
            return {"type": (type(self).__name__, type(other).__name__)}
        fields = (
            "length_unit",
            "cosmological_scaling",
            "origin_type",
            "origin_reference",
            "origin_time_dependent",
            "origin_frame_id",
            "basis",
        )
        return {
            field: (getattr(self, field), getattr(other, field))
            for field in fields
            if getattr(self, field) != getattr(other, field)
        }

    def is_compatible(self, other: "CoordinateFrame") -> bool:
        return not self.differences(other)

    def to_dict(self) -> dict:
        return {
            "length_unit": self.length_unit,
            "cosmological_scaling": self.cosmological_scaling,
            "origin_type": self.origin_type,
            "origin_reference": self.origin_reference,
            "origin_time_dependent": self.origin_time_dependent,
            "origin_frame_id": self.origin_frame_id,
            "basis": [list(row) for row in self.basis],
        }


class Event:
    """
    stores info about some event that happens to halo. Often particular kinds
    of events require shared plot properties so they appear the
    same in each instance. Each subclass stores the default style for that particular
    kind of event, implemented via the function _setDefaultStyle
    """
    def __init__(self, snap, name=None):
        # Use provided name, or fall back to class name
        self.snap = snap
        if name is None:
            name = f"{self.__class__.__name__}_{self.snap}"
        self.name = name
        self._setDefaultStyle()

    def getName(self):
        return self.name
    
    def getSnap(self):
        return self.snap
    
    def _setDefaultStyle(self):
        self.def_style = {}
        return
    
class Peri(Event):

    
    def _setDefaultStyle(self):
        self.def_style = {
            gn.COLOR : (1, 1, 0), # yellow
            gn.SHAPE : 'sphere'
        }

    def setHost(self, host_id):
        self.host_id = host_id
        self.name = f"{self.name}_{host_id}"
        return
    
class Apo(Event):

    def _setDefaultStyle(self):
        self.def_style = {
            gn.COLOR : (50/255, 205/255, 50/255), # lime green
            gn.SHAPE : 'sphere'
        }

    def setHost(self, host_id):
        self.host_id = host_id
        self.name = f"{self.name}_{host_id}"
        return


class Ifl(Event):
    def _setDefaultStyle(self):
        self.def_style = {
            gn.COLOR : (1, 165/255, 0), # orange
            gn.SHAPE : 'sphere'
        }

    def setHost(self, host_id):
        self.host_id = host_id
        self.name = f"{self.name}_{host_id}"
        return

class SwitchStatus(Event):

    def _setDefaultStyle(self):
        self.def_style = {
            gn.COLOR : (54/255, 117/255, 136/255), # teal blue
            gn.SHAPE : 'cone'
        }
    
class Death(Event):

    def _setDefaultStyle(self):
        self.def_style = {
            gn.COLOR : (1, 0, 0), # red
            gn.SHAPE : 'cube'
        }
        return

class Halo:
    """
    Class that stores data relevant to an individual halo.
    Core attributes (id, pos, redshift) are required.
    Optional fields (e.g., radius, mass, velocity) are stored in self.fields.
    """
    def __init__(self, hid, pos, redshift, time=None, alive=None, *, _allow_empty=False, **opt_fields):
        if isinstance(hid, (bool, np.bool_)) or not isinstance(hid, (int, np.integer)):
            raise ValueError("halo ID must be an integer")
        self.hid = int(hid)
        self.catalog_pos = np.asarray(pos, dtype=float).copy()
        self.pos = self.catalog_pos.copy() # positions are expected to be comoving
        if len(self.pos.shape) != 2 or self.pos.shape[1] != 3:
            raise ValueError(f"position needs to have shape (n, 3), has {self.pos.shape}")
        self.z = np.asarray(redshift, dtype=float)
        if self.z.shape != (len(self.pos),) or not np.all(np.isfinite(self.z) & (self.z > -1)):
            raise ValueError("redshift must be finite, greater than -1 and match position length")
        nsnaps = len(self.z)
        if time is None:
            self.time = np.arange(nsnaps, dtype=float)
            self._has_explicit_time = False
        else:
            self.time = np.asarray(time, dtype=float)
            self._has_explicit_time = True
            if self.time.shape != (nsnaps,):
                raise ValueError(f"time must have shape ({nsnaps},), got {self.time.shape}")
            if not np.all(np.isfinite(self.time)) or np.any(np.diff(self.time) <= 0):
                raise ValueError("time must be finite and strictly increasing")
        self.origin_valid = np.ones(nsnaps, dtype=bool)
        if alive is None:
            self.alive = np.isfinite(self.pos).all(axis=1)
        else:
            if not np.isin(alive, [0, 1]).all():
                raise ValueError("alive must contain only booleans or 0 and 1")
            self.alive = np.array(alive, dtype=bool, copy=True)
            if self.alive.shape != (nsnaps,):
                raise ValueError(f"alive must have shape ({nsnaps},), got {self.alive.shape}")
        if not np.isfinite(self.pos[self.alive]).all():
            raise ValueError(f"halo {hid} has non-finite positions at alive snapshots")
        snapshots = np.flatnonzero(self.alive)
        if not snapshots.size and not _allow_empty:
            raise ValueError(f"halo {hid} is never alive")
        # A cropped timeline may exclude an otherwise valid halo entirely.
        self._first = int(snapshots[0]) if snapshots.size else 0
        self._last = int(snapshots[-1]) + 1 if snapshots.size else 0
        self.fields = {}
        for k, v in opt_fields.items():
            self.addField(k, v)
        self.events = []

    def _checkSnap(self, snap, msg = None):
        if msg is None:
            msg = f"{snap} outside halo lifetime, cannot set."
        if not isinstance(snap, (int, np.integer)) or not 0 <= snap < len(self.z) or not self.alive[snap]:
            raise ValueError(msg)
        return 
    
    def addField(self, name, arr):
        arr = np.asarray(arr)
        nz = len(self.z)

        if arr.ndim == 0:
            # Scalar input → broadcast to shape (nz,)
            arr = np.full((nz,), arr)
        elif arr.shape[0] != nz:
            raise ValueError(f"Field '{name}' must have first dimension of length {nz}, but got shape {arr.shape}")
        arr = np.squeeze(arr, axis=tuple(i for i in range(1, arr.ndim) if arr.shape[i] == 1))
        if name in (gn.MASS, gn.RADIUS) and arr.shape != (nz,):
            raise ValueError(f"{name} must have one value per snapshot")
        if name == gn.VEL and arr.shape != (nz, 3):
            raise ValueError("velocity must have shape (N, 3)")
        self.fields[name] = arr


    def hasField(self, name):
        return name in self.fields

    def getField(self, name):
        if not self.hasField(name):
            raise ValueError(f"{name} not defined.")
        return self.fields.get(name, None)

    def getFieldNameMatch(self, key):
        names = self.fields.keys()
        matches = []
        for n in names:
            if key in n:
                matches.append(n)
        return matches
    
    def getAlive(self):
        return self.alive

    def addEvent(self, event : Event):
        esnap = event.getSnap()
        msg = f"Event {event.getName()} at snapshot {esnap} requires halo {self.hid} to be alive"
        self._checkSnap(esnap, msg)
        self.events.append(event)
    
    def getEvents(self) -> List[Event]:
        return self.events
    
    def getDisplayPos(self, units):
        if units == "phy":
            return self.pos / (1 + self.z[:, None])
        if units == "com":
            return self.getPos()
        raise ValueError("units must be 'phy' or 'com'")

    def getDisplayRadius(self, units):
        if units == "com":
            return self.radius * (1 + self.z)
        if units == "phy":
            return self.radius.copy()
        raise ValueError("units must be 'phy' or 'com'")

    def _getRange(self, snap_slc=None, units="com") -> Tuple[np.ndarray, np.ndarray]:
        alv = self.getAlive().copy()
        if snap_slc is not None:
            snap_mask = np.zeros_like(alv, dtype = bool)
            snap_mask[snap_slc] = True
            mask = snap_mask & alv
        else:
            mask = alv

        pos = self.getDisplayPos(units)
        mask &= self.origin_valid & np.isfinite(pos).all(axis=1)
        if not mask.any():
            return np.full(3, np.inf), np.full(3, -np.inf)
        radius = 0
        if self.hasField(gn.RADIUS):
            radius = self.getDisplayRadius(units)[mask, None]
            if not np.all(np.isfinite(radius) & (radius >= 0)):
                raise ValueError(f"halo {self.hid} has invalid radius in view")
        return (pos[mask] - radius).min(axis=0), (pos[mask] + radius).max(axis=0)

    # --- Property Accessors for Common Fields --- #

    def getPos(self):
        return self.pos.copy()
    
    @property
    def radius(self):
        return self.getField(gn.RADIUS)

    @property
    def mass(self):
        return self.getField(gn.MASS)

    @property
    def radVel(self):
        return self.getField(gn.VR)

    @property
    def tanVel(self):
        return self.getField(gn.VT)

    @property
    def velocity(self):
        return self.getField(gn.VEL)
    
    @property
    def pid(self):
        return self.getField(gn.PID)
    
    @property
    def upid(self):
        return self.getField(gn.UPID)
    
    @property
    def status(self):
        return self.getField(gn.STATUS)



class System:
    """
    A class that handles how halos interface within a particular system
    """
    def __init__(
        self,
        halo_list: List[Halo],
        boxsize: float,
        *,
        length_unit: str = "catalog",
    ):
        box = np.asarray(boxsize, dtype=float)
        if box.shape not in ((), (3,)) or not np.all(np.isfinite(box) & (box > 0)):
            raise ValueError("boxsize must be a positive finite scalar or three lengths")
        self.halos = list(halo_list)
        self._validate_halos(self.halos)
        self.hids = np.array([h.hid for h in self.halos], dtype=int)
        self.boxsize = boxsize  # comoving
        self.coordinate_frame = CoordinateFrame(length_unit=length_unit)
        self._rmPBC()           # unwrap + align once at construction
        return
    
    # ---------- GETTERS ----------

    
    @staticmethod
    def _validate_halos(halos):
        if len({h.hid for h in halos}) != len(halos):
            raise ValueError("duplicate halo IDs in system")
        for h in halos[1:]:
            if len(h.z) != len(halos[0].z):
                raise ValueError(f"halo {h.hid} has inconsistent snapshot count")

    def getHalo(self, hid) -> Halo:
        if hid not in self.hids:
            raise ValueError(f"{hid} not found in system.")
        idx = int(np.where(self.hids == hid)[0][0])
        return self.halos[idx]
    
    def getID(self, idx) -> int:
        return self.hids[idx]
    
    def addHalos(self, halos : Union[Halo, List[Halo]]):
        if isinstance(halos, Halo):
            halos = [halos]
        combined = self.halos + list(halos)
        self._validate_halos(combined)
        self.halos = combined
        self.hids = np.array([h.hid for h in combined], dtype=int)
        self._rmPBC()
        self.coordinate_frame = replace(
            self.coordinate_frame,
            origin_type="simulation",
            origin_reference=None,
            origin_time_dependent=False,
            origin_frame_id=None,
        )
        
    def getZ(self):
        if not self.halos:
            raise ValueError("has no halos, cannot get redshift")
        return self.halos[0].z.copy()

    def getTime(self):
        if not self.halos:
            raise ValueError("has no halos, cannot get time")
        return self.halos[0].time.copy()
    # ---------- INTERNAL CONVENIENCE METHODS FOR SCENE CLASS  ----------

    def _checkKey(self, key_name):
        for h in self.sys.halos:
            if not h.hasField(key_name):
                raise KeyError(f"halo {h.hid} does not have field {key_name}.") 
    
    def _createDeathEvents(self, last_snap = -1):
        for h in self.halos:
            if h._last and h._last != last_snap:
                evt = Death(h._last - 1, f'death_{h.hid}') # _last is exclusive
                h.addEvent(evt)
        return
    
    def _getRange(self, start=0, stop=-1, units="com") -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the overall axis‐aligned bounding box ([mins], [maxs]) in x,y,z
        that encloses all halos (including their radii, if present).
        """
        if not self.halos:
            raise Exception("Cannot calculate view box without halos.")
        mins = np.full(3, np.inf)
        maxs = np.full(3, -np.inf)
        snap_slc = slice(start, None if stop == -1 else stop)
        for h in self.halos:
            hmins, hmaxs = h._getRange(snap_slc, units)
            if not (np.all(np.isfinite(hmins)) and np.all(np.isfinite(hmaxs))):
                continue
            mins = np.minimum(mins, hmins)
            maxs = np.maximum(maxs, hmaxs)
        if not (np.all(np.isfinite(mins)) and np.all(np.isfinite(maxs))):
            raise RuntimeError(f"System has no finite halo positions in snapshot range {start}:{stop}")
        return mins, maxs

    def _findOptAxis(self, units="com", window=slice(None)):
        """
        Find the data-driven orthonormal axes that capture the most positional 
        variance among *all* halos.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (viewDir, viewUp)  – 3-vectors, already unit-normalised
            * viewDir : axis of **least** variance (3rd PC).  Point the camera
              along -viewDir so the screen plane shows maximal spread.
            * viewUp  : axis of **greatest** variance (1st PC).  Aligns the
              screen’s Y-direction with the direction of biggest motion.
        """
        # 1. Collect every valid position from every halo
        pos_chunks = []
        for halo in self.halos:
            pos = halo.getDisplayPos(units)[window]
            mask = halo.getAlive()[window] & np.all(np.isfinite(pos), axis=1)
            if np.any(mask):
                pos_chunks.append(pos[mask])

        if not pos_chunks:
            raise RuntimeError("System has no positions to analyze")

        pts = np.concatenate(pos_chunks, axis=0)
        if pts.shape[0] < 2:
            return np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        pts -= pts.mean(axis=0)            # centre on the mean

        # 2. PCA via covariance eigen-decomposition
        cov = np.cov(pts, rowvar=False)
        w, v = eigh(cov)                   # v columns are eigenvectors
        order = w.argsort()[::-1]          # descending variance
        v = v[:, order]

        # 3. Return the principal axes, normalised
        axis1 = v[:, 0] / norm(v[:, 0])    # most variance
        axis2 = v[:, 1] / norm(v[:, 1])    # second most
        axis3 = v[:, 2] / norm(v[:, 2])    # least variance

        return axis3, axis1               # (viewDir, viewUp)
    
    
    # ---------- INTERNAL METHODS FOR HANDLING PERIODIC BOUNDARIES ----------
    
    def _Lvec(self) -> np.ndarray:
        L = np.asarray(self.boxsize, dtype=float)
        return np.array([L, L, L], dtype=float) if L.ndim == 0 else L

    def _alive_median(self, pos: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """Median of positions over alive frames (3-vector)."""
        if not np.any(alive):
            return np.array([np.nan, np.nan, np.nan], dtype=float)
        return np.median(pos[alive, :], axis=0)

    def _unwrap_positions(self, pos: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """
        Unwrap (T,3) trajectory into a continuous path using minimal-image increments
        across alive frames. Non-alive frames are left as NaN.
        Assumes displacement between detections < boxsize/2 along each axis.
        """
        pos = np.asarray(pos, dtype=float)
        L = self._Lvec()

        out = np.full_like(pos, np.nan)
        prev = None
        for t in range(pos.shape[0]):
            if not alive[t]:
                # Leave a gap, but keep consecutive detections in the nearest
                # periodic image if a caller later elects to bridge the gap.
                continue
            if prev is None:
                out[t] = pos[t]
            else:
                d = pos[t] - pos[prev]
                # minimal-image increment (handles multi-box via nearest integer)
                d -= np.round(d / L) * L
                out[t] = out[prev] + d
            prev = t
        return out

    def _rmPBC(self):
        """
        1) Unwrap every halo in time so trajectories are continuous.
        2) Apply a single integer box shift (per halo) so the *system* is in one image,
           i.e., halos are not split across opposite sides (if feasible).
        3) If the resulting system span exceeds L/2 on any axis, warn and continue.
        """
        self._origin_missing = None
        if not self.halos:
            return

        L = self._Lvec()

        # 1) Rebuild from the untouched catalog positions, then unwrap.
        for h in self.halos:
            alive = h.getAlive()
            h.origin_valid = np.ones_like(alive)
            h.pos = self._unwrap_positions(h.catalog_pos, alive)

        # 2) Single-image alignment across halos
        # Use the first halo with any alive frames as reference
        ref_idx = next((i for i, h in enumerate(self.halos) if np.any(h.getAlive())), None)
        if ref_idx is None:
            return  # nothing alive
        ref = self.halos[ref_idx]
        ref_ctr = self._alive_median(ref.pos, ref.getAlive())

        # For every halo, choose an integer shift so its median is closest to ref median
        for h in self.halos:
            alive = h.getAlive()
            if not np.any(alive):
                continue
            ctr = self._alive_median(h.pos, alive)
            # integer image index (3-vector)
            n = np.round((ctr - ref_ctr) / L)
            # shift entire (unwrapped) trajectory by -n*L
            h.pos = h.pos - n * L

        # 3) Check span; warn if any axis > L/2
        # Span computed over all halos & alive frames
        mins = np.array([ np.inf,  np.inf,  np.inf], dtype=float)
        maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
        for h in self.halos:
            alive = h.getAlive()
            if np.any(alive):
                p = h.pos[alive]
                mins = np.minimum(mins, np.min(p, axis=0))
                maxs = np.maximum(maxs, np.max(p, axis=0))
        span = maxs - mins
        if np.any(span > 0.5 * L + 1e-9):
            warnings.warn(
                "System spans more than half the box along at least one axis "
                f"(span={span}, box={L}). Keeping unwrapped coordinates; "
                "views may show a large cosmological volume with PBC context."
            )
        self._base_positions = [h.pos.copy() for h in self.halos]

    def _restore_base_positions(self):
        """Restore the PBC-normalized positions before applying a new origin."""
        if len(self._base_positions) != len(self.halos):
            raise RuntimeError("system base positions are inconsistent with its halos")
        self._origin_missing = None
        for halo, base in zip(self.halos, self._base_positions):
            halo.origin_valid = np.ones_like(halo.alive)
            halo.pos = base.copy()


    # ---------- Origin setters ----------

    def setCoMOrigin(self):
        """
        Shift all positions so the center of mass at each snapshot is at the origin,
        using only alive halos for each snapshot. No periodic wrapping expected.
        """
        self._restore_base_positions()
        nsnaps = self.halos[0].pos.shape[0]
        all_alive = np.array([h.getAlive() for h in self.halos])  # (H, T)

        for s in range(nsnaps):
            com = self.getCoM(s)

            # subtract COM from every alive halo at s
            k = 0
            for h in self.halos:
                if all_alive[k, s]:
                    h.pos[s] = h.pos[s] - com
                k += 1
        self.coordinate_frame = replace(
            self.coordinate_frame,
            origin_type="center_of_mass",
            origin_reference=None,
            origin_time_dependent=True,
            origin_frame_id=None,
        )

    def getCoM(self, s):
        all_pos  = np.array([h.pos  for h in self.halos])   # (H, T, 3)
        all_mass = np.array([h.mass for h in self.halos])   # (H, T)
        all_alive = np.array([h.getAlive() for h in self.halos])  # (H, T)
        alive_mask = all_alive[:, s]
        if not np.any(alive_mask):
            return np.array([np.nan]*3)
        pos_s  = all_pos[alive_mask, s, :]            # (N, 3)
        mass_s = all_mass[alive_mask, s][:, None]     # (N, 1)
        if not np.all(np.isfinite(mass_s) & (mass_s >= 0)) or mass_s.sum() <= 0:
            raise ValueError(f"invalid masses for center of mass at snapshot {s}")
        com = (mass_s * pos_s).sum(axis=0) / mass_s.sum()

        return com
    
    def setCustomOrigin(self, orig_pos, frame_id):
        """
        Shift all positions so orig_pos is at the origin.
        orig_pos can be shape (nsnaps, 3) or (3,) for static origin.
        frame_id identifies equivalent custom frames across systems.
        No wrapping; PBC presumed handled already.
        """
        if not np.isfinite(orig_pos).all():
            raise ValueError("custom origin must be finite")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("custom origins require a non-empty frame_id")
        self._restore_base_positions()
        nsnaps = self.halos[0].pos.shape[0]
        orig_pos = np.asarray(orig_pos, dtype=float)
        is_time_dependent = orig_pos.shape != (3,)
        if orig_pos.shape == (3,):
            orig_pos = np.broadcast_to(orig_pos, (nsnaps, 3))
        elif orig_pos.shape != (nsnaps, 3):
            raise ValueError(f"orig_pos must have shape (nsnaps, 3) or (3,), got {orig_pos.shape}")

        for h in self.halos:
            alive = h.getAlive()
            h.pos[alive, :] = h.pos[alive, :] - orig_pos[alive, :]
        self.coordinate_frame = replace(
            self.coordinate_frame,
            origin_type="custom",
            origin_reference=None,
            origin_time_dependent=is_time_dependent,
            origin_frame_id=frame_id,
        )

    def checkOrigin(self, start, stop):
        """Check only the requested animation window, after it has been selected."""
        if self._origin_missing in (None, "mask"):
            return
        absent = np.flatnonzero(~self.halos[0].origin_valid[start:stop]) + start
        if absent.size:
            raise ValueError(
                f"Reference halo {self.coordinate_frame.origin_reference} has no origin "
                f"at snapshots {absent.tolist()} in [{start}, {stop}). Restrict the "
                "animation range, choose another origin, or set missing='mask' "
                "(hide geometry), 'interpolate' (bounded gaps), or 'hold' "
                "(requires a previous position)."
            )

    def setHaloOrigin(self, halo_id, *, missing="error"):
        """Center on a halo. Undefined origins are checked over the scene window."""
        if missing not in ("error", "mask", "interpolate", "hold"):
            raise ValueError("missing must be error, mask, interpolate or hold")
        host = self.getHalo(halo_id)
        self._restore_base_positions()
        origin = host.getPos()
        alive = host.getAlive()
        if missing == "interpolate" and alive.any():
            for axis in range(3):
                origin[:, axis] = np.interp(host.time, host.time[alive], origin[alive, axis],
                                            left=np.nan, right=np.nan)
        elif missing == "hold":
            previous = np.maximum.accumulate(np.where(alive, np.arange(len(alive)), 0))
            origin = origin[previous]
        self._origin_track = origin
        self._origin_missing = missing
        valid = np.isfinite(origin).all(axis=1)
        for h in self.halos:
            h.origin_valid = valid
            h.pos -= origin
        self.coordinate_frame = replace(
            self.coordinate_frame,
            origin_type="halo",
            origin_reference=int(halo_id),
            origin_time_dependent=True,
            origin_frame_id=None,
        )
