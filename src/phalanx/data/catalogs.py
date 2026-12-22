"""Branch-major halo histories and compact tables of indices into those histories."""
import numpy as np


def indices(values):
    arr = np.asarray(values)
    if arr.ndim != 1 or (arr.size and (arr.dtype.kind not in "iu" or
                                       arr.min() < 0 or arr.max() > 2**31 - 1)):
        raise ValueError("Expected nonnegative 1D integer indices within int32 range")
    return arr.astype(np.int32, copy=False)


class PairCatalog:
    """One row per tracking start. Indices refer to the input catalog's row order."""

    def __init__(self, tracer_idx, anchor_idx, ifl_snap):
        self.tracer_idx = indices(tracer_idx)
        self.anchor_idx = indices(anchor_idx)
        self.ifl_snap = indices(ifl_snap)
        self.validate(self.ifl_snap)

    def validate(self, snap):
        if len(self.anchor_idx) != len(self) or len(snap) != len(self):
            raise ValueError("Mismatched column lengths")
        if np.any(self.tracer_idx == self.anchor_idx):
            raise ValueError("Self pair")

    def __len__(self):
        return len(self.tracer_idx)


class EventCatalog:
    """Snapshot-indexed numerical events with optional aligned columns."""

    def __init__(self, snap, **columns):
        self.snap = indices(snap)
        for name, values in columns.items():
            arr = np.asarray(values)
            if hasattr(self, name) or arr.shape[:1] != self.snap.shape:
                raise ValueError(f"Invalid event column {name}")
            setattr(self, name, arr)
        self.fields = tuple(columns)

    def __len__(self):
        return len(self.snap)

    def select(self, rows):
        return type(self)(snap=self.snap[rows], **{k: getattr(self, k)[rows] for k in self.fields})


class HaloCatalog:
    """Positions and box in comoving kpc/h, radii in physical kpc/h, velocities in km/s."""

    def __init__(self, ids, *, vmax=None, alive, default_order="vmax", position=None, velocity=None, radius=None,
                 boxsize=None, time=None, redshift=None, hubble=0., v200m=None, **fields):
        self.default_order = default_order
        self.ids = np.asarray(ids)
        self.alive = np.asarray(alive, bool)
        n, self.nsnap = self.alive.shape
        if (not n or not self.nsnap or self.ids.shape != (n,) or self.ids.dtype.kind not in "iu"
                or np.any(self.ids < 0) or np.unique(self.ids).size != n):
            raise ValueError("Expected unique nonnegative branch IDs matching alive")
        self.ids = self.ids.astype(np.int64, copy=False)
        self._sorted = self.ids.argsort()
        self.boxsize = boxsize
        if boxsize is not None and (not np.isfinite(boxsize) or boxsize <= 0):
            raise ValueError("Expected a positive cubic box size")
        self.time = None if time is None else np.asarray(time)
        self.redshift = np.zeros(self.nsnap) if redshift is None else np.asarray(redshift)
        self.hubble = np.broadcast_to(hubble, (self.nsnap,))
        if self.redshift.shape != (self.nsnap,) or np.any(self.redshift <= -1):
            raise ValueError("Invalid redshift history")
        for key, value in dict(vmax=vmax, position=position, velocity=velocity,
                               radius=radius, v200m=v200m, **fields).items():
            if value is not None:
                value = np.asarray(value)
                shape = self.alive.shape + ((3,) if key in ('position', 'velocity') else ())
                if value.shape != shape:
                    raise ValueError(f"{key} must have shape {shape}")
            setattr(self, key, value)

    @classmethod
    def from_sparta(cls, smi, *, position="x_mor", velocity="v_mor",
                    radius="R200m_bnd_cat", order="vmax", fields=()):
        sim = smi.s["simulation"]
        z = np.asarray(sim["snap_z"])
        matter = sim["Omega_m"] * (1 + z)**3
        def read(key):
            return smi.m[key].swapaxes(0, 1)
        r = read(radius)
        names = set(fields) | {order}
        if "vmax" in smi.m.dtype.names:
            names.add("vmax")
        extra = {key: read(key) for key in names if key not in ("radius", "v200m")}
        return cls(smi.m_oid, position=read(position)*1000, velocity=read(velocity),
                   radius=r, default_order=order, **extra, alive=read("mask_alive"),
                   time=sim.get("snap_t"), redshift=z, boxsize=sim["box_size"]*1000,
                   hubble=100*np.sqrt(matter + sim["Omega_L"]), v200m=r*np.sqrt(matter))

    def order_values(self, order=None):
        """Return the scalar halo history used for pair orientation and ranking."""
        key = self.default_order if order is None else order
        values = getattr(self, key, None)
        if (not isinstance(values, np.ndarray) or values.shape != self.alive.shape
                or values.dtype.kind not in "iuf"):
            raise ValueError(f"Expected a numeric scalar halo property for order={key!r}")
        return values

    def index(self, ids, *, strict=True):
        keys = self.ids[self._sorted]
        idx = self._sorted[np.minimum(keys.searchsorted(ids), len(keys)-1)]
        missing = self.ids[idx] != ids
        if strict and np.any(missing):
            raise KeyError("Unknown halo ID")
        return np.where(missing, -1, idx) if np.ndim(idx) else (-1 if missing else int(idx))

    def displacement(self, t, h, s):
        d = self.position[t, s] - self.position[h, s]
        if self.boxsize is not None:
            d = d - self.boxsize * np.rint(d / self.boxsize)
        return d / (1 + self.redshift[s])

    def find_pairs(self, radius_factor=2., *, radius_def="R200m", order=None, host_mask=None,
                   tracer_mask=None, include_initial=False):
        """First inward crossing per directed pair. Optionally admit first appearances inside."""
        from scipy.spatial import cKDTree
        radius = self.radius if radius_def == "R200m" else getattr(self, radius_def)
        rank = self.order_values(order)
        if radius_factor <= 0 or radius is None or self.position is None:
            raise ValueError("Pair search needs positions, radii and a positive radius factor")
        allowed = self.alive if host_mask is None else self.alive & host_mask
        eligible = self.alive if tracer_mask is None else self.alive & tracer_mask
        rows = []
        for s in range(0 if include_initial else 1, self.nsnap):
            live = np.flatnonzero(eligible[:, s])
            hosts = np.flatnonzero(allowed[:, s] & (radius[:, s] > 0))
            if not len(live) or not len(hosts):
                continue
            pos = self.position[live, s].astype(float)
            if self.boxsize is not None:
                pos = pos % self.boxsize
            tree = cKDTree(pos, boxsize=self.boxsize)
            for start in range(0, len(hosts), 32768):
                h = hosts[start:start+32768]
                centers = self.position[h, s].astype(float)
                if self.boxsize is not None:
                    centers %= self.boxsize
                hits = tree.query_ball_point(centers,
                                             radius[h, s]*radius_factor*(1+self.redshift[s]))
                h = np.repeat(h, [len(x) for x in hits])
                t = live[np.concatenate(hits).astype(int)]
                keep = (rank[t,s] < rank[h,s]) | ((rank[t,s] == rank[h,s]) & (self.ids[t] < self.ids[h]))
                t, h = t[keep], h[keep]
                previous = np.zeros(len(t), bool)
                if s:
                    previous = self.alive[t,s-1] & self.alive[h,s-1] & (radius[h,s-1] > 0)
                keep = ~previous & include_initial
                if previous.any():
                    d = self.displacement(t[previous], h[previous], s-1)
                    keep[previous] = np.linalg.norm(d, axis=1) > radius_factor * radius[h[previous], s-1]
                if keep.any():
                    rows.append(np.column_stack((t[keep], h[keep], np.full(keep.sum(), s))).astype('i4'))
        if not rows:
            return PairCatalog([], [], [])
        data = np.concatenate(rows)
        key = data[:,0].astype('i8') * len(self.ids) + data[:,1]
        first = np.unique(key, return_index=True)[1]
        return PairCatalog(*data[np.sort(first)].T)

    def to_system(self, halo_ids, *, pericenters=None, hierarchy=None):
        from ..viz import Halo, System, Peri
        halos = {}
        for i in self.index(halo_ids):
            hid = int(self.ids[i])
            halo = Halo(hid, self.position[i], self.redshift, self.time, self.alive[i])
            for key in ("radius", "velocity", "vmax"):
                values = getattr(self, key)
                if values is not None:
                    halo.addField(key, values[i].copy())
            if hierarchy is not None:
                for key in ("pid", "upid"):
                    values = np.full(self.nsnap, -2, dtype=np.int64)
                    values[hierarchy.snapshots] = getattr(hierarchy, key)[i]
                    halo.addField(key, values)
            halos[i] = halo
        if pericenters is not None:
            for t, h, s in zip(pericenters.tracer_idx, pericenters.anchor_idx, pericenters.snap):
                if t in halos and h in halos:
                    event = Peri(int(s))
                    event.setHost(int(self.ids[h]))
                    halos[t].addEvent(event)
        return System(list(halos.values()), self.boxsize, length_unit="kpc/h")
