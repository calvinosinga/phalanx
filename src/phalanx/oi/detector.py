"""Three-output orbital detector operating on batches of directed pairs."""
from dataclasses import dataclass
import numpy as np
from .catalog import PericenterCatalog

DIAGNOSTICS = ("ifl_snap", "method", "lower_limit", "r_peri", "vr_peri",
               "vt_peri", "alignment", "vr_switch_snap")


@dataclass(frozen=True)
class PericenterDetector:
    max_orbits: int = 1
    max_alignment: float = .5
    tangential_alignment: float = -.8
    radial_max_radius: float | None = None
    max_speed_factor: float = 3.

    def detect(self, catalog, pairs, *, fields=()):
        """Return events in snapshot order. A pair stops on loss of either branch."""
        if self.max_orbits < 1 or not isinstance(self.max_orbits, int):
            raise ValueError("max_orbits must be a positive integer")
        if catalog.position is None or catalog.velocity is None:
            raise ValueError("Detection requires positions and velocities")
        if self.radial_max_radius is not None and catalog.radius is None:
            raise ValueError("Radial cutoff requires radii")
        fields = DIAGNOSTICS if fields == "all" else tuple(fields)
        if set(fields).difference(DIAGNOSTICS):
            raise ValueError("Unknown pericenter diagnostic")
        columns = {k: [] for k in ("tracer_idx", "anchor_idx", "snap", *fields)}
        for start in range(0, len(pairs), 65536):
            self._batch(catalog, pairs, slice(start, start+65536), columns)
        dtype = dict(method="U7", lower_limit=bool, ifl_snap=int, vr_switch_snap=int)
        data = {k: np.concatenate(v) if v else np.empty(0, dtype=dtype.get(k, float))
                for k, v in columns.items()}
        order = data["snap"].argsort(kind="stable")
        return PericenterCatalog(**{k: v[order] for k, v in data.items()})

    def _batch(self, c, pairs, block, columns):
        t, h, start = (a[block] for a in (pairs.tracer_idx, pairs.anchor_idx, pairs.ifl_snap))
        n = len(t)
        if start.max() >= c.nsnap or max(t.max(), h.max()) >= len(c.ids):
            raise IndexError("Pair outside catalog")
        initial = np.zeros((n, 3))
        count = np.zeros(n, int)
        outgoing = np.zeros(n, bool)
        switch = np.full(n, -1)
        # Rolling samples, indexed by the original batch row even as pairs drop out.
        older, prev, vr, vt, radius = np.zeros((5, n))
        for s in range(start.min(), c.nsnap):
            i = np.flatnonzero((start <= s) & (count < self.max_orbits))
            if not i.size:
                if s >= start.max():
                    break
                continue
            a, b = t[i], h[i]
            d = c.displacement(a, b, s)
            r = np.linalg.norm(d, axis=1)
            v = c.velocity[a,s] - c.velocity[b,s] + d * (c.hubble[s]/1000)
            speed = np.linalg.norm(v, axis=1)
            ok = c.alive[a,s] & c.alive[b,s] & (r > 0) & np.isfinite(r+speed)
            count[i[~ok]] = self.max_orbits
            i, r, speed = i[ok], r[ok], speed[ok]
            direction = d[ok] / r[:, None]
            new = start[i] == s
            initial[i[new]] = direction[new]
            phi = np.einsum("ij,ij->i", direction, initial[i])
            radial = np.einsum("ij,ij->i", direction, v[ok])
            ready = s >= start[i] + 2
            if c.v200m is not None:
                ready &= speed <= self.max_speed_factor * c.v200m[h[i], s]
            alignment = np.minimum(older[i], prev[i])
            first = count[i] == 0
            confirmed = np.where(first, alignment <= self.max_alignment, radial > 0)
            hit = ready & ~outgoing[i] & (vr[i] > 0) & confirmed
            if self.radial_max_radius is not None:
                hit &= radius[i] <= self.radial_max_radius * c.radius[h[i], s-1]
            angular = ready & ~hit & (count[i] == 0) & (older[i] < self.tangential_alignment)
            accepted = hit | angular
            if "vt_peri" in columns:
                tangential = np.sqrt(np.maximum(0., speed**2 - radial**2))
            if accepted.any():
                j = i[accepted]
                lower = angular[accepted]
                columns["tracer_idx"].append(t[j])
                columns["anchor_idx"].append(h[j])
                columns["snap"].append(s - 1 + lower.astype(np.int32))
                if "ifl_snap" in columns:
                    columns["ifl_snap"].append(start[j])
                if "lower_limit" in columns:
                    columns["lower_limit"].append(lower)
                if "method" in columns:
                    columns["method"].append(np.where(lower, "angular", "radial"))
                if "alignment" in columns:
                    columns["alignment"].append(np.where(lower, older[j], alignment[accepted]))
                if "r_peri" in columns:
                    columns["r_peri"].append(np.where(lower, r[accepted], radius[j]))
                if "vr_peri" in columns:
                    columns["vr_peri"].append(np.where(lower, radial[accepted], vr[j]))
                if "vt_peri" in columns:
                    columns["vt_peri"].append(np.where(lower, tangential[accepted], vt[j]))
                if "vr_switch_snap" in columns:
                    columns["vr_switch_snap"].append(np.where(lower, -1, switch[j]))
                count[j] += 1
            outgoing[i[ready & (radial < 0)]] = False
            outgoing[i[hit & (radial > 0)]] = True
            switch[i[~new & (vr[i] <= 0) & (radial > 0)]] = s
            older[i], prev[i] = prev[i], phi
            if "vt_peri" in columns:
                vt[i] = tangential
            vr[i], radius[i] = radial, r


@dataclass(frozen=True, init=False)
class SpartaDetector(PericenterDetector):
    """SPARTA orbit-count defaults for supplied tracer histories and starts.

    This preset requires the anchor circular speed to enforce the speed cut.
    Use PericenterDetector directly to customize the thresholds.
    """

    def __init__(self):
        super().__init__(max_orbits=3, max_alignment=.5, tangential_alignment=-.8,
                         radial_max_radius=None, max_speed_factor=3.)

    def detect(self, catalog, pairs, *, fields=()):
        if catalog.v200m is None:
            raise ValueError("SpartaDetector requires v200m for the 3 V200m speed cut")
        return super().detect(catalog, pairs, fields=fields)
