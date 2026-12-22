import numpy as np
from ..data import EventCatalog
from ..data.catalogs import indices


class PericenterCatalog(EventCatalog):
    """Oriented at detection. Replay may reverse the endpoints without editing this table."""

    def __init__(self, tracer_idx, anchor_idx, snap, **fields):
        super().__init__(snap, tracer_idx=indices(tracer_idx),
                         anchor_idx=indices(anchor_idx), **fields)
        if np.any(self.tracer_idx == self.anchor_idx):
            raise ValueError("Self pair")

    @classmethod
    def from_sparta(cls, smi, catalog, *, fields=()):
        result = smi.s["tcr_sho"]["res_oct"]
        names = result.dtype.names
        hist = (result["snap_hist"] if "snap_hist" in names
                else result["last_pericenter_snap"][:, None])
        i, j = np.nonzero(hist >= 0)
        t = catalog.index(smi.s_tid[i], strict=False)
        h = catalog.index(smi.s_host_oid[i], strict=False)
        snap = hist[i, j]
        keep = (t >= 0) & (h >= 0) & (snap < catalog.nsnap)
        rows = np.flatnonzero(keep)
        rows = rows[snap[rows].argsort(kind="stable")]
        extra = {}
        if "n_is_lower_limit" in names:
            extra["lower_limit"] = result["n_is_lower_limit"][i[rows]].astype(bool)
        if "res_tjy" in smi.s["tcr_sho"]:
            extra["ifl_snap"] = smi.s["tcr_sho"]["res_tjy"]["first_snap"][i[rows]]
        if fields != "all":
            extra = {k: extra[k] for k in fields}
        return cls(t[rows], h[rows], snap[rows], **extra)
