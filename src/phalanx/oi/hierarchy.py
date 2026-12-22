"""Rebuild each requested forest from live historical events."""
from dataclasses import dataclass
import numpy as np
from ..data.catalogs import indices


def _assign(rank, tracer, anchor, rows, prescription, provenance):
    parent = np.full(len(rank), -1, np.int32)
    # Python integers avoid NumPy scalar operations in the sequential inner loop.
    links = parent.tolist()
    for row, t, h in zip(rows.tolist(), tracer[rows].tolist(), anchor[rows].tolist()):
        if links[h] >= 0:
            continue
        root = t
        # Never compress paths here. Moving an intermediate parent moves its subtree.
        while links[root] >= 0:
            root = links[root]
        if root == h:
            continue
        if root == t or prescription == "recent" or (
                prescription == "order" and rank[h] > rank[root]):
            links[t] = h
            if provenance is not None:
                provenance[t] = row
    parent[:] = links
    root = parent.copy()
    depth = (parent >= 0).astype(np.int32)
    active = np.flatnonzero(parent >= 0)
    while active.size:
        active = active[parent[root[active]] >= 0]
        root[active] = parent[root[active]]
        depth[active] += 1
    return parent, root, depth


@dataclass
class Hierarchy:
    snapshots: np.ndarray
    pid: np.ndarray
    upid: np.ndarray
    depth: np.ndarray
    assignment_event: np.ndarray | None = None

    @property
    def is_sub(self):
        return self.pid >= 0

    @property
    def is_host(self):
        return self.pid == -1

    @classmethod
    def from_events(cls, catalog, events, *, prescription="order", order=None,
                    snapshots=None, provenance=False):
        if prescription not in ("order", "first", "recent"):
            raise ValueError("Expected order, first or recent")
        snaps = indices(range(catalog.nsnap) if snapshots is None else snapshots)
        if not snaps.size or snaps.max() >= catalog.nsnap or np.any(np.diff(snaps) <= 0):
            raise ValueError("Expected increasing, unique snapshots within catalog")
        shape = (len(catalog.ids), len(snaps))
        pid = np.full(shape, -2, np.int64)
        upid = np.full_like(pid, -2)
        depth = np.full(shape, -1, np.int32)
        source = np.full(shape, -1, np.int32) if provenance else None
        ids = np.append(catalog.ids, -1)
        ranking = catalog.order_values(order)
        t, h = events.tracer_idx.copy(), events.anchor_idx.copy()
        if len(t) and (max(t.max(), h.max()) >= shape[0] or events.snap.max() >= catalog.nsnap):
            raise IndexError("Event outside catalog")
        rows = events.snap.argsort(kind="stable")
        bounds = np.searchsorted(events.snap[rows], np.arange(snaps[-1]+2))
        live = np.empty(0, int)
        column = 0
        for s in range(snaps[-1]+1):
            alive = catalog.alive[:,s]
            rank = ranking[:,s]
            live = np.concatenate((live, rows[bounds[s]:bounds[s+1]]))
            live = live[alive[t[live]] & alive[h[live]]]
            # Even skipped outputs matter for stable ordering and equal-rank ties.
            swap = live[rank[t[live]] > rank[h[live]]]
            t[swap], h[swap] = h[swap], t[swap]
            # Complement integer keys for descending sort without overflow or precision loss.
            descending = np.invert if rank.dtype.kind in "iu" else np.negative
            live = live[np.lexsort((descending(rank[h[live]]), descending(rank[t[live]]),
                                    events.snap[live]))]
            if s != snaps[column]:
                continue
            p, u, d = _assign(rank, t, h, live, prescription,
                              source[:,column] if provenance else None)
            pid[alive,column] = ids[p[alive]]
            upid[alive,column] = ids[u[alive]]
            depth[alive,column] = d[alive]
            column += 1
        return cls(snaps, pid, upid, depth, source)
