# Orbital hierarchies

Install `pip install '.[oi]'` for the SciPy pair search. Replay from recorded
events needs only NumPy. Visualization lives under `phalanx.viz`, including
lower-level modules such as `phalanx.viz.scenes`. Public imports such as
`from phalanx import Scene` still work.

## Replay a recorded catalog

Given a loaded SPARTA/MORIA SMInterface called `smi`, use

```python
from phalanx.data import HaloCatalog, PairCatalog, EventCatalog
from phalanx.oi import PericenterCatalog, PericenterDetector, Hierarchy

halos = HaloCatalog.from_sparta(smi)
recorded = PericenterCatalog.from_sparta(smi, halos)
result = Hierarchy.from_events(halos, recorded, prescription="order",
                             snapshots=[halos.nsnap - 1], provenance=True)
```

The adapter reads x_mor, v_mor, R200m_bnd_cat, vmax and mask_alive.
It assumes flat matter plus Lambda expansion. The event reader expands
res_oct.snap_hist or uses last_pericenter_snap if history is absent. It drops
pairs outside the loaded branches. Load all relevant branches before replay.
With fields="all", the native lower_limit flag describes the SPARTA result row
and ifl_snap comes from res_tjy.first_snap when available.

For hierarchy replay alone, construct `HaloCatalog(ids, alive=alive, vmax=vmax)`
and `PericenterCatalog(tracer_idx, anchor_idx, snap)` directly. Halo fields
are (branch, snapshot) with a final axis of length three for vectors.
Branch IDs are stable across snapshots. Pair and event indices are zero-based
rows of that exact catalog, obtainable with `halos.index(ids)`.

## Choose an ordering property

The default prescription is `order`. The highest value of `vmax` wins by
default. To use a different numeric scalar field throughout the pipeline,
load it by name from MORIA.

```python
halos = HaloCatalog.from_sparta(smi, order="M200m_bnd_cat")
pairs = halos.find_pairs()
events = PericenterDetector().detect(halos, pairs)
result = Hierarchy.from_events(halos, events)
```

To compare rankings on the same events, load extra properties with
`fields=["M200m_bnd_cat"]` and pass `order="M200m_bnd_cat"` to
`Hierarchy.from_events`. The same override works on `find_pairs`.
For manual catalogs pass a named (branch, snapshot) array, for example
`HaloCatalog(ids, alive=alive, vpeak=vpeak, default_order="vpeak")`.
All three prescriptions use the chosen property for event orientation and
tie ordering. Only `order` uses it to decide whether to replace a parent.

## Use the SPARTA orbit-count defaults

```python
from phalanx.oi import SpartaDetector

pairs = halos.find_pairs()
events = SpartaDetector().detect(halos, pairs, fields="all")
```

The preset uses the SPARTA orbit-count defaults of three passages per pair, a speed ceiling of 3 V200m, direction cosine thresholds of 0.5 and −0.8, and no radial cutoff. Supply v200m to enforce the speed gate. The SPARTA catalog adapter provides it. Tracking starts and branch histories are your choice. This preset shares the detector limitations below. Use PericenterDetector for custom settings or PericenterCatalog.from_sparta to replay the recorded results.

## Redetect with prescription B

```python
pairs = halos.find_pairs(radius_factor=2)
detector = PericenterDetector(max_orbits=1)
events = detector.detect(halos, pairs, fields=["ifl_snap", "method"])
result = Hierarchy.from_events(halos, events, prescription="order")
if len(events):
    ids = halos.ids[[events.tracer_idx[0], events.anchor_idx[0]]]
    system = halos.to_system(ids, pericenters=events, hierarchy=result)
```

The periodic tree finds the first sampled inward crossing per directed pair.
The higher-ranked branch anchors the pair, with larger ID breaking ties.
Both endpoints must exist at the previous output unless include_initial=True.
Pass Boolean host_mask and tracer_mask arrays to restrict eligibility at entry.
All live branches are eligible by default. Apply any analysis-specific host
status and particle cuts explicitly. To reuse a crossing sample, supply
`PairCatalog(tracer_idx, anchor_idx, ifl_snap)` directly.

Positions and box length are comoving kpc/h. Radius is physical kpc/h.
Velocity is peculiar km/s. Supply hubble in km/s per physical Mpc/h and
v200m in km/s for manual cosmological inputs. Defaults omit Hubble flow
and the speed cut. The adapter supplies both.

The reference direction is fixed at ifl_snap. At output s the speed gate
is 3 V200m. Positive radial velocity at s−1 and a direction cosine at most
0.5 at s−2 or s−1 yield a first passage dated s−1. Otherwise a cosine below
−0.8 at s−2 yields an angular lower limit dated s. Both paths remain active
outside R200m. Set radial_max_radius=1 to gate the radial path at s−1.
Tracking stops on missing samples. This implements the replay detector,
without SPARTA's full tracer enrollment, unresolved-orbit or tree repair logic.

PericenterCatalog inherits EventCatalog. By default only tracer_idx,
anchor_idx and snap are stored. Use fields="all" or request a subset of
ifl_snap, method, lower_limit, alignment, vr_switch_snap, r_peri, vr_peri
and vt_peri. Alignment is the decision cosine. The switch is the start of
the positive run or −1 when unavailable. Kinematics are sampled at the
assigned snapshot. The visualization adapter creates separate Peri markers
for pairs in the selected system.

## Interpret the hierarchy

Events survive while both branches live. Each output reorients them by
current rank, retaining orientation at ties. Replay sorts by event time,
then descending tracer and anchor ranks. Only a current root can acquire
a tracer. The first prescription keeps an existing parent. The order prescription replaces
it when the candidate outranks the current ultimate host. Recent takes
the latest eligible assignment. Use recorded history or increase max_orbits
for Recent. Later radial passages require two consecutive positive samples.

Immediate links remain intact when ancestors move. Replay walks these links
to compare roots, then computes final upid and depth. Arrays have shape
(branch, requested output). pid and upid contain stable IDs, −1 for hosts
and −2 for absent branches. Depth is zero for hosts and −1 for absent rows.
assignment_event holds the input event row responsible for each direct link
when provenance=True, with −1 for no link. The visualization adapter fills
unrequested snapshots with −2. Supply a full replay for movies.
