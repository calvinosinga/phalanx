"""Scene resampling helpers for smoother phalanx animations."""

from __future__ import annotations

import copy

import numpy as np

try:
    from .containers import Halo, System
    from .scenes import Scene
    from .specs import Timeline
    from . import global_names as gn
except ImportError:
    from containers import Halo, System
    from scenes import Scene
    from specs import Timeline
    import global_names as gn


DEFAULT_CONTINUOUS_FIELDS = {gn.RADIUS, gn.MASS, gn.VR, gn.VT, gn.VEL}
DEFAULT_CATEGORICAL_FIELDS = {gn.PID, gn.UPID, gn.STATUS}


def buildTargetTime(time, start, stop, steps_per_interval=4):
    """
    Return a denser time grid spanning ``time[start:stop]``.

    The input time must be strictly increasing. ``steps_per_interval`` is the
    number of rendered intervals per original snapshot interval; e.g. 4 creates
    three interpolated frames between adjacent snapshots.
    """
    time = np.asarray(time, dtype=float)
    start = int(start)
    stop = int(stop)
    steps_per_interval = int(steps_per_interval)
    if steps_per_interval < 1:
        raise ValueError("steps_per_interval must be >= 1")
    if stop - start < 2:
        raise ValueError("need at least two source snapshots to interpolate")
    if start < 0 or stop > time.size:
        raise ValueError(f"source range [{start}, {stop}) is outside time array of length {time.size}")
    if not np.all(np.isfinite(time)):
        raise ValueError("time array must be finite")
    if not np.all(np.diff(time) > 0):
        raise ValueError("time array must be strictly increasing; use snap_t, not snapshot index")

    pieces = []
    for idx in range(start, stop - 1):
        pieces.append(np.linspace(time[idx], time[idx + 1], steps_per_interval, endpoint=False))
    pieces.append(np.asarray([time[stop - 1]], dtype=float))
    return np.concatenate(pieces)


def _interp_continuous(arr, source_time, target_time, valid):
    arr = np.asarray(arr)
    out_shape = (target_time.size,) + arr.shape[1:]
    out = np.full(out_shape, np.nan, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if np.count_nonzero(valid) == 0:
        return out
    if np.count_nonzero(valid) == 1:
        out[:] = arr[valid][0]
        return out

    flat_in = arr.reshape(arr.shape[0], -1)
    flat_out = out.reshape(target_time.size, -1)
    for col in range(flat_in.shape[1]):
        col_vals = flat_in[:, col].astype(float, copy=False)
        col_valid = valid & np.isfinite(col_vals)
        if np.count_nonzero(col_valid) == 0:
            continue
        if np.count_nonzero(col_valid) == 1:
            flat_out[:, col] = col_vals[col_valid][0]
            continue
        flat_out[:, col] = np.interp(
            target_time,
            source_time[col_valid],
            col_vals[col_valid],
            left=np.nan,
            right=np.nan,
        )
    return out


def _previous_sample(arr, source_time, target_time):
    arr = np.asarray(arr)
    idx = np.searchsorted(source_time, target_time, side="right") - 1
    idx = np.clip(idx, 0, source_time.size - 1)
    return arr[idx].copy()


def _categorical_fill_value(arr):
    arr = np.asarray(arr)
    if arr.dtype.kind in "bu":
        return 0
    if np.issubdtype(arr.dtype, np.integer):
        return -1
    return np.nan


def _resample_field(name, arr, source_time, target_time, source_alive, target_alive, continuous_fields, categorical_fields):
    arr = np.asarray(arr)
    if name in categorical_fields:
        out = _previous_sample(arr, source_time, target_time)
        out[~target_alive] = _categorical_fill_value(out)
        return out
    if name in continuous_fields or np.issubdtype(arr.dtype, np.floating):
        out = _interp_continuous(arr, source_time, target_time, source_alive)
        out[~target_alive] = np.nan
        return out

    out = _previous_sample(arr, source_time, target_time)
    out[~target_alive] = _categorical_fill_value(out)
    return out


def _resample_event(event, source_time, target_time):
    snap = int(event.getSnap())
    if snap < 0 or snap >= source_time.size:
        return None
    event_time = source_time[snap]
    if event_time < target_time[0] or event_time > target_time[-1]:
        return None
    new_event = copy.deepcopy(event)
    new_event.snap = int(np.argmin(np.abs(target_time - event_time)))
    return new_event


def _covered(source_time, valid, target_time):
    """Keep exact live samples and intervals bounded by two live neighbors."""
    left = np.searchsorted(source_time, target_time, side="right") - 1
    right = np.searchsorted(source_time, target_time, side="left")
    inside = (left >= 0) & (right < len(source_time))
    covered = np.zeros(len(target_time), dtype=bool)
    covered[inside] = valid[left[inside]] & valid[right[inside]]
    return covered


def resampleHalo(
    halo: Halo,
    target_time,
    *,
    continuous_fields=None,
    categorical_fields=None,
    gap_policy="preserve",
) -> Halo:
    """
    Return a halo sampled onto ``target_time`` using physical time coordinates.

    Positions and continuous fields are linearly interpolated in time. Parent,
    status, and other categorical fields are held at their previous source value.
    """
    source_time = np.asarray(halo.time, dtype=float)
    target_time = np.asarray(target_time, dtype=float)
    if not getattr(halo, "_has_explicit_time", False):
        raise ValueError("halo does not carry an explicit time array; load snap_t before interpolation")
    if not np.all(np.diff(source_time) > 0):
        raise ValueError("halo time must be strictly increasing; use snap_t")

    continuous_fields = set(DEFAULT_CONTINUOUS_FIELDS if continuous_fields is None else continuous_fields)
    categorical_fields = set(DEFAULT_CATEGORICAL_FIELDS if categorical_fields is None else categorical_fields)

    if gap_policy not in ("preserve", "bridge", "error"):
        raise ValueError("gap_policy must be preserve, bridge or error")
    if target_time.ndim != 1 or not target_time.size:
        raise ValueError("target_time must be a nonempty vector")
    source_alive = halo.getAlive()
    alive = _covered(source_time, source_alive, target_time)
    if gap_policy == "error":
        gaps = np.flatnonzero(~source_alive[halo._first:halo._last]) + halo._first
        gaps = gaps[(source_time[gaps] >= target_time[0]) & (source_time[gaps] <= target_time[-1])]
        if gaps.size:
            raise ValueError(f"halo {halo.hid} has a lifetime gap at snapshots {gaps.tolist()}")
    if gap_policy == "bridge" and source_alive.any():
        alive = (target_time >= source_time[halo._first]) & (target_time <= source_time[halo._last - 1])

    pos = _interp_continuous(halo.getPos(), source_time, target_time, source_alive)
    pos[~alive] = np.nan
    z = np.interp(target_time, source_time, halo.z)
    out = Halo(halo.hid, pos, z, time=target_time, alive=alive, _allow_empty=True)

    for name, arr in halo.fields.items():
        if np.asarray(arr).shape[0] != source_time.size:
            continue
        if gap_policy == "bridge" and source_alive.any():
            # Hold the most recent live category instead of a missing-data sentinel.
            previous = np.maximum.accumulate(np.where(source_alive, np.arange(len(source_alive)), halo._first))
            arr = arr[previous]
        out.addField(
            name,
            _resample_field(
                name,
                arr,
                source_time,
                target_time,
                source_alive,
                alive,
                continuous_fields,
                categorical_fields,
            ),
        )

    for event in halo.getEvents():
        new_event = _resample_event(event, source_time, target_time)
        if new_event is not None and alive[new_event.snap]:
            out.addEvent(new_event)
    return out


def resampleSystem(
    system: System,
    target_time,
    *,
    continuous_fields=None,
    categorical_fields=None,
    gap_policy="preserve",
) -> System:
    """Return a copy of ``system`` with all halos sampled onto ``target_time``."""
    target_time = np.asarray(target_time, dtype=float)
    if target_time.ndim != 1 or not target_time.size:
        raise ValueError("target_time must be a nonempty vector")
    out = copy.copy(system)
    out.halos = []
    out._base_positions = []
    centered = system._origin_missing is not None
    if centered:
        # Resample base tracks independently from the reference. Bridging a
        # trajectory must never silently fill an explicitly masked origin.
        source_time = system.getTime()
        start = max(0, np.searchsorted(source_time, target_time[0], side="right") - 1)
        stop = min(len(source_time), np.searchsorted(source_time, target_time[-1]) + 1)
        system.checkOrigin(start, stop)
        valid = system.halos[0].origin_valid
        shown = _covered(source_time, valid, target_time)
        origin = _interp_continuous(system._origin_track, source_time, target_time, valid)
        origin[~shown] = np.nan
        out._origin_track = origin

    for halo, base in zip(system.halos, system._base_positions):
        source = copy.copy(halo)
        if centered:
            source.pos = base
        result = resampleHalo(
            source, target_time, continuous_fields=continuous_fields,
            categorical_fields=categorical_fields, gap_policy=gap_policy,
        )
        if centered:
            base_pos = result.getPos()
            result.origin_valid = shown
            result.pos -= origin
        else:
            base_pos = _interp_continuous(base, halo.time, target_time, halo.alive)
            base_pos[~result.alive] = np.nan
        out._base_positions.append(base_pos)
        result.catalog_pos = base_pos.copy()
        out.halos.append(result)
    return out


def resampleScene(
    scene: Scene,
    *,
    steps_per_interval=4,
    continuous_fields=None,
    categorical_fields=None,
    gap_policy="preserve",
) -> Scene:
    """
    Return a scene with its system resampled onto a denser ``snap_t`` grid.

    Call this after constructing the scene and setting its animation window, but
    before adding graphics, labels, text overlays, or dynamic camera keyframes.
    """
    if scene.getGraphics():
        raise ValueError("resampleScene must be called before graphics are added")
    if getattr(scene, "texts", None):
        raise ValueError("resampleScene must be called before text overlays are added")
    if getattr(scene, "_inset", None) is not None:
        raise ValueError("2D insets are not compatible with interpolated scenes")
    if scene.camera.has_dynamic_tracks():
        raise ValueError(
            "resampleScene must be called before dynamic camera tracks are added"
        )

    source_time = scene.sys.getTime()
    if not all(getattr(halo, "_has_explicit_time", False) for halo in scene.sys.halos):
        raise ValueError("scene halos must carry explicit snap_t time arrays before interpolation")
    target_time = buildTargetTime(source_time, scene.start, scene.stop, steps_per_interval=steps_per_interval)

    out = copy.copy(scene)
    out.sys = resampleSystem(
        scene.sys,
        target_time,
        continuous_fields=continuous_fields,
        categorical_fields=categorical_fields,
        gap_policy=gap_policy,
    )
    if hasattr(out, "pov"):
        out.pov = out.sys.getHalo(scene.pov.hid)
    if hasattr(out, "alt_sys"):
        out.alt_sys = resampleSystem(
            scene.alt_sys,
            target_time,
            continuous_fields=continuous_fields,
            categorical_fields=categorical_fields,
            gap_policy=gap_policy,
        )
    out.graphics = []
    out.texts = []
    out.timeline = Timeline.from_system(out.sys)
    out.camera = scene.camera.copy()
    out._inset = None
    out._is_interpolated = True
    return out
