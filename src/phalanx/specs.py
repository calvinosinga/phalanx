"""Typed scene specifications used internally by Phalanx."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from . import global_names as gn
except ImportError:
    import global_names as gn


@dataclass
class CameraSpec:
    """Complete camera state, independent of its serialized representation."""

    position: Optional[np.ndarray] = None
    focus: Optional[np.ndarray] = None
    view_up: Optional[np.ndarray] = None
    parallel_scale: Optional[np.ndarray] = None
    view_angle: Optional[np.ndarray] = None
    parallel_projection: bool = True
    view_size: Optional[Tuple[float, float]] = None
    interpolation: Optional[str] = None
    interpolation_steps: Optional[int] = None

    def copy(self) -> "CameraSpec":
        return copy.deepcopy(self)

    def missing_required(self) -> Tuple[str, ...]:
        required = {
            "position": self.position,
            "focus": self.focus,
            "view_up": self.view_up,
        }
        return tuple(name for name, value in required.items() if value is None)

    def has_dynamic_tracks(self) -> bool:
        for value in (
            self.position,
            self.focus,
            self.view_up,
            self.parallel_scale,
            self.view_angle,
        ):
            if isinstance(value, np.ndarray) and value.ndim == 2:
                return True
        return False

    def to_render_props(self) -> dict:
        values = {
            gn.CAM_POS: self.position,
            gn.CAM_FOC: self.focus,
            gn.CAM_UP: self.view_up,
            gn.CAM_ZOOM: self.parallel_scale,
            gn.CAM_ANGLE: self.view_angle,
            gn.CAM_PROJ: self.parallel_projection,
            gn.VIEW_SIZE: self.view_size,
            gn.INTERP_TYPE: self.interpolation,
            gn.INTERP_STEP: self.interpolation_steps,
        }
        return {
            key: copy.deepcopy(value)
            for key, value in values.items()
            if value is not None
        }


@dataclass(frozen=True)
class Timeline:
    """The exact frame sequence selected from a scene's system."""

    start: int
    stop: int
    frame_indices: Tuple[int, ...]
    simulation_times: Tuple[float, ...]

    @classmethod
    def from_system(cls, system, start: int = 0, stop: Optional[int] = None):
        times = np.asarray(system.getTime(), dtype=float)
        if stop is None:
            stop = len(times)
        start = int(start)
        stop = int(stop)
        if start < 0 or stop > len(times) or start >= stop:
            raise ValueError(
                f"timeline range [{start}, {stop}) is invalid for "
                f"{len(times)} snapshots"
            )
        return cls(
            start=start,
            stop=stop,
            frame_indices=tuple(range(start, stop)),
            simulation_times=tuple(float(value) for value in times[start:stop]),
        )

    @property
    def frame_count(self) -> int:
        return len(self.frame_indices)

    def assert_same_frames(self, other: "Timeline") -> None:
        if self.frame_count != other.frame_count:
            raise ValueError(
                "camera alignment requires matching frame counts; "
                f"reference has {self.frame_count}, target has "
                f"{other.frame_count}"
            )
        if self.start != other.start or self.stop != other.stop:
            raise ValueError(
                "camera alignment requires matching animation ranges; "
                f"reference is {self.start}:{self.stop}, target is "
                f"{other.start}:{other.stop}"
            )
        if self.frame_indices != other.frame_indices:
            raise ValueError(
                "camera alignment requires identical frame sequences"
            )
