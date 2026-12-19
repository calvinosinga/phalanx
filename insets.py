"""Matplotlib-backed, frame-aligned 2D insets for phalanx scenes."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from .scenes import Scene


INSET_DIRNAME = "inset"
INSET_METADATA = "metadata.json"
FRAME_MANIFEST = "frame_manifest.json"
ALLOWED_LOCATIONS = {"upper_left", "upper_right", "lower_left", "lower_right"}


@dataclass(frozen=True)
class InsetFrame:
    """Information supplied to an inset drawing callback for one movie frame."""

    scene: "Scene"
    frame_index: int
    timestep: float
    snapshot: int
    time: float
    redshift: float


@dataclass(frozen=True)
class InsetSpec:
    """A drawing callback plus its ffmpeg composition settings."""

    draw: Callable[["Axes", InsetFrame], None]
    size: tuple[int, int] = (360, 240)
    location: str = "lower_right"
    padding: int = 24

    def __post_init__(self) -> None:
        if not callable(self.draw):
            raise TypeError("inset draw must be callable")
        if len(self.size) != 2 or any(isinstance(v, bool) or int(v) != v or v <= 0 for v in self.size):
            raise ValueError("inset size must contain two positive integer pixel dimensions")
        object.__setattr__(self, "size", (int(self.size[0]), int(self.size[1])))
        if self.location not in ALLOWED_LOCATIONS:
            raise ValueError(f"inset location must be one of {sorted(ALLOWED_LOCATIONS)}")
        if isinstance(self.padding, bool) or int(self.padding) != self.padding or self.padding < 0:
            raise ValueError("inset padding must be a non-negative integer")
        object.__setattr__(self, "padding", int(self.padding))


def _expanded_limits(values: np.ndarray, scale: str, supplied: Any, axis_name: str) -> tuple[float, float]:
    if supplied is not None:
        if len(supplied) != 2:
            raise ValueError(f"{axis_name}lim must contain exactly two values")
        lower, upper = (float(supplied[0]), float(supplied[1]))
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError(f"{axis_name}lim must be finite and strictly increasing")
        if scale == "log" and lower <= 0:
            raise ValueError(f"{axis_name}lim must be positive for a logarithmic axis")
        return lower, upper

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if scale == "log":
        finite = finite[finite > 0]
    if finite.size == 0:
        qualifier = "positive finite" if scale == "log" else "finite"
        raise ValueError(f"history inset {axis_name} data has no {qualifier} values in the animation window")

    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if scale == "log":
        log_lower, log_upper = math.log10(lower), math.log10(upper)
        span = log_upper - log_lower
        pad = 0.05 * span if span > 0 else 0.05
        return 10 ** (log_lower - pad), 10 ** (log_upper + pad)

    span = upper - lower
    if span == 0:
        pad = 0.05 * abs(lower) if lower != 0 else 0.5
    else:
        pad = 0.05 * span
    return lower - pad, upper + pad


def _format_tick(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1.0e4 or magnitude < 1.0e-3:
        return f"{value:.3g}"
    return f"{value:g}"


def _include_explicit_ticks(
    limits: tuple[float, float], ticks: Any, scale: str
) -> tuple[float, float]:
    if ticks is None:
        return limits
    values = np.asarray(ticks, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("explicit inset ticks must be a non-empty sequence of finite values")
    if scale == "log" and np.any(values <= 0):
        raise ValueError("explicit ticks must be positive for a logarithmic axis")
    return min(limits[0], float(np.min(values))), max(limits[1], float(np.max(values)))


def _fixed_ticks(scale: str, limits: tuple[float, float], supplied: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    from matplotlib.ticker import LogLocator, MaxNLocator

    lower, upper = limits
    if supplied is not None:
        ticks = np.asarray(supplied, dtype=float)
        if ticks.ndim != 1 or ticks.size == 0 or not np.all(np.isfinite(ticks)):
            raise ValueError("explicit inset ticks must be a non-empty sequence of finite values")
        if scale == "log" and np.any(ticks <= 0):
            raise ValueError("explicit ticks must be positive for a logarithmic axis")
        if np.any(ticks < lower) or np.any(ticks > upper):
            raise ValueError("explicit inset ticks must lie within the corresponding axis limits")
    elif scale == "linear":
        locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=2)
        ticks = np.asarray(locator.tick_values(lower, upper), dtype=float)
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
    else:
        locator = LogLocator(base=10, numticks=4)
        ticks = np.asarray(locator.tick_values(lower, upper), dtype=float)
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]

    if supplied is None and ticks.size < 2:
        ticks = np.asarray([lower, upper], dtype=float)
    return ticks, tuple(_format_tick(value) for value in ticks)


class HistoryInset:
    """Callable which draws a cumulative single-series history plot."""

    def __init__(
        self,
        scene: "Scene",
        y: Any,
        x: Any = None,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        xscale: str = "linear",
        yscale: str = "linear",
        xlim: Any = None,
        ylim: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        grid: bool = True,
        line_kwargs: dict[str, Any] | None = None,
        marker_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if xscale not in {"linear", "log"} or yscale not in {"linear", "log"}:
            raise ValueError("history inset scales must be 'linear' or 'log'")
        timeline_length = len(scene.sys.getZ())
        self.y = np.asarray(y, dtype=float)
        self.x = np.arange(timeline_length, dtype=float) if x is None else np.asarray(x, dtype=float)
        if self.x.shape != (timeline_length,) or self.y.shape != (timeline_length,):
            raise ValueError(
                "history inset x and y must be one-dimensional arrays matching "
                f"the scene timeline length ({timeline_length})"
            )
        if not (0 <= scene.start < scene.stop <= timeline_length):
            raise ValueError("scene animation window is outside its timeline")

        window = slice(scene.start, scene.stop)
        self.xscale = xscale
        self.yscale = yscale
        self.xlim = _expanded_limits(self.x[window], xscale, xlim, "x")
        self.ylim = _expanded_limits(self.y[window], yscale, ylim, "y")
        if xlim is None:
            self.xlim = _include_explicit_ticks(self.xlim, xticks, xscale)
        if ylim is None:
            self.ylim = _include_explicit_ticks(self.ylim, yticks, yscale)
        self.xticks, self.xticklabels = _fixed_ticks(xscale, self.xlim, xticks)
        self.yticks, self.yticklabels = _fixed_ticks(yscale, self.ylim, yticks)
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.grid = bool(grid)
        self.line_kwargs = {"color": "#4cc9f0", "linewidth": 2.0, **(line_kwargs or {})}
        self.marker_kwargs = {
            "color": "#ff9f1c",
            "marker": "o",
            "linestyle": "none",
            "markersize": 6.0,
            **(marker_kwargs or {}),
        }
        self.start = int(scene.start)

    def __call__(self, ax: "Axes", frame: InsetFrame) -> None:
        stop = frame.snapshot + 1
        ax.set_facecolor((0.0, 0.0, 0.0, 0.82))
        ax.set_xscale(self.xscale)
        ax.set_yscale(self.yscale)
        ax.set_xticks(self.xticks, self.xticklabels)
        ax.set_yticks(self.yticks, self.yticklabels)
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.tick_params(colors="white", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("white")
        if self.title is not None:
            ax.set_title(self.title, color="white", fontsize=10)
        if self.xlabel is not None:
            ax.set_xlabel(self.xlabel, color="white", fontsize=9)
        if self.ylabel is not None:
            ax.set_ylabel(self.ylabel, color="white", fontsize=9)
        ax.grid(self.grid, color="white", alpha=0.18, linewidth=0.6)
        ax.plot(self.x[self.start:stop], self.y[self.start:stop], **self.line_kwargs)

        current_x = self.x[frame.snapshot]
        current_y = self.y[frame.snapshot]
        valid = np.isfinite(current_x) and np.isfinite(current_y)
        valid = valid and (self.xscale != "log" or current_x > 0)
        valid = valid and (self.yscale != "log" or current_y > 0)
        if valid:
            ax.plot([current_x], [current_y], **self.marker_kwargs)


def write_frame_manifest(scene_dir: str | Path, timesteps: list[float]) -> Path:
    path = Path(scene_dir) / FRAME_MANIFEST
    path.write_text(json.dumps({"timesteps": [float(value) for value in timesteps]}, indent=2) + "\n")
    return path


def render_scene_inset(scene: "Scene", scene_dir: str | Path, timesteps: list[float], dpi: int = 100) -> None:
    """Render an inset sequence and composition metadata for ``scene``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scene_dir = Path(scene_dir)
    inset_dir = scene_dir / INSET_DIRNAME
    if inset_dir.exists():
        shutil.rmtree(inset_dir)

    spec = scene.getInset()
    if spec is None:
        return
    inset_dir.mkdir(parents=True)
    times = scene.sys.getTime()
    redshifts = scene.sys.getZ()

    for frame_index, timestep in enumerate(timesteps):
        snapshot = int(round(timestep))
        if not np.isclose(timestep, snapshot):
            raise ValueError(f"inset timestep {timestep} does not identify a discrete snapshot")
        if snapshot < 0 or snapshot >= len(times):
            raise ValueError(f"inset timestep {timestep} is outside the scene timeline")
        fig, ax = plt.subplots(figsize=(spec.size[0] / dpi, spec.size[1] / dpi), dpi=dpi)
        fig.patch.set_alpha(0.0)
        frame = InsetFrame(
            scene=scene,
            frame_index=frame_index,
            timestep=float(timestep),
            snapshot=snapshot,
            time=float(times[snapshot]),
            redshift=float(redshifts[snapshot]),
        )
        try:
            spec.draw(ax, frame)
            fig.tight_layout(pad=0.5)
            fig.savefig(
                inset_dir / f"frame_{frame_index:04d}.png",
                dpi=dpi,
                transparent=True,
                facecolor=fig.get_facecolor(),
            )
        finally:
            plt.close(fig)

    metadata = {
        "frame_count": len(timesteps),
        "location": spec.location,
        "padding": spec.padding,
        "size": list(spec.size),
        "timesteps": [float(value) for value in timesteps],
    }
    (inset_dir / INSET_METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
