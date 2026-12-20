"""Compatibility for existing tools.phalanx imports in a nested checkout."""
from pathlib import Path

__path__ = [str(Path(__file__).parent / "src" / "phalanx")]

from .public import (
    Apo, Event, Halo, Ifl, Peri, System, check_environment, checkEnvironment,
    from_sparta, __getattr__,
)
