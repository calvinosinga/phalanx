"""Diagnostics that can run even if visualization packages are missing."""
from importlib.util import find_spec
from shutil import which


def checkEnvironment():
    """Return installed Python module locations and executable paths, or None."""
    result = {}
    for name in ("numpy", "pyvista", "matplotlib", "PIL"):
        spec = find_spec(name)
        result[name] = spec.origin if spec else None
    for name in ("pvpython", "ffmpeg"):
        result[name] = which(name)
    return result
