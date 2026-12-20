"""Phalanx halo-system animation helpers."""


from .environment import checkEnvironment
from .containers import Halo, System, Event, Peri, Apo, Ifl
from .load_sparta import makeHalo as from_sparta

check_environment = checkEnvironment


def __getattr__(name):
    if name == "Scene":
        try:
            from .api import Scene
        except ModuleNotFoundError as exc:
            if exc.name in {"pyvista", "matplotlib", "PIL"}:
                raise ImportError("Install visualization dependencies with pip install '.[viz]'") from exc
            raise
        return Scene
    raise AttributeError(name)
