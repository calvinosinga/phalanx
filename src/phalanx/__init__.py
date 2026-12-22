"""Halo catalogs, orbital hierarchies and visualization."""

__all__ = ["Halo", "System", "Event", "Apo", "Ifl", "Peri", "Scene",
           "check_environment", "checkEnvironment", "from_sparta"]


def __getattr__(name):
    if name in __all__:
        from . import viz
        return getattr(viz, name)
    raise AttributeError(name)
