"""Optional third-party imports (2026-11-17; DIFFPM_REBUILD_PLAN.md section 1).

The production model no longer USES DISCO-DJ (tests/diffpm/smoke_no_discodj.py), but 15 legacy modules that the engine still loads
imported it at the top of the file, so the package could not be imported without it. Those lines now read

    get_fourier_grid = optional("discodj.core.grids", "get_fourier_grid")

`optional` returns the real object when the package is installed -- nothing changes for the legacy code paths and their gates -- and
otherwise a PLACEHOLDER that can be imported, passed around and even subclassed (a legacy class definition at module level), but
raises `MissingDependency` naming the symbol the moment it is called, instantiated or dereferenced.
"""
import importlib


class MissingDependency(ImportError):
    pass


class _MissingMeta(type):
    def __call__(cls, *a, **k):
        raise MissingDependency(f"{cls.__qualname__} needs the optional package '{cls._pkg}' (not installed); it is used by a legacy code "
                                f"path only -- the production model does not need it")

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise MissingDependency(f"{cls.__qualname__}.{name} needs the optional package '{cls._pkg}' (not installed)")


def _placeholder(module, name):
    return _MissingMeta(f"{module}.{name}", (), {"_pkg": module.split(".")[0]})


def optional(module, *names):
    """the named attributes of `module` (one object for one name, a tuple for several); placeholders if the import fails."""
    try:
        m = importlib.import_module(module)
        out = tuple(getattr(m, n) for n in names)
    except ImportError:
        out = tuple(_placeholder(module, n) for n in names)
    return out[0] if len(out) == 1 else out
