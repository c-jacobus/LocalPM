"""The engine's settings layer (2026-11-17; DIFFPM_REBUILD_PLAN.md section 3.1, DIFFPM_DESIGN.md section 9).

Every engine module used to read its switches straight from `os.environ`. They now read them through `ENV`, a mapping with the same
interface, which looks in an EXPLICIT layer first and in the process environment second:

    from hyppm.settings import ENV
    ENV.get("LH_MF", "1")            # explicit layer -> os.environ -> default

* With nothing activated, `ENV` IS the environment: every read returns what `os.environ` would, so launchers and scripts that export
  variables behave exactly as before (the refactor is gated bit-for-bit, results/gate_lc_speed_equivalence_set_*.json).
* `activate(mapping, source)` installs explicit settings WITHOUT touching the environment: this is how `diffpm.Model(config)` hands a
  Config to the engine. An explicit setting beats an exported variable of the same name. Activating a value for a name that was
  already read with a DIFFERENT value is refused -- the module that read it has already acted on it.
* Every read is RECORDED (name, resolved value, where it came from): `snapshot()` is the complete list of switches a process actually
  consulted, written next to a run so that "what was this run configured with" has an exact answer (`write_snapshot`).
* WRITES (`ENV[name] = v`, `setdefault`, `update`, `pop`) go to `os.environ` as before: the engine sets a few variables that JAX / XLA
  read themselves (the allocator), and those must be real environment variables.

Still true after this change, and not hidden: the engine's modules evaluate most switches at IMPORT, so a process holds ONE
configuration. Passing the Config down removes the environment mutation and gives the record; several configurations in one process
needs the module-level constants moved into `build()` (rebuild plan section 3.2).
"""
import json
import os

_EXPLICIT = {}                      # name -> str value (the activated layer)
_SOURCE = {}                        # name -> label of who activated it
_READ = {}                          # name -> (value or None, "explicit:<label>" | "environment" | "default")
_MISSING = object()


class _Env:
    """os.environ's read interface over (explicit layer, environment); writes pass through to os.environ."""

    def _resolve(self, name):
        if name in _EXPLICIT:
            return _EXPLICIT[name], f"explicit:{_SOURCE[name]}"
        if name in os.environ:
            return os.environ[name], "environment"
        return _MISSING, "default"

    def get(self, name, default=None):
        v, src = self._resolve(name)
        if v is _MISSING:
            _READ[name] = (None if default is None else str(default), "default")
            return default
        _READ[name] = (v, src)
        return v

    def __getitem__(self, name):
        v, src = self._resolve(name)
        if v is _MISSING:
            raise KeyError(name)
        _READ[name] = (v, src)
        return v

    def __contains__(self, name):
        v, src = self._resolve(name)
        _READ.setdefault(name, (None if v is _MISSING else v, src if v is not _MISSING else "default"))
        return v is not _MISSING

    # ---- writes: the process environment, exactly as before
    def __setitem__(self, name, value):
        os.environ[name] = value

    def setdefault(self, name, value):
        v, _ = self._resolve(name)
        if v is not _MISSING:
            return v
        return os.environ.setdefault(name, value)

    def update(self, *a, **k):
        os.environ.update(*a, **k)

    def pop(self, name, *default):
        return os.environ.pop(name, *default)


ENV = _Env()


def activate(mapping, source="config"):
    """install explicit settings (name -> value; values are stored as strings, like environment variables). Call BEFORE the engine
    modules that read them are imported. Re-activating the same value is a no-op; changing a value that was already read is refused."""
    for name, value in mapping.items():
        value = str(value)
        if name in _READ and _READ[name][0] != value:
            raise RuntimeError(f"setting {name} was already read as {_READ[name][0]!r} ({_READ[name][1]}); it cannot become {value!r} in this "
                               f"process -- the engine is configured at import (one configuration per process)")
        if name in _EXPLICIT and _EXPLICIT[name] != value:
            raise RuntimeError(f"setting {name} is already {_EXPLICIT[name]!r} (from {_SOURCE[name]}); refusing {value!r} from {source}")
        _EXPLICIT[name], _SOURCE[name] = value, source


def explicit():
    return dict(_EXPLICIT)


_KEEP = ("hyppm", "hyppm.settings", "hyppm._optional")


def new_scope():
    """start a NEW engine configuration in this process (2026-11-17): forget the explicit layer and the read record, and drop the
    engine's modules from `sys.modules` so the next import evaluates them again under the settings activated next. Objects built from
    the previous import (a model's closures, its compiled functions) keep working -- they hold their own module objects -- so several
    configurations can coexist, each in its own set of module instances. Returns the previous scope's record.
    What does NOT change with a scope: anything JAX fixed at backend start (the device allocator, x64), and os.environ itself."""
    import sys
    prev = dict(explicit=dict(_EXPLICIT), settings=snapshot())
    _EXPLICIT.clear(); _SOURCE.clear(); _READ.clear()
    for name in [n for n in sys.modules if (n == "hyppm" or n.startswith("hyppm.")) and n not in _KEEP]:
        del sys.modules[name]
    return prev


def capture():
    """this scope as an object (2026-11-22, the nested tiers): the explicit layer, the read record and the engine's module instances.
    `restore(scope)` makes it the current one again -- needed because the engine still imports some modules lazily, at CALL time: a
    model built in an earlier scope would otherwise import them fresh under whichever scope is current."""
    import sys
    return dict(explicit=dict(_EXPLICIT), source=dict(_SOURCE), read=dict(_READ),
                modules={n: m for n, m in sys.modules.items() if (n == "hyppm" or n.startswith("hyppm.")) and n not in _KEEP})


def restore(scope):
    import sys
    for name in [n for n in sys.modules if (n == "hyppm" or n.startswith("hyppm.")) and n not in _KEEP]:
        del sys.modules[name]
    sys.modules.update(scope["modules"])
    for n, m in scope["modules"].items():                 # the parent packages' attributes point at this scope's instances again
        par, _, leaf = n.rpartition(".")
        if par in sys.modules:
            setattr(sys.modules[par], leaf, m)
    _EXPLICIT.clear(); _EXPLICIT.update(scope["explicit"])
    _SOURCE.clear(); _SOURCE.update(scope["source"])
    _READ.clear(); _READ.update(scope["read"])


def snapshot():
    """{name: {"value": ..., "source": ...}} for every setting read so far in this process, sorted by name."""
    return {n: dict(value=v, source=s) for n, (v, s) in sorted(_READ.items())}


def write_snapshot(path, extra=None):
    """the record of a run's configuration: every setting read (with its source) + whatever the caller adds (e.g. the Config)."""
    rec = dict(format="hyppm-settings-1", settings=snapshot())
    if extra:
        rec.update(extra)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return rec
