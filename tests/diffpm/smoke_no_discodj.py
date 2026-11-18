"""Does the production model RUN without DISCO-DJ? (2026-11-16; DIFFPM_REBUILD_PLAN.md section 1: "after this the production path
imports no DISCO-DJ".)

`discodj` is replaced by a POISON package before anything is imported: every `import discodj...` / `from discodj.x import y`
succeeds (so the engine's legacy modules still load, including class definitions that subclass a DISCO-DJ class), but any object
taken from it raises on first USE (call / instantiation, attribute access), naming the symbol and logging who touched it. Then the ordinary smoke run (build, forward and gradient twice) of
tests/diffpm/smoke_model.py runs on top. A pass means no value in the model came from DISCO-DJ.

    python tests/diffpm/smoke_no_discodj.py '<json of Config overrides>' <tag>     -> results/smoke_diffpm_no_discodj.json
Also prints the list of modules that still IMPORT discodj (what must become lazy / be pruned before the package can ship without it)."""
import builtins
import collections
import os
import importlib.abc
import importlib.machinery
import json
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
USED, IMPORTERS = [], collections.defaultdict(set)


class DiscoDJUsed(RuntimeError):
    pass


class _PoisonMeta(type):
    def __call__(cls, *a, **k):
        USED.append(cls.__qualname__)
        raise DiscoDJUsed(f"DISCO-DJ symbol used at run time: {cls.__qualname__}(...)")

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        USED.append(f"{cls.__qualname__}.{name}")
        raise DiscoDJUsed(f"DISCO-DJ symbol used at run time: {cls.__qualname__}.{name}")


def _poison(qual):
    return _PoisonMeta(qual, (), {})                      # subclassing at import is allowed (a legacy class definition); INSTANTIATING raises


class _Mod(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        full = f"{self.__name__}.{name}"
        return sys.modules[full] if full in sys.modules else _poison(full)


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "discodj":
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return _Mod(spec.name)

    def exec_module(self, module):
        module.__path__ = []


class _Blocker(importlib.abc.MetaPathFinder):
    """NODJ_BLOCK=1 (2026-11-17): the stronger test -- `discodj` is NOT INSTALLED as far as Python can tell (every import of it raises
    ImportError), which is what a user without DISCO-DJ has. Needs the engine's legacy modules to import it through hyppm._optional."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "discodj":
            raise ImportError(f"{name}: DISCO-DJ is blocked for this test (NODJ_BLOCK=1)")


BLOCK = os.environ.get("NODJ_BLOCK", "0") == "1"
sys.meta_path.insert(0, _Blocker() if BLOCK else _Finder())
_imp = builtins.__import__


def _tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] == "discodj" and globals is not None:
        IMPORTERS[globals.get("__name__", "?")].add(name)
    return _imp(name, globals, locals, fromlist, level)


builtins.__import__ = _tracking_import

if __name__ == "__main__":
    import smoke_model
    over, tag = json.loads(sys.argv[1]), sys.argv[2]
    rec = dict(tag=tag, config=over, mode="blocked (not importable)" if BLOCK else "poisoned (importable, raises on use)")
    try:
        smoke_model.one(over, tag)
        rec["ran_without_discodj"] = True
    except (DiscoDJUsed, ImportError) as e:
        import traceback
        rec.update(ran_without_discodj=False, error=str(e), where=traceback.format_exc().splitlines()[-12:])
    rec["discodj_symbols_used"] = USED
    rec["modules_importing_discodj"] = {m: sorted(s) for m, s in sorted(IMPORTERS.items())}
    print(f"[nodj] {tag}: {('RAN without DISCO-DJ: ' + rec['mode']) if rec['ran_without_discodj'] else 'FAILED: ' + rec['error']}", flush=True)
    for line in rec.get("where", []):
        print("[nodj]   " + line, flush=True)
    print(f"[nodj] modules that still import discodj ({len(IMPORTERS)}): " + ", ".join(sorted(IMPORTERS)), flush=True)
    f = REPO / "results" / "smoke_diffpm_no_discodj.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    out[tag] = rec
    f.write_text(json.dumps(out, indent=1))
