"""Persistent-compilation-cache hygiene for the engine's hand-written Pallas (Triton) kernels (2026-11-21).

jax keys its persistent compilation cache on the lowered StableHLO with debug info STRIPPED (jax/_src/cache_key.py), so a program's key
does not depend on source line numbers -- except for Pallas Triton kernels: each travels as a serialized Triton module inside the custom
call's `backend_config` string, written WITH its MLIR locations, and those locations carry up to `jax_traceback_in_locations_limit` (10)
frames of the Python call stack. Editing ANY file on a kernel's call path (lightcone_hmc_mosaic.py, lc_convf.py, ...) therefore changed the
key of every program containing a kernel -- nearly all of the tile's programs -- and a C = 512 relaunch recompiled from scratch (build
64 -> 228 s, first forward 49 -> 82 s, first gradient 72 -> 134 s) although nothing compiled had changed.

`install()` wraps jax's Triton lowering so the Triton module's locations are stripped before serialization (the same `strip-debuginfo`
pass jax applies to the outer module). The kernel's IR, and so its compiled code, is unchanged; only error messages from inside a
Triton kernel lose their Python line. Installed from `hyppm/__init__.py`; opt out with HYPPM_TRITON_STRIP_LOC=0.
"""
_DONE = []


def install():
    if _DONE:
        return
    _DONE.append(True)
    from hyppm.settings import ENV
    if ENV.get("HYPPM_TRITON_STRIP_LOC", "1") != "1":
        return
    try:
        from jax._src.pallas.triton import lowering as _tl
        from jax._src.lib.mlir import passmanager as _pm
    except Exception:  # noqa: BLE001  (no Triton backend in this jaxlib: nothing to patch)
        return
    _orig = _tl.lower_jaxpr_to_triton_module
    if getattr(_orig, "_hyppm_strip", False):
        return

    def lower_jaxpr_to_triton_module(*a, **k):
        res = _orig(*a, **k)
        mod = res.module
        with mod.context:
            _pm.PassManager.parse("builtin.module(strip-debuginfo)").run(mod.operation)
        return res

    lower_jaxpr_to_triton_module._hyppm_strip = True
    _tl.lower_jaxpr_to_triton_module = lower_jaxpr_to_triton_module
