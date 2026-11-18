"""diffpm.Model: the forward / gradient model behind ONE Config (documentation/DIFFPM_DESIGN.md sec 6).

The arithmetic is the existing engine's (hyppm.lightcone.lightcone_hmc_mosaic). Since 2026-11-17 the Config is PASSED DOWN: it is
translated into the engine's settings and installed in `hyppm.settings` (an explicit layer the engine reads before the process
environment) -- `os.environ` is not modified, and `model.record()` returns the Config together with every setting the engine actually
read and where each came from. The engine still evaluates most settings at import, so a process holds ONE Config: a second Model with
a different Config in the same process is refused (rebuild plan sec 3.2 removes that).
Cosmology: `Config.cosmo` + `Config.power_table` (a diffpm-pk-1 table of that cosmology) reach the engine too; the packaged table is
used for the Quijote fiducial.

    m = diffpm.Model(cfg)
    eps = m.noise(seed)                          white noise on the prior domain (m.shape)
    out, mat = m.forward(eps)                    out: the tracer field ("none": the matter field), mat: the matter field
    out, mat, cache = m.forward(eps, keep=True)  + what the gradient needs
    g = m.vjp(eps, cotangent, cache)             d <cotangent, out> / d eps
  without the IC stage (cfg.with_ics = False): the caller computes it once and reuses it
    ic = m.ic_stage(eps);  out, mat, cache = m.forward(eps, keep=True, ic=ic);  w = m.vjp(eps, cotangent, cache)
    -> w = dict(windows=[per tile group (psi_1, psi_2, delta_L) cotangents], coarse=...): the gradient stops at the IC windows.
"""
from __future__ import annotations

import os
import sys

from .config import Config
from .cosmology import QUIJOTE_FIDUCIAL

_ACTIVE = {}


def engine_env(cfg: Config, tiles=1, tiles_z=1, devices=1):
    """the engine's environment for this Config (every variable the translation sets; nothing else is read from the caller's
    environment for these choices)."""
    e = dict(
        HYPPM_PHYSICS="diffpm",
        HYPPM_IC_LEVELS="3",                                             # the BAO level is built for 512, 256 and 128 per Gpc/h
        CH_DX=repr(cfg.dx), LH_MF=str(cfg.mesh_factor), LH_NP=str(cfg.steps), CH_A_INI=repr(cfg.a_ini), CH_GHOST=str(cfg.G),
        LH_LR="lptbc", LH_IC="fftfree", LH_NCH=str(tiles), LH_NZ=str(tiles_z), LH_NDEV=str(devices), LH_DEVCACHE="full",
        LH_BWD_FCACHE="1" if cfg.field_cache else "0",
        PG_PALLAS={"auto": "auto", "off": "0"}[cfg.hand_kernels], PG_PALLAS_PAINT={"auto": "auto", "off": "0"}[cfg.hand_kernels],
        LH_ALLOC=cfg.allocator,
    )
    if cfg.cosmo != QUIJOTE_FIDUCIAL or cfg.power_table is not None:
        assert cfg.power_table is not None, "a cosmology other than the packaged Quijote fiducial needs Config.power_table (a diffpm-pk-1 table)"
        import json
        e.update(HYPPM_COSMO_PARAMS=json.dumps(cfg.cosmo.to_dict(), sort_keys=True), HYPPM_PK_TABLE=os.path.abspath(cfg.power_table))
    if cfg.tracer == "none":
        e.update(LH_TRACER="none")
    elif cfg.tracer == "heft":
        e.update(LH_TRACER="heft")                         # potential-width FoG is the engine's HEFT default
    else:                                                  # "s3": the split collapse-tracer ladder (3 hats, centrals + satellites, + matter)
        # hats over the collapse levels this spacing resolves (hs_collapse_anneal.resolved_levels: 10 / 5 / 1 at 512 / 256 / 128 per Gpc/h)
        e.update(LH_TRACER="ladder", LH_TRACER_BASIS=str({512: 3, 256: 3, 128: 1}[cfg.n_per_gpc]), LH_TRACER_SPLIT="1", LH_TRACER_MATTER="1")
    return e


class Model:
    def __init__(self, cfg: Config, tiles=1, tiles_z=1, devices=1, verbose=True):
        assert cfg.lightcone, "DiffPM v1 facade: the snapshot mode is not wired yet (the engine's lightcone model only)"
        assert cfg.a_end == 1.0
        key = (cfg, tiles, tiles_z, devices)
        env = engine_env(cfg, tiles, tiles_z, devices)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        from hyppm import settings
        if key not in _ACTIVE:
            # a Config this process has not built: its OWN instances of the engine's modules, imported under its own settings
            # (settings.new_scope: the modules of an earlier Config stay alive in that Model's closures). The JAX backend is shared:
            # the allocator and float width are fixed by the first Model.
            if _ACTIVE or "hyppm.lightcone.lightcone_hmc_mosaic" in sys.modules:
                if not _ACTIVE:
                    raise RuntimeError("the engine was imported before diffpm.Model configured it (its settings are already read)")
                settings.new_scope()
            settings.activate(env, "diffpm.Config")        # the Config reaches the engine here; os.environ is not touched
            from hyppm.lightcone import lightcone_hmc_mosaic as LH
            assert abs(LH.DX - cfg.dx) < 1e-9 and LH.MF == cfg.mesh_factor and LH.TRACER_KIND == env["LH_TRACER"], "engine / Config mismatch"
            _ACTIVE[key] = (LH, LH.build(cfg.core, cfg.B), settings.snapshot)
            self._record = None
        LH, self._m, _snap = _ACTIVE[key]
        self.cfg, self.env, self._LH = cfg, env, LH
        self._settings_at_build = _snap()                  # this Config's settings as read while it was built
        self.shape = tuple(self._m["shape"])
        if verbose:
            print(f"[diffpm] {cfg.n_per_gpc} per Gpc/h (dx {cfg.dx:g}), mesh {cfg.mesh_factor}x, {cfg.steps} steps from a = {cfg.a_ini:g}, "
                  f"tile {cfg.core} + {cfg.B} buffer + {cfg.G} ghost, tracer {cfg.tracer}, IC stage {'in' if cfg.with_ics else 'outside'} "
                  f"the model; prior domain {self.shape}", flush=True)

    def noise(self, seed=0):
        import jax
        return jax.random.normal(jax.random.PRNGKey(seed), self.shape, self._LH.DT)

    def ic_stage(self, eps):
        """the IC stage alone (white noise -> per-tile displacement / delta_L windows): pass the result as forward(ic=)."""
        return self._m["ic_stage"](eps)

    def forward(self, eps, keep=False, ic=None, **kw):
        if not self.cfg.with_ics:
            assert ic is not None, "Config.with_ics is False: compute ic = model.ic_stage(eps) once and pass it"
        return self._m["forward"](eps, keep=keep, ic=ic, **kw)

    def vjp(self, eps, cotangent, cache, **kw):
        """d <cotangent, tracer field> / d eps; with Config.with_ics False it stops at the IC windows (a dict, see the module doc)."""
        return self._m["grad_through"](eps, cotangent, cache, ic_adjoint=self.cfg.with_ics, **kw)

    def record(self):
        """the run's configuration record: the Config and EVERY engine setting read so far, with its source
        ("explicit:diffpm.Config" | "environment" | "default")."""
        return dict(format="diffpm-run-1", config=self.cfg.to_dict(), engine_settings=self._settings_at_build)

    def write_record(self, path):
        import json
        rec = self.record()
        with open(str(path) + ".tmp", "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        os.replace(str(path) + ".tmp", path)
        return rec

    @property
    def last(self):
        return self._m["last"]
