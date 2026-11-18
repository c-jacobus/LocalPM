"""Named DiffPM configurations (2026-11-17): the production tile of each resolution tier, as measured and gated.

    cfg = diffpm.presets.tile(512)                    dark matter only, 1x mesh, C = 512 tile
    cfg = diffpm.presets.tile(256, tracer="heft")     + HEFT with the potential-width FoG
    cfg = diffpm.presets.tile(512, mesh_factor=2, core=256)

Every preset is an ordinary `Config` with the tier's DEFAULTS made explicit, so a stored preset does not change meaning if a default
moves later. `TIERS` records, per tier, what the defaults are, what they cost on one A100-80GB and which gates stand behind them
(documentation/DIFFPM_DESIGN.md sections 6-9; numbers of 2026-11-16 / 17). The widths are in CELLS: the force-split scale is 7.2 cells at
every spacing, so buffer and ghost are 31.25 Mpc/h with an 8-cell floor.
"""
from __future__ import annotations

from .config import Config

TIERS = {
    512: dict(dx=1.953125, buffer=16, ghost=16, ic_levels=3, heft_fog=(30.0, 1.2), s3_levels=(4, 13),
              cost_c512=dict(dm="3.83 / 9.37 s (G = 8)", heft="4.91 / 8.12 s, 54.7 GiB"),
              gates="IC vs FFT + CAMB 3.6e-4; mosaic vs one wide-ghost tile ~1e-4 in power; vs Quijote -0.9 / -2.8 / -6.7% at k 0.1-0.2 / 0.2-0.3 / 0.3-0.5",
              tracers="HEFT and S3 calibrated on Abacus (LRG, satellite-rich); HEFT residual 0.64-0.68 x shot at k 0.05-0.2"),
    256: dict(dx=3.90625, buffer=8, ghost=8, ic_levels=3, heft_fog=(10.0, 2.2), s3_levels=(9, 13),
              cost_c512=dict(dm="4.02 / 7.88 s (an 8 Gpc^3 tile)"),
              gates="IC vs FFT + CAMB 3.1e-4; mosaic vs one wide-ghost tile 7e-4 at the lowest shell, <= 1e-4 above (16-cell ghost: 7e-6)",
              tracers="HEFT calibrated on Abacus: residual 0.91-0.98 x shot (LRG), 1.10-1.27 (satellite-rich; alpha ~3.5 is better); S3 resolves only "
                      "M >= 4e14 hosts -- use HEFT for galaxy samples, k <= 0.2"),
    128: dict(dx=7.8125, buffer=8, ghost=8, ic_levels=3, heft_fog=(30.0, 1.2), s3_levels=(13, 13),
              cost_c512=dict(),
              gates="IC vs FFT + CAMB 7.2e-4 (CPU gate); mosaic vs one wide-ghost tile 1.5e-4",
              tracers="uncalibrated: the 512-tier FoG values are carried over, S3 has one level"),
}


def tile(n_per_gpc=512, tracer="none", mesh_factor=1, core=512, with_ics=True, **over):
    """the tier's production tile as an explicit Config (buffer / ghost / steps written out)."""
    t = TIERS[n_per_gpc]
    kw = dict(n_per_gpc=n_per_gpc, mesh_factor=mesh_factor, core=core, buffer=t["buffer"], ghost=t["ghost"], tracer=tracer, with_ics=with_ics,
              n_steps={1: 8, 2: 16}[mesh_factor])
    kw.update(over)
    return Config(**kw)


def all_tiles(tracer="none"):
    return {n: tile(n, tracer) for n in TIERS}
