"""Gate W-TSC (SAMPLING_RESULTS.md 9.13): `run_chunk(worder=3)` -- TSC for every deposit and the force gather.

W-TSC1  periodic-limit momentum (the chunk IS the whole box, buffer 0, step 0): |mean A| / rms A < 1e-4, the same bar
        as CIC (archive/investigations/verify_chunk_momentum_periodic_limit.py); both orders reported.
W-TSC2  a genuine open chunk still imports a net tidal force (|mean A| / rms A > 1e-4): the check is not vacuous.
W-TSC3  the default is unchanged: worder=2 explicit == default, bit for bit.
W-TSC4  smoothness: d/dh of a scalar of the final positions along a random IC direction, adjoint vs central FD at
        h = 1e-3 / 1e-4 / 1e-5. TSC must agree at EVERY h (C^1 forward); CIC is reported for comparison (kinks make the
        large-h FD disagree). Pass: TSC rel. error <= 1e-4 at all three h.
W-TSC5  TSC and CIC final positions agree to a small fraction of a cell (the same physics, a different window).
Writes results/gate_w_run_chunk_tsc.json. Runs on CPU in ~2 min (JAX_PLATFORMS=cpu)."""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj import DiscoDJ

from hyppm.chunked import run_chunk

RES, BOX = 32, 200.0
DX = BOX / RES
CK = dict(Omega_c=0.26589017566477285, Omega_b=0.049301692328524445, h=0.6736, n_s=0.9649, sigma8=0.8079)
OUT = Path(__file__).resolve().parents[1] / "results" / "gate_w_run_chunk_tsc.json"


def _ics(res, box, seed):
    dj = (DiscoDJ(dim=3, res=res, boxsize=box, cosmo=CK, precision="double").with_timetables()
          .with_linear_ps(transfer_function="Eisenstein-Hu").with_ics(white_noise_space="real", seed=seed)
          .with_lpt(n_order=2, exact_growth=True))
    f = lambda a: jnp.asarray(onp.asarray(a), dtype=jnp.float64).reshape(-1, 3)
    return dj.cosmo, f(dj.q), f(dj._lpt.psi["psi_1"]), f(dj._lpt.psi["psi_2_ex"])


def _common(**kw):
    c = dict(res_local=RES, boxsize_local=BOX, dx_local=DX, res_ghost=RES, boxsize_ghost=BOX, dx_ghost=DX,
             lo_x=0, hi_x=RES, lo_y=0, hi_y=RES, lo_z=0, hi_z=RES, a_ini=1.0 / 50.0, a_end=1.0 / 49.0, n_p=1, cs=1.0,
             shell_width=0, apply_correction=True, warm_start_predictor="growth_scaled", warmstart_step0=200,
             warmstart_per_step=0, use_checkpoint=False, return_last_force=True)
    c.update(kw)
    return c


def test_w_run_chunk_tsc():
    rec = {}
    cosmo, q, gp, gm = _ics(RES, BOX, 0)
    # W-TSC1 / 3
    for wo in (2, 3):
        _, _, _, _, A = run_chunk(cosmo, q, gp, gm, q, gp, gm, **_common(worder=wo))
        rec[f"periodic_mean_over_rms_worder{wo}"] = float(jnp.linalg.norm(A.mean(0)) / jnp.sqrt(jnp.mean(A ** 2)))
    _, _, _, _, A_def = run_chunk(cosmo, q, gp, gm, q, gp, gm, **_common())
    _, _, _, _, A_2 = run_chunk(cosmo, q, gp, gm, q, gp, gm, **_common(worder=2))
    rec["default_vs_worder2_maxabs"] = float(jnp.max(jnp.abs(A_def - A_2)))
    # W-TSC2: a genuine open chunk
    core, buf = 16, 8
    nl = core + 2 * buf
    _, ql, gpl, gml = _ics(nl, nl * DX, 1)
    co = _common(res_local=nl, boxsize_local=nl * DX, lo_x=-buf, hi_x=core + buf, lo_y=-buf, hi_y=core + buf,
                 lo_z=-buf, hi_z=core + buf, shell_width=4, worder=3)
    _, _, _, _, Ao = run_chunk(cosmo, ql, gpl, gml, q, gp, gm, **co)
    rec["open_mean_over_rms_worder3"] = float(jnp.linalg.norm(Ao.mean(0)) / jnp.sqrt(jnp.mean(Ao ** 2)))
    # W-TSC4 / 5: several BullFrog steps, a scalar of the final positions, adjoint vs FD along a random direction
    many = _common(a_ini=0.02, a_end=1.0, n_p=4, return_last_force=False, use_checkpoint=True)
    v = jax.random.normal(jax.random.PRNGKey(7), gp.shape)
    w_ = jax.random.normal(jax.random.PRNGKey(8), gp.shape)
    xs = {}
    for wo in (2, 3):
        def f(t, wo=wo):
            x = run_chunk(cosmo, q, gp + t * v, gm, q, gp + t * v, gm, **{**many, "worder": wo})[0]
            xs[wo] = x
            return jnp.sum(w_ * jnp.sin(2 * onp.pi * x / BOX))
        g_ad = float(jax.grad(f)(0.0))
        fd = {h: (float(f(h)) - float(f(-h))) / (2 * h) for h in (1e-3, 1e-4, 1e-5)}
        rec[f"grad_worder{wo}"] = dict(adjoint=g_ad, fd={str(h): v_ for h, v_ in fd.items()},
                                       rel={str(h): abs(v_ - g_ad) / abs(g_ad) for h, v_ in fd.items()})
    x2 = run_chunk(cosmo, q, gp, gm, q, gp, gm, **{**many, "worder": 2})[0]
    x3 = run_chunk(cosmo, q, gp, gm, q, gp, gm, **{**many, "worder": 3})[0]
    dxp = (x3 - x2 + BOX / 2) % BOX - BOX / 2
    rec["tsc_vs_cic_position_rms_cells"] = float(jnp.sqrt(jnp.mean(dxp ** 2)) / DX)
    ok = (rec["periodic_mean_over_rms_worder3"] < 1e-4 and rec["open_mean_over_rms_worder3"] > 1e-4
          and rec["default_vs_worder2_maxabs"] == 0.0 and max(rec["grad_worder3"]["rel"].values()) <= 1e-4
          and rec["tsc_vs_cic_position_rms_cells"] < 0.1)
    rec["pass"] = bool(ok)
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    assert ok, rec


if __name__ == "__main__":
    test_w_run_chunk_tsc()
