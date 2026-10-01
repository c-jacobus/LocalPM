"""T(k) in the geometry production inference ACTUALLY uses: the aperiodic 1 Gpc/h chunk
(`abacus_1gpc_config`, real Abacus phases, open BC + buffer + 2LPT ghosts + particle-inflow BC,
ghost-decoupled, `hyppm.chunked.run_chunk` with its own production defaults).

WHY this is not just a repeat of the periodic measurement. Absorbability depends on the SHAPE of
the transfer function, and the aperiodic machinery adds two channels the periodic whole-box run
does not have:

  1. the open-boundary/buffer/2LPT-ghost channel itself, and
  2. `apply_correction=True`, which is `run_chunk`'s own DEFAULT but whose coefficients were fitted
     and validated against a PERIODIC reference -- MOVING_MESH_RESULTS.md already recorded that
     applying them in an open-boundary context made `P(k)` measurably WORSE, "an untested
     extrapolation that this result suggests does not hold cleanly".

Neither channel needs external ground truth to be characterised, because what absorbability needs
is the transfer function's SHAPE, and a shape is a ratio:

  * `T_corr(k)^2   = P(apply_correction=True) / P(apply_correction=False)`  -- the production
    default's own transfer in the geometry it is actually used in.
  * `T_bound(k)^2  = P(aperiodic) / P(periodic, same local box, same particles, same dx)`  -- the
    whole boundary channel's own transfer.

Each is then fitted with the same two nuisance families `tk_absorption_test.py` uses, and the
residual misfit is what decides whether a smooth T(k) can absorb it. A ratio cannot tell us
distance-to-truth (the periodic same-box arm is the WORSE physical model -- it is missing the
super-box tidal field the aperiodic chunk imports), and that is not what is being asked here.

FORCE-MESH NOTE, recorded rather than worked around: `res_local` is locked to the window's own cell
count in `run_chunk` -- the ghost faces are built as `phi_for_ghosts[idx_x_lo][idx_y][:, idx_z]`
with `idx_x = fine_range_to_coarse_idx(lo_x, hi_x, ...)`, i.e. shape `(hi_x-lo_x)^2`, which must
match `phi_c`'s own face shape. So the force mesh CANNOT be decoupled from the physical window
without reworking the ghost indexing. This config's own `dx_local=3.4722` Mpc/h sits between the
periodic `res_pm=320` (`dx=3.125`) and `res_pm=288` (`dx=3.472`) points, i.e. it IS "at this
depth"; a finer aperiodic arm would need a rebuilt window and is out of scope here.

Usage: python3 tk_absorption_aperiodic.py run <aperiodic|aperiodic_nocorr|periodic> [--np N]
       python3 tk_absorption_aperiodic.py analyze
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from hyppm import driver, hyperbolic, kernelsplit
from hyppm.chunked import run_chunk

import abacus_1gpc_config as cfg

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/tk_aperiodic")
D.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_arm(arm, n_p):
    m = cfg.build_forward_model()
    gp, gm = m["bare_delta_to_gp_gm"](m["delta_ini_true_bare"])
    cosmo = m["cosmo"]
    kw = dict(
        res_local=cfg.RES_LOCAL, boxsize_local=cfg.BOXSIZE_LOCAL, dx_local=cfg.DX,
        res_ghost=cfg.RES_SUPER_GHOST, boxsize_ghost=cfg.BOXSIZE_SUPER, dx_ghost=cfg.DX_GHOST,
        lo_x=-cfg.BUF_CELLS, hi_x=cfg.RES_CORE + cfg.BUF_CELLS,
        lo_y=-cfg.BUF_CELLS, hi_y=cfg.RES_CORE + cfg.BUF_CELLS,
        lo_z=-cfg.BUF_CELLS, hi_z=cfg.RES_CORE + cfg.BUF_CELLS,
        a_ini=cfg.A_INI, a_end=cfg.A_END_CHAIN, n_p=n_p, cs=1.0, shell_width=10,
        chunk_size_local=cfg.RES_LOCAL ** 3 // 8,
        chunk_size_ghost=cfg.RES_SUPER_GHOST ** 3 // 8,
        n_chunks_ghost=cfg.N_CHUNKS_GHOST,
        apply_correction=True, warm_start_predictor="growth_scaled",
        warmstart_step0=1000, warmstart_per_step=0, use_checkpoint=False)

    q_ghost, gp_ghost, gm_ghost = cfg.build_ghost_kernels()
    q_ghost = jnp.asarray(q_ghost, dtype=jnp.float64).reshape(-1, 3)
    gp_ghost = jnp.asarray(gp_ghost, dtype=jnp.float64).reshape(-1, 3)
    gm_ghost = jnp.asarray(gm_ghost, dtype=jnp.float64).reshape(-1, 3)
    q_local = jnp.asarray(onp.asarray(
        __import__("discodj").DiscoDJ(dim=3, res=cfg.RES_LOCAL, boxsize=cfg.BOXSIZE_LOCAL,
                                      cosmo=cfg.COSMO_KWARGS, precision="double").q),
        dtype=jnp.float64).reshape(-1, 3)

    t0 = time.time()
    if arm == "periodic":
        # Same local box, same particles, same dx -- PERIODIC solve, so the only difference from
        # the `aperiodic` arm is the boundary treatment. Uses driver.run_no_split with the SAME
        # apply_correction default run_chunk uses, so the ratio isolates the boundary channel.
        out = driver.run_no_split(cosmo, q_local, gp, gm, cfg.BOXSIZE_LOCAL, cfg.RES_LOCAL,
                                  cfg.A_INI, cfg.A_END_CHAIN, n_p, cs=1.0,
                                  tau=float(hyperbolic.critical_damping(
                                      1.0, 2 * onp.pi / cfg.BOXSIZE_LOCAL)),
                                  dtype_num=64, apply_correction=True, check_momentum=False,
                                  warm_start_predictor="growth_scaled")
        pos = out["pos"] if isinstance(out, dict) else out[0]
    else:
        if arm == "aperiodic_nocorr":
            kw["apply_correction"] = False
        pos, n_part, _, _ = run_chunk(cosmo, q_local, gp, gm, q_ghost, gp_ghost, gm_ghost, **kw)
    t_dyn = time.time() - t0
    mesh0 = jnp.zeros((cfg.RES_LOCAL,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, pos, q_local.shape[0], cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL,
                                dtype_num=64, worder=2))
    onp.save(D / f"delta_{arm}_np{n_p}.npy", delta.astype(onp.float32))
    (D / f"meta_{arm}_np{n_p}.json").write_text(json.dumps(
        {"arm": arm, "n_p": n_p, "t_dyn_s": t_dyn, "res_local": cfg.RES_LOCAL,
         "dx_local": cfg.DX, "boxsize_local": cfg.BOXSIZE_LOCAL}, indent=1))
    print(f"{arm}: t_dyn={t_dyn:.1f}s, delta std={delta.std():.4f}", flush=True)
    print("DONE", flush=True)


def analyze(n_p=8):
    """Ratios of the three arms over the CORE region only (the buffer is not part of the
    deliverable volume), then the same two nuisance fits `tk_absorption_test.py` uses."""
    from scipy.optimize import least_squares
    from abacus_realphase_wholebox_vs_abacus_res768 import _k_bins, _bin_radially

    res, box, buf, core = cfg.RES_LOCAL, cfg.BOXSIZE_LOCAL, cfg.BUF_CELLS, cfg.RES_CORE
    sl = slice(buf, buf + core)
    box_core = core * cfg.DX
    kmag, edges = _k_bins((core,) * 3, box_core, n_bins=core // 2)

    def pk(arm):
        f = D / f"delta_{arm}_np{n_p}.npy"
        if not f.exists():
            return None
        d = onp.load(f).astype(onp.float64)[sl, sl, sl]
        d = d - d.mean()
        fk = onp.fft.rfftn(d)
        P = onp.abs(fk) ** 2 * box_core ** 3 / core ** 6
        k, Pb, nm = _bin_radially(P, kmag, edges)
        return k, Pb, nm

    got = {a: pk(a) for a in ("aperiodic", "aperiodic_nocorr", "periodic")}
    missing = [a for a, v in got.items() if v is None]
    if missing:
        print(f"missing arms: {missing}")
    pairs = [("T_corr  (aperiodic corr=True / corr=False)", "aperiodic", "aperiodic_nocorr"),
             ("T_bound (aperiodic / periodic same box)", "aperiodic", "periodic")]
    out = {"n_p": n_p, "res_local": res, "dx_local": cfg.DX, "boxsize_core": box_core,
           "pairs": []}
    for name, a, b in pairs:
        if got[a] is None or got[b] is None:
            print(f"\n{name}: SKIPPED (arm missing)"); continue
        k, Pa, nm = got[a]
        _, Pb2, _ = got[b]
        T = onp.sqrt(onp.maximum(Pa / Pb2, 0.0))
        print(f"\n{'='*76}\n{name}\n{'='*76}")
        rec = {"pair": name}
        for kmax in (0.456, 0.1):
            m = (k > 0) & (k <= kmax) & onp.isfinite(T)
            if m.sum() < 4:
                continue
            w = onp.sqrt(nm[m])
            print(f"  [k<={kmax}]  bins={m.sum()}  T range {T[m].min():.4f}..{T[m].max():.4f}"
                  f"   max|T-1| = {onp.max(onp.abs(T[m]-1))*100:.2f}%")
            entry = {"band": f"k<={kmax}", "T_min": float(T[m].min()),
                     "T_max": float(T[m].max()),
                     "max_abs_T_minus_1": float(onp.max(onp.abs(T[m] - 1)))}
            for fname, model, p0 in (
                    ("poly 1-c1k^2-c2k^4",
                     lambda c, kk: 1.0 - c[0] * kk ** 2 - c[1] * kk ** 4, [0.5, 0.0]),
                    ("T^2=1/(1+(k/k0)^n)",
                     lambda c, kk: 1.0 / onp.sqrt(1.0 + (kk / (abs(c[0]) + 1e-6))
                                                  ** (abs(c[1]) + 1e-6)), [0.5, 2.0])):
                sol = least_squares(lambda c: (model(c, k[m]) - T[m]) * w, p0)
                misfit = T[m] / model(sol.x, k[m]) - 1.0
                print(f"    {fname:22s} max|misfit| = {onp.max(onp.abs(misfit))*100:6.3f}%"
                      f"   rms = {onp.sqrt(onp.mean(misfit**2))*100:6.3f}%")
                entry[fname] = {"max_abs_misfit": float(onp.max(onp.abs(misfit))),
                                "rms_misfit": float(onp.sqrt(onp.mean(misfit ** 2)))}
            rec.setdefault("bands", []).append(entry)
        out["pairs"].append(rec)
    q = RESULTS_DIR / "tk_absorption_aperiodic.json"
    q.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {q}")


if __name__ == "__main__":
    npv = 8
    if "--np" in sys.argv:
        npv = int(sys.argv[sys.argv.index("--np") + 1])
    if sys.argv[1] == "run":
        run_arm(sys.argv[2], npv)
    elif sys.argv[1] == "analyze":
        analyze(npv)
