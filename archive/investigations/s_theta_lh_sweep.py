"""Sec 5 -- the T(k)/S_theta cosmology-robustness gate.

**Data-availability gap, reported honestly rather than papered over**: Quijote's own DEDICATED
derivative suite (paired, fixed-phase `sigma_8^+/-`, `Omega_m^+/-` sims specifically built for a
clean finite-difference derivative) is NOT present in this project's local copy
(`/pscratch/sd/c/cjacobus/Quijote/` has only `fiducial` (1 realization) and `latin_hypercube`
(~1163 realizations, each independently varying ALL FIVE cosmological parameters simultaneously
with an INDEPENDENT random phase -- not the matched-phase, single-parameter-perturbation design
sec 5.1 assumes)).

**Substitute, clearly scoped as approximate, not the literal spec**: each Latin Hypercube (LH)
sim provides its OWN IC (`disp_IC.npy`) and its OWN real N-body ground truth (`disp_z0.0.npy`) at
the SAME phase -- so a per-sim, MATCHED-PHASE `T_i(k) = sqrt(P_true,i(k)/P_model,i(k))` is a valid
measurement for that one sim. Regressing `ln T_i(k)` against each sim's own `ln(sigma_8)` (and
`ln(Omega_m)`, `ln(h)`, `ln(n_s)` as controls, since the LH design does not hold them fixed) across
many sims gives an APPROXIMATE partial-derivative estimate of `S_theta(k)` -- noisier and less
clean than a true paired derivative-sim finite difference (no shared phase across sims, and the
"perturbation" size is the sim's own LH-drawn value rather than a small controlled epsilon), but a
real, honest measurement given what is actually available, not a fabricated number.

Run at a REDUCED resolution (`RES_PM=512` matched to the native `RES_PART=512`, `N_P=6`) for
per-sim cost tractability within this session's time budget -- NOT the RES_PM=1024/N_P=16
production config used for the A1-A3 headline results. This is scoped explicitly as a
methodology proof-of-concept + a preliminary sensitivity estimate, not the rigorous, full-
resolution gate sec 5 formally specifies.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, run_no_split_lowmem_fp32safe, deconvolve_full, power_and_cross,
)

LH_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/latin_hypercube_numpy")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/s_theta_lh")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_PM = 512
Z_INIT = 127.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
CS = 1.0


def run_one_sim(sim_id, force=False):
    out_path = CACHE_DIR / f"sim{sim_id}_Tk.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return {k: d[k] for k in d.files}

    sim_dir = LH_DIR / str(sim_id)
    with open(sim_dir / "meta.json") as f:
        meta = json.load(f)
    boxsize = float(meta["BoxSize"])
    assert meta["disp_IC_is_1lpt"], f"sim {sim_id}: disp_IC is not confirmed 1LPT"

    cosmo_kwargs = dict(Omega_c=meta["Omega_m"] - meta["Omega_b"], Omega_b=meta["Omega_b"],
                        h=meta["h"], n_s=meta["n_s"], sigma8=meta["sigma_8"])
    t0 = time.time()

    disp_IC = onp.load(sim_dir / "disp_IC.npy")
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=cosmo_kwargs,
                       precision="double").with_timetables()
    cosmo = dj_cosmo.cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    gp_grid = (disp_IC / D_ai).astype(onp.float32)
    del disp_IC

    with jax.default_device(jax.devices("cpu")[0]):
        dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=boxsize, cosmo=cosmo_kwargs,
                          precision="double")
        q_grid = onp.asarray(dj_grid.q)

    n_part = RES_PM ** 3
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / boxsize))
    batch_size = max(1, n_part // 8)

    out = run_no_split_lowmem_fp32safe(cosmo, q_j, gp_j, jnp.float32(0.0), boxsize, RES_PM,
                                       A_INI, A_END, N_P, cs=CS, tau=tau, dtype_num=32,
                                       check_momentum=False, batch_size=batch_size)
    pos_model = onp.asarray(out["pos"]).astype(onp.float64)
    delta_model = onp.asarray(scatter_batched(jnp.asarray(pos_model), n_part, RES_PM, boxsize,
                                              64, 2, batch_size=n_part // 4))
    delta_model = deconvolve_full(delta_model, boxsize, worder=2)
    del pos_model

    disp_z0 = onp.load(sim_dir / "disp_z0.0.npy")
    pos_true = (q_grid.astype(onp.float64) + disp_z0.astype(onp.float64)).reshape(-1, 3)
    del disp_z0
    delta_true = onp.asarray(scatter_batched(jnp.asarray(pos_true), n_part, RES_PM, boxsize, 64, 2,
                                             batch_size=n_part // 4))
    delta_true = deconvolve_full(delta_true, boxsize, worder=2)
    del pos_true, q_grid

    k, P_model, P_true, r, nm = power_and_cross(delta_model, delta_true, boxsize,
                                                n_bins=RES_PM // 2)
    valid = nm > 0
    T = onp.where(P_model[valid] > 0, onp.sqrt(P_true[valid] / P_model[valid]), onp.nan)

    result = dict(k=k[valid], T=T, r=r[valid], sigma_8=meta["sigma_8"], Omega_m=meta["Omega_m"],
                 h=meta["h"], n_s=meta["n_s"], sim_id=sim_id)
    onp.savez(out_path, **result)
    print(f"[sim {sim_id}] sigma_8={meta['sigma_8']:.4f}, Omega_m={meta['Omega_m']:.4f}, "
         f"done in {time.time()-t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    import sys
    sim_ids = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else list(range(20))
    print(f"=== S_theta LH sweep: {len(sim_ids)} sims, RES_PM={RES_PM}, N_P={N_P} ===", flush=True)
    for sid in sim_ids:
        try:
            run_one_sim(sid)
        except Exception as e:
            print(f"[sim {sid}] FAILED: {e}", flush=True)
    print("DONE", flush=True)
