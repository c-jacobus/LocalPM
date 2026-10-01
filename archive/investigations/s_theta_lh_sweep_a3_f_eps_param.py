"""Session-2, fifth follow-up critique, priority #1 (the highest-priority outstanding item): 'the
S_sigma8 negative is premature -- it was only measured at f=0.1 ... two runs, (f=0.25, eps=0.15)
and (f=0.25, eps=0.2), P_ratio and S_sigma8 both -- decide whether A3 is viable as an inference
mechanism at all.' Generalizes `s_theta_lh_sweep_a3_eps_param.py` to also vary `f` (not just
`eps_soft_frac`), same 12-sim LH ensemble, same reduced config (RES_PM=RES_PART=512, N_P=6).
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic, forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, deconvolve_full, power_and_cross
from stencil_pm_driver_gated import run_no_split_gated_stencil
from short_range_lagrangian import load_delta_f_table

LH_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/latin_hypercube_numpy")
STENCIL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")

RES_PM = 512
Z_INIT = 127.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
CS = 1.0
W = 3


def run_one_sim(sim_id, f, eps_soft_frac, cache_dir, force=False):
    out_path = cache_dir / f"sim{sim_id}_Tk.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return {k: d[k] for k in d.files}

    sim_dir = LH_DIR / str(sim_id)
    with open(sim_dir / "meta.json") as fh:
        meta = json.load(fh)
    boxsize = float(meta["BoxSize"])
    assert meta["disp_IC_is_1lpt"]
    assert boxsize == 1000.0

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

    dx_mesh = boxsize / RES_PM
    calib_path = STENCIL_CACHE_DIR / "pm_pair_force_calibration_respm512.json"
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(
        dx_mesh, eps_soft=eps_soft_frac * dx_mesh, calib_path=calib_path)

    out = run_no_split_gated_stencil(
        cosmo, q_j, gp_j, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
        w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=f, K=1, cs=CS, tau=tau,
        dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False)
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
    print(f"[sim {sim_id}] sigma_8={meta['sigma_8']:.4f}, done in {time.time()-t0:.1f}s",
         flush=True)
    return result


if __name__ == "__main__":
    f = float(sys.argv[1])
    eps_soft_frac = float(sys.argv[2])
    sim_ids = [int(s) for s in sys.argv[3:]] if len(sys.argv) > 3 else list(range(12))
    cache_dir = Path(f"/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/"
                    f"s_theta_lh_a3_f{f}_eps{eps_soft_frac}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== S_theta LH sweep, A3, f={f}, eps_soft_frac={eps_soft_frac}: {len(sim_ids)} sims ===",
         flush=True)
    for sid in sim_ids:
        try:
            run_one_sim(sid, f, eps_soft_frac, cache_dir)
        except Exception as e:
            print(f"[sim {sid}] FAILED: {e}", flush=True)
    print("DONE", flush=True)
