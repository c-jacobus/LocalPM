"""Session-2 follow-up critique, priority #6: 'eps_soft=0.4 is now a fitted parameter inside the
model with its cosmology-dependence untested. The cheap check: is the interior optimum still at
0.4 for a high-sigma_8 and a low-sigma_8 LH sim? If it moves, the gain you just measured is partly
self-cancelling.'

Reuses `s_theta_lh_sweep_a3.py`'s own established reduced-config pattern (RES_PM=RES_PART=512,
N_P=6, w=3, f=0.1, same `pm_pair_force_calibration_respm512.json` calibration table) but sweeps
`eps_soft_frac` at TWO cosmologies spanning this project's own already-used 12-sim LH set's sigma_8
range: sim 5 (sigma_8=0.929, the HIGH end) and sim 9 (sigma_8=0.623, the LOW end), vs the fiducial-
cosmology sweep's own already-established sigma_8=0.834 (Quijote fiducial).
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

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, deconvolve_full, power_and_cross
from stencil_pm_driver_gated import run_no_split_gated_stencil
from short_range_lagrangian import load_delta_f_table

LH_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/latin_hypercube_numpy")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/eps_soft_lh_check")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STENCIL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")

RES_PM = 512
Z_INIT = 127.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
CS = 1.0
W = 3
F = 0.1


def run_one(sim_id, eps_soft_frac, force=False):
    out_path = CACHE_DIR / f"sim{sim_id}_eps{eps_soft_frac}.npz"
    if out_path.exists() and not force:
        d = onp.load(out_path)
        return {k: d[k] for k in d.files}

    sim_dir = LH_DIR / str(sim_id)
    with open(sim_dir / "meta.json") as f:
        meta = json.load(f)
    boxsize = float(meta["BoxSize"])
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
    eps_soft = eps_soft_frac * dx_mesh
    calib_path = STENCIL_CACHE_DIR / "pm_pair_force_calibration_respm512.json"
    r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(
        dx_mesh, eps_soft=eps_soft, calib_path=calib_path)

    out = run_no_split_gated_stencil(
        cosmo, q_j, gp_j, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
        w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=F, K=1, cs=CS, tau=tau,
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
    ratio = onp.where(P_true[valid] > 0, P_model[valid] / P_true[valid], onp.nan)

    result = dict(k=k[valid], ratio=ratio, r=r[valid], sigma_8=meta["sigma_8"],
                 Omega_m=meta["Omega_m"], eps_soft_frac=eps_soft_frac, sim_id=sim_id)
    onp.savez(out_path, **result)
    print(f"[sim {sim_id}, eps={eps_soft_frac}] sigma_8={meta['sigma_8']:.4f}, "
         f"done in {time.time()-t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    import sys
    sim_id = int(sys.argv[1])
    eps_list = [float(e) for e in sys.argv[2:]] if len(sys.argv) > 2 else [0.3, 0.4, 0.6]
    print(f"=== eps_soft x LH cosmology check: sim={sim_id}, eps in {eps_list} ===", flush=True)
    for eps in eps_list:
        r = run_one(sim_id, eps)
        for kmax in (0.3, 0.5, 1.0):
            band = r["k"] <= kmax
            if not onp.any(band):
                continue
            dev = onp.abs(r["ratio"][band] - 1)
            print(f"    [sim {sim_id}, eps={eps}] k<={kmax}: max|P_ratio-1|={onp.nanmax(dev):.4f}",
                 flush=True)
    print("DONE", flush=True)
