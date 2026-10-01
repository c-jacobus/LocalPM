"""Follow-up to test_a3_aot_regression.py's own failure (max|diff|=0.42 after 6 steps): check
whether this is genuine floating-point-ordering-amplified N-body CHAOS (this project's own
well-established mechanism, CLAUDE.md's "ordinary N-body chaos" note) rather than a logic bug in
the AOT wiring, by comparing at N_P=1 (a single step) instead of 6."""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from hyppm import hyperbolic, forcesplit

from stencil_pm_driver_gated import run_no_split_gated_stencil
from short_range_lagrangian import load_delta_f_table

LH_DIR = Path("/pscratch/sd/c/cjacobus/Quijote/Training/latin_hypercube_numpy")
STENCIL_CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/stencil_pm")

RES_PM = 512
Z_INIT = 127.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0 / (1.0 + 100.0)  # a SHORT step, not all the way to z=0 -- isolates the per-step
                             # divergence instead of amplifying it over the full schedule
N_P = 1
CS = 1.0
W = 3
F = 0.1

sim_id = 0
sim_dir = LH_DIR / str(sim_id)
with open(sim_dir / "meta.json") as fh:
    meta = json.load(fh)
boxsize = float(meta["BoxSize"])
cosmo_kwargs = dict(Omega_c=meta["Omega_m"] - meta["Omega_b"], Omega_b=meta["Omega_b"],
                    h=meta["h"], n_s=meta["n_s"], sigma8=meta["sigma_8"])

disp_IC = onp.load(sim_dir / "disp_IC.npy")
dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double").with_timetables()
cosmo = dj_cosmo.cosmo
D_ai = float(forcesplit.growth_D(cosmo, A_INI))
gp_grid = (disp_IC / D_ai).astype(onp.float32)
del disp_IC

with jax.default_device(jax.devices("cpu")[0]):
    dj_grid = DiscoDJ(dim=3, res=RES_PM, boxsize=boxsize, cosmo=cosmo_kwargs, precision="double")
    q_grid = onp.asarray(dj_grid.q)

n_part = RES_PM ** 3
tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / boxsize))
batch_size = max(1, n_part // 8)

dx_mesh = boxsize / RES_PM
calib_path = STENCIL_CACHE_DIR / "pm_pair_force_calibration_respm512.json"
r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=0.3 * dx_mesh,
                                                            calib_path=calib_path)

def fresh_ics():
    q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    return q_j, gp_j

q_j, gp_j = fresh_ics()
out_false = run_no_split_gated_stencil(
    cosmo, q_j, gp_j, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
    w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=F, K=1, cs=CS, tau=tau,
    dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False, profile=False,
    aot_compile=False)

q_j2, gp_j2 = fresh_ics()
out_true = run_no_split_gated_stencil(
    cosmo, q_j2, gp_j2, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
    w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=F, K=1, cs=CS, tau=tau,
    dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False, profile=False,
    aot_compile=True)

diff = jnp.abs(out_false["pos"] - out_true["pos"])
max_diff = float(jnp.max(diff))
mean_diff = float(jnp.mean(diff))
rel_diff = max_diff / boxsize
print(f"[N_P=1, single BullFrog step] max|diff|={max_diff:.3e}, mean|diff|={mean_diff:.3e}, "
     f"max_diff/boxsize={rel_diff:.3e}")
print("DONE")
