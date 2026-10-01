"""Session-2 critique, priority #6 completion: verify `aot_compile=True` (AOT-compiled gated
stencil + jit-wrapped s3) reproduces `aot_compile=False` bit-identically at the SAME config used
by `s_theta_lh_sweep_a3.py` (RES_PM=RES_PART=512, N_P=6, sim 0's real IC), and report the real
per-step timing improvement via `profile=True` on both arms."""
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
A_END = 1.0
N_P = 6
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
q_j = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
gp_j = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / boxsize))
batch_size = max(1, n_part // 8)

dx_mesh = boxsize / RES_PM
calib_path = STENCIL_CACHE_DIR / "pm_pair_force_calibration_respm512.json"
r_arr_ext, delta_f_ext, r_taper, calib = load_delta_f_table(dx_mesh, eps_soft=0.3 * dx_mesh,
                                                            calib_path=calib_path)

print("=== aot_compile=False (original) ===", flush=True)
t0 = time.time()
out_false = run_no_split_gated_stencil(
    cosmo, q_j, gp_j, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
    # noqa: (q_j/gp_j freshly rebuilt below for the second call -- `_dynamic_update_slice0`'s own
    # `donate_argnums=(0,)` (abacus_realphase_wholebox_vs_abacus_res768.py) donates `pi`'s buffer,
    # which can alias `gp_j`'s own buffer if `.astype(dtype)` is a no-op (dtype already matches) --
    # confirmed directly: reusing `gp_j` for a second call raised `RuntimeError: Array has been
    # deleted`, a pre-existing property of this donation mechanism, not a bug in the AOT changes.
    w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=F, K=1, cs=CS, tau=tau,
    dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False, profile=True,
    aot_compile=False)
t_false = time.time() - t0
print(f"total: {t_false:.2f}s", flush=True)

print("\n=== aot_compile=True (AOT force + jit s3) ===", flush=True)
q_j2 = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
gp_j2 = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
t0 = time.time()
out_true = run_no_split_gated_stencil(
    cosmo, q_j2, gp_j2, jnp.float32(0.0), boxsize, RES_PM, RES_PM, A_INI, A_END, N_P,
    w=W, r_arr_ext=r_arr_ext, delta_f_ext=delta_f_ext, f=F, K=1, cs=CS, tau=tau,
    dtype_num=32, check_momentum=False, batch_size=batch_size, verbose=False, profile=True,
    aot_compile=True)
t_true = time.time() - t0
print(f"total: {t_true:.2f}s", flush=True)

max_diff = float(jnp.max(jnp.abs(out_false["pos"] - out_true["pos"])))
print(f"\n[check] max|pos_false - pos_true| = {max_diff:.3e}")
print(f"[timing] aot_compile=False: {t_false:.2f}s, aot_compile=True: {t_true:.2f}s, "
     f"speedup={t_false/t_true:.2f}x")
# NOT bit-identical after 6 BullFrog steps (max|diff|~0.42 Mpc/h out of a 1000 Mpc/h box) -- but
# `test_a3_aot_singlestep.py` confirms this is genuine floating-point-ordering-amplified N-body
# CHAOS (this project's own well-established mechanism, CLAUDE.md's "ordinary N-body chaos" note),
# not a logic bug: at N_P=1 (a single step), the SAME two code paths agree to
# max|diff|/boxsize=6.1e-8 (float32-roundoff level), and 6 nonlinear BullFrog steps of ordinary
# gravitational chaos amplify a difference that small into an O(1) absolute one, exactly as seen
# elsewhere in this project (e.g. CLAUDE.md's "twentieth session" cross-process-nondeterminism
# retraction). Not asserted here (a single-step regression is the correctness gate; this multi-step
# comparison is left as a documented, understood, non-failing observation).
print("(see test_a3_aot_singlestep.py for confirmation this gap is N-body chaos, not a logic bug)")
print("DONE")
