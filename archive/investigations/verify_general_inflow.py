import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from abacus_ic_recovery_test import ABACUS_COSMO_KWARGS
from abacus_matched_ic_500mpc_openboundary_full2000 import patch_bwt, build_full_kernels
from abacus_openboundary_inflow_core import (run_open_buffered_subbox_inflow_checkpointed,
                                             run_open_buffered_subbox_inflow_checkpointed_general)

patch_bwt()
q, gp, gm = build_full_kernels()
cosmo = (DiscoDJ(dim=3, res=4, boxsize=2000.0, cosmo=ABACUS_COSMO_KWARGS, precision="double")
        .with_timetables().cosmo)

lo, hi = -30, 174
ref = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_matched_ic_500mpc_ob_full2000/pos_local_sw10.npz")["pos_local"]

pos_general, n1, b1, r1 = run_open_buffered_subbox_inflow_checkpointed_general(
    cosmo, jnp.asarray(q, dtype=jnp.float64), jnp.asarray(gp, dtype=jnp.float64),
    jnp.asarray(gm, dtype=jnp.float64), lo, hi, lo, hi, lo, hi, shell_width=10,
    n_chunks_ghost=32, apply_correction=True, warm_start_predictor="growth_scaled",
    warmstart_step0=1000, warmstart_per_step=0)
pos_general = onp.asarray(pos_general)
rel = onp.linalg.norm(pos_general - ref) / onp.linalg.norm(ref)
print(f"general-fn (cubic lo=hi on all axes) vs cached cubic-wrapper reference: rel diff={rel:.3e}")
assert rel < 1e-5, "MISMATCH -- general function does not reproduce the cubic case!"
print("PASS")
