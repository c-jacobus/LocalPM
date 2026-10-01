"""Verification ladder step 1 for `run_no_split_production_scan.py`: bit-identical regression
against the existing UNROLLED `run_no_split_production` at a small scale where both fit, both with
and without `apply_correction` -- before trusting the scan version at res_pm=768."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj import DiscoDJ
from hyppm import forcesplit, hyperbolic

from run_no_split_production import run_no_split_production
from run_no_split_production_scan import run_no_split_production_scan

RES, RES_PM, BOXSIZE = 48, 48, 300.0
Z_INIT, N_P = 49.0, 6
A_INI, A_END = 1.0 / (1.0 + Z_INIT), 1.0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = float(hyperbolic.critical_damping(CS, K_F))

dj = (DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
      .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
      .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
      .with_lpt(n_order=2, exact_growth=True))
cosmo = dj.cosmo
q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
gp, gm = forcesplit.extract_kernels(dj._lpt.psi)
gp = jnp.asarray(onp.asarray(gp)).reshape(-1, 3)
gm = jnp.asarray(onp.asarray(gm)).reshape(-1, 3)

out_unrolled = run_no_split_production(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                                       cs=CS, tau=TAU, apply_correction=True, check_momentum=False)
for subcycle_unroll in (1, 2, 4, 8):
    out_scan = run_no_split_production_scan(cosmo, q, gp, gm, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                                            cs=CS, tau=TAU, apply_correction=True, check_momentum=False,
                                            subcycle_unroll=subcycle_unroll)
    pos_diff = float(jnp.max(jnp.abs(out_unrolled["pos"] - out_scan["pos"])))
    pos_scale = float(jnp.max(jnp.abs(out_unrolled["pos"])))
    pi_diff = float(jnp.max(jnp.abs(out_unrolled["pi"] - out_scan["pi"])))
    pi_scale = float(jnp.max(jnp.abs(out_unrolled["pi"])))
    print(f"subcycle_unroll={subcycle_unroll}: max|dpos|={pos_diff:.3e} (rel {pos_diff/pos_scale:.3e})  "
         f"max|dpi|={pi_diff:.3e} (rel {pi_diff/pi_scale:.3e})  a_unrolled={out_unrolled['a']} "
         f"a_scan={out_scan['a']}", flush=True)
print("DONE")
