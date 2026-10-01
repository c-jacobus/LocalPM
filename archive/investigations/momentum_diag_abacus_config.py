"""Ad hoc diagnostic: `abacus_forward_model_compare.py`'s config (res_pm=384, boxsize=2000,
n_part_tot=384^3=56.6M -- MATCHED scaling, higher particle count than any previously-validated
`apply_correction=True` momentum check) fails `assert_momentum_conserved` at
`|mean(A)|/RMS(A)=1.564e-10`, ~7-8 orders of magnitude above this project's own established
momentum-exact floor (~1e-17-1e-18). Isolate whether this is specific to the composite-ratio
correction or generic to this resolution/particle-count/boxsize combination by comparing
apply_correction=True vs False at the identical IC/config.
"""
import time
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic
from run_no_split_production import run_no_split_production
import abacus_forward_model_compare as afc
from hyppm.ic.local_2lpt import fft_2lpt

t0 = time.time()
dj, delta_ini = afc.build_delta_ini(afc.RES_PM, afc.BOXSIZE, afc.ZD_SEED)
psi_1, psi_2_ex = fft_2lpt(delta_ini, afc.BOXSIZE, aliased=False)
q = jnp.asarray(onp.asarray(dj.q)).reshape(-1, 3)
grad_phi_ini = psi_1.reshape(-1, 3)
grad_inv_mu2 = psi_2_ex.reshape(-1, 3)
k_f = 2 * onp.pi / afc.BOXSIZE
tau = float(hyperbolic.critical_damping(afc.CS, k_f))
print(f"setup done, {time.time()-t0:.1f}s", flush=True)

for corr in (False, True):
    try:
        run_no_split_production(dj.cosmo, q, grad_phi_ini, grad_inv_mu2, afc.BOXSIZE, afc.RES_PM,
                                afc.A_INI, afc.A_END, afc.N_P, cs=afc.CS, tau=tau,
                                apply_correction=corr, check_momentum=True)
        print(f"apply_correction={corr}: PASSED, {time.time()-t0:.1f}s", flush=True)
    except AssertionError as e:
        print(f"apply_correction={corr}: FAILED -- {e}, {time.time()-t0:.1f}s", flush=True)
print("DONE", flush=True)
