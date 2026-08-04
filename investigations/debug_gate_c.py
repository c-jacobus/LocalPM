import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj import DiscoDJ
from hyppm import forcesplit, driver

RES = 64
RES_PM = 64
BOXSIZE = 1000.0
Z_INIT = 49
A_INI = 1.0 / (Z_INIT + 1)
A_END = 1.0 / 17.0
N_P = 6
CS = 0.1
K_SPLIT = 0.15

dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE,
            cosmo=dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105),
            precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=3, exact_growth=True, convert_to_numpy=False))

cosmo = dj.cosmo
q_mesh = jnp.asarray(dj.q)
q = q_mesh.reshape(-1, 3)
grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
grad_phi_ini = jnp.asarray(grad_phi_ini_mesh).reshape(-1, 3)
grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh).reshape(-1, 3)

ref_2lpt_disp = dj.evaluate_lpt_psi_at_a(A_END, n_order=2, exact_growth=True)
ref_3lpt_disp = dj.evaluate_lpt_psi_at_a(A_END, n_order=3, exact_growth=True)
print("ref_2lpt_disp std:", float(jnp.std(ref_2lpt_disp)), "shape:", ref_2lpt_disp.shape)
print("ref_3lpt_disp std:", float(jnp.std(ref_3lpt_disp)))
print("2lpt vs 3lpt diff std:", float(jnp.std(ref_3lpt_disp - ref_2lpt_disp)))

D_end = forcesplit.growth_D(cosmo, A_END)
E_end = forcesplit.growth_E(cosmo, A_END)
psi_2lpt_manual = forcesplit.psi_2lpt(D_end, E_end, grad_phi_ini, grad_inv_mu2).reshape(ref_2lpt_disp.shape)
print("manual psi_2lpt std:", float(jnp.std(psi_2lpt_manual)))
print("manual vs dj 2lpt diff std:", float(jnp.std(psi_2lpt_manual - ref_2lpt_disp)))

# Now run our split-force driver for N_P steps and compare final displacement to 2LPT/3LPT
out = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                 CS, k_split=K_SPLIT, dtype_num=64)
our_disp_flat = out["pos"] - q
# periodic wrap manually: bring into [-L/2, L/2)
our_disp_flat = jnp.mod(our_disp_flat + BOXSIZE / 2, BOXSIZE) - BOXSIZE / 2
print("our_disp std:", float(jnp.std(our_disp_flat)), "max abs:", float(jnp.max(jnp.abs(our_disp_flat))))
print("our pos min/max:", float(jnp.min(out['pos'])), float(jnp.max(out['pos'])))

ref_3lpt_flat = ref_3lpt_disp.reshape(-1, 3)
diff = our_disp_flat - ref_3lpt_flat
print("our vs 3lpt diff std:", float(jnp.std(diff)), "ratio std(diff)/std(3lpt):", float(jnp.std(diff) / jnp.std(ref_3lpt_flat)))

# Compare our displacement against 2LPT evaluated at intermediate steps to see if the BullFrog
# stepping itself (even ignoring hyperbolic residual) tracks reasonably.
print()
print("D_end:", D_end, "E_end:", E_end)
print("cosmo.Dplus(A_INI):", forcesplit.growth_D(cosmo, A_INI))
