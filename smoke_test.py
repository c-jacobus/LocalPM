"""Quick smoke test of the full split-force pipeline at tiny resolution (not a gate)."""
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj import DiscoDJ
from hyppm import forcesplit, driver, diagnostics

RES = 32
BOXSIZE = 200.0
A_INI, A_END = 1.0 / 20, 1.0
N_P = 6

t0 = time.time()
dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE,
            cosmo=dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105),
            precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
print(f"DiscoDJ setup: {time.time()-t0:.2f}s")

grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
q = jnp.asarray(dj.q).reshape(-1, 3)
grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
cosmo = dj.cosmo
print("q shape:", q.shape, "grad_phi_ini shape:", grad_phi_ini.shape)

t0 = time.time()
out = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, res_pm=RES,
                 a_ini=A_INI, a_end=A_END, n_bullfrog_steps=N_P,
                 cs=1.0 / 30, k_split=0.15, dtype_num=64, worder=2)
print(f"driver.run: {time.time()-t0:.2f}s")
print("final a:", out["a"])
print("pos shape:", out["pos"].shape, "pi shape:", out["pi"].shape)
print("pos mean/std:", float(jnp.mean(out["pos"])), float(jnp.std(out["pos"])))
print("any nan in pos:", bool(jnp.any(jnp.isnan(out["pos"]))))
print("any nan in pi:", bool(jnp.any(jnp.isnan(out["pi"]))))

# quick diagnostic: power spectrum of the final density
from discodj.core.scatter_and_gather import scatter
delta = scatter(jnp.zeros((RES,)*3, dtype=jnp.float64), out["pos"], RES**3, RES, BOXSIZE, dtype_num=64, worder=2)
k, pk, nmodes = diagnostics.power_spectrum(delta, BOXSIZE)
print("k[:5]:", k[:5])
print("Pk[:5]:", pk[:5])
print("SMOKE TEST OK")
