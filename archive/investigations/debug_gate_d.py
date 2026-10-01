import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.cosmology.cosmology import Cosmology
from discodj.core.grids import get_lagrangian_grid_vectors, get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel
from discodj.lpt.nlpt_3d_jax import NLPT3

from hyppm import driver, forcesplit

RES = 16
RES_PM = 16
BOXSIZE = 200.0
A_INI, A_END = 1.0 / 20, 1.0
N_P = 6
CS = 0.1
K_SPLIT = 0.1

cosmo = Cosmology(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, sigma8=0.8105, n_s=0.96822, dtype_num=64)
cosmo = cosmo.compute_timetables(None)

q_vecs = get_lagrangian_grid_vectors(3, RES, BOXSIZE, with_jax=False)
q = onp.moveaxis(onp.asarray(onp.meshgrid(*q_vecs, indexing="ij")), 0, -1)
rng = onp.random.default_rng(0)
white = jnp.asarray(rng.normal(size=(RES, RES, RES)))
fwhite = jnp.fft.rfftn(white)
k_vecs = get_fourier_grid((RES, RES, RES), boxsize=BOXSIZE, sparse_k_vecs=True, full=False, relative=False, dtype_num=64, with_jax=True)["k_vecs"]
fphi_ini = inv_laplace_kernel(k_vecs, order=0, with_jax=True) * fwhite

lpt = NLPT3(dim=3, res=RES, cosmo=cosmo, boxsize=BOXSIZE, n_order=2, grad_kernel_order=0,
           with_jax=True, try_to_jit=False, dtype_num=64, dtype_c_num=128, batched=False,
           exact_growth=True, no_mode_left_behind=False, no_transverse=False, no_factors=False)
psi = lpt.compute(fphi_ini=fphi_ini)
grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(psi)
q = jnp.asarray(q.reshape(-1, 3))
grad_phi_ini = jnp.asarray(onp.asarray(grad_phi_ini).reshape(-1, 3))
grad_inv_mu2 = jnp.asarray(onp.asarray(grad_inv_mu2).reshape(-1, 3))

dx = BOXSIZE / RES_PM
tau = float(driver.hyperbolic.critical_damping(CS, K_SPLIT))
schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
print("m_n:", m_n)
print("deta_n:", deta_n)
print("alpha:", schedule["alpha"])
print("beta:", schedule["beta"])
print("ddrift1:", schedule["ddrift1"])
print("ddrift2:", schedule["ddrift2"])

D_mid_n, E_mid_n = [], []
for n in range(N_P):
    D_mid = float(0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1]))
    D_mid_n.append(D_mid)
    E_mid_n.append(float(forcesplit.growth_E(cosmo, float(driver.a_of_D(cosmo, D_mid)))))
print("D_mid_n:", D_mid_n)
print("E_mid_n:", E_mid_n)

x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
print("x nan:", bool(jnp.any(jnp.isnan(x))), "pi nan:", bool(jnp.any(jnp.isnan(pi))))

delta_res0 = forcesplit.residual_density(x, q, forcesplit.growth_D(cosmo, A_INI), forcesplit.growth_E(cosmo, A_INI),
                                         grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, dtype_num=64)
phi = driver.fft_poisson_solve(delta_res0, BOXSIZE)
phi_prev = phi
print("phi nan:", bool(jnp.any(jnp.isnan(phi))))

for n in range(N_P):
    x_mid = x + schedule["ddrift1"][n] * pi
    delta_res = forcesplit.residual_density(x_mid, q, D_mid_n[n], E_mid_n[n], grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, dtype_num=64)
    phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_res, dx, deta_n[n], CS, tau, m_n[n])
    x, pi = driver.bullfrog_kick_forward(x, pi, q, D_mid_n[n], E_mid_n[n], grad_phi_ini, grad_inv_mu2, phi, dx, BOXSIZE, RES_PM,
                                         float(schedule["alpha"][n]), float(schedule["beta"][n]), float(schedule["ddrift1"][n]), float(schedule["ddrift2"][n]), dtype_num=64)
    print(f"step {n}: x nan={bool(jnp.any(jnp.isnan(x)))} pi nan={bool(jnp.any(jnp.isnan(pi)))} phi nan={bool(jnp.any(jnp.isnan(phi)))} phi_prev nan={bool(jnp.any(jnp.isnan(phi_prev)))} m={m_n[n]} deta={deta_n[n]}")
