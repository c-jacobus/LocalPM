"""Correctness check for `run_kernelsplit_matched_chunked.py` against the original
`driver.run_kernelsplit_matched`, at Gate E3's own small-scale config (RES=256, RES_PM=192).
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj import DiscoDJ
from hyppm import driver, forcesplit
from run_kernelsplit_matched_chunked import run_kernelsplit_matched_chunked

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
DX = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX)
N_SUB = 64
N_PART = RES ** 3

dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q = jnp.asarray(dj.q).reshape(-1, 3)
grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)

out_ref = driver.run_kernelsplit_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                         A_INI, A_END, N_P, MU, cs=1.0, n_sub=N_SUB)
pos_ref = onp.asarray(jnp.asarray(out_ref["pos"]).reshape(-1, 3))
print(f"reference (unchunked): pos norm={onp.linalg.norm(pos_ref):.6f}")

all_ok = True
for cs_ in [None, N_PART // 4, N_PART // 16]:
    out = run_kernelsplit_matched_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                          A_INI, A_END, N_P, MU, cs=1.0, n_sub=N_SUB, chunk_size=cs_)
    pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
    rel = onp.linalg.norm(pos - pos_ref) / onp.linalg.norm(pos_ref)
    ok = rel < 1e-10
    all_ok &= ok
    print(f"chunk_size={str(cs_):>8}: rel_pos_diff={rel:.3e}  {'OK' if ok else 'MISMATCH'}")

print("PASS -- run_kernelsplit_matched_chunked matches the original to near machine precision" if
     all_ok else "FAIL -- DO NOT TRUST run_kernelsplit_matched_chunked.py")
