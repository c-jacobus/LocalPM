"""Correctness check for `run_no_split_chunked.py` (this session): confirms threading `chunk_size`
into `scatter`/`gather` reproduces `driver.run_no_split`'s own un-chunked result, before trusting it
for the res_super=512 seed-variance continuation this was actually written for. Small enough
(res=48, z_init=10->0, N_p=4) to run on any GPU/CPU in seconds -- not a committed gate, a one-off
guard for this session's memory workaround.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj import DiscoDJ
from hyppm import forcesplit, driver, hyperbolic
from run_no_split_chunked import run_no_split_chunked

RES = 48
BOXSIZE = 300.0
A_INI, A_END = 1.0 / 11, 1.0
N_P = 4
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q = jnp.asarray(dj.q).reshape(-1, 3)
grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
grad_phi_ini, grad_inv_mu2 = grad_phi_ini.reshape(-1, 3), grad_inv_mu2.reshape(-1, 3)

k_split_hint = 2 * onp.pi / BOXSIZE * 2  # matches buffer_width_test's own K_F_SUPER*2 convention
tau = float(hyperbolic.critical_damping(1.0, k_split_hint))

ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES, A_INI, A_END, N_P,
                          cs=1.0, tau=tau, check_momentum=True)
ref_pos = onp.asarray(ref["pos"])
ref_pi = onp.asarray(ref["pi"])
print(f"reference (un-chunked): pos norm={onp.linalg.norm(ref_pos):.6f}  "
     f"pi norm={onp.linalg.norm(ref_pi):.6f}")

n_part_tot = q.shape[0]
# DISCO-DJ's chunk_size implementation reshapes into (n_chunks, n_part_tot/n_chunks, ...), which
# requires n_part_tot to be EXACTLY divisible by n_chunks=ceil(n_part_tot/chunk_size) -- not every
# chunk_size satisfies this (discovered by this script itself: chunk_size=1000 at n_part_tot=110592
# raises a reshape error, since 110592 is not divisible by n_chunks=111). Use only chunk_size values
# that are themselves exact divisors of n_part_tot, guaranteeing evenly-dividing n_chunks.
assert n_part_tot == 48 ** 3 == 110592
all_ok = True
for chunk_size in [n_part_tot, n_part_tot // 3, 4096, 96]:
    out = run_no_split_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES, A_INI, A_END, N_P,
                               cs=1.0, tau=tau, check_momentum=True, chunk_size=chunk_size)
    pos = onp.asarray(out["pos"])
    pi = onp.asarray(out["pi"])
    rel_pos = onp.linalg.norm(pos - ref_pos) / onp.linalg.norm(ref_pos)
    rel_pi = onp.linalg.norm(pi - ref_pi) / onp.linalg.norm(ref_pi)
    ok = rel_pos < 1e-10 and rel_pi < 1e-10
    all_ok &= ok
    print(f"chunk_size={chunk_size:>10}: rel_pos_diff={rel_pos:.3e}  rel_pi_diff={rel_pi:.3e}  "
         f"{'OK' if ok else 'MISMATCH'}")

print("ALL CHUNK SIZES MATCH REFERENCE" if all_ok else "MISMATCH DETECTED -- DO NOT TRUST CHUNKED PATH")
