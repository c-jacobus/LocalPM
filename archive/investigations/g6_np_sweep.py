"""Per the critique: arm C's arithmetic is additive (A = C + local-psi_1 defect, B = C + no-psi_2
defect, no cancellation) -- what's actually unexplained is that the two ISOLATED, mechanistically
UNRELATED effects (psi_1's local-gradient bias, `~-0.128%`; psi_2's complete absence, `~-0.129%`)
land within 1% of each other. Cheap discriminator: sweep N_p. The psi_2-absence effect should
SHRINK as N_p grows (BullFrog has more steps to regenerate second-order growth); the psi_1
local-gradient bias is a fixed discretization property and should stay FLAT in N_p. If both move
together, they share a mechanism and the decomposition needs revisiting.

Reuses `g6_2lpt_variable.py`'s own setup/IC-building machinery, just parameterized by `n_bullfrog_steps`.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.ic.local_2lpt import fft_2lpt
from local_2lpt_split import local_2lpt, fit_phi2_gain
from g6_2lpt_variable import build_setup, build_delta_ini, aggregate_ratio, RES, BOXSIZE, MU_SPLIT

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
N_P_VALUES = [3, 6, 10, 16]


def run_one_np(n_p, delta_ini, psi_1_de, psi_2_de, psi_1_lo, psi_2_lo, psi_2_zeldovich):
    t0 = time.time()
    run_from_2lpt, dx = build_setup(RES, BOXSIZE, n_p)

    delta_final_de = run_from_2lpt(psi_1_de, psi_2_de)
    delta_final_lo = run_from_2lpt(psi_1_lo, psi_2_lo)
    delta_final_zd = run_from_2lpt(psi_1_de, psi_2_zeldovich)
    delta_final_mixed = run_from_2lpt(psi_1_de, psi_2_lo)
    for d in (delta_final_de, delta_final_lo, delta_final_zd, delta_final_mixed):
        d.block_until_ready()

    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    kmag_full = onp.sqrt(sum(onp.asarray(k) ** 2 for k in onp.broadcast_arrays(*k_vecs)))
    mask = (kmag_full > 0) & (kmag_full < 0.1)

    f_de = onp.fft.rfftn(onp.asarray(delta_final_de))
    f_lo = onp.fft.rfftn(onp.asarray(delta_final_lo))
    f_zd = onp.fft.rfftn(onp.asarray(delta_final_zd))
    f_mx = onp.fft.rfftn(onp.asarray(delta_final_mixed))
    P_de, P_lo, P_zd, P_mx = (onp.abs(f) ** 2 for f in (f_de, f_lo, f_zd, f_mx))
    cross_lo = f_lo * onp.conj(f_de)
    cross_zd = f_zd * onp.conj(f_de)
    cross_mx = f_mx * onp.conj(f_de)

    r_lo, p_lo = aggregate_ratio(P_lo, P_de, cross_lo, mask)
    r_zd, p_zd = aggregate_ratio(P_zd, P_de, cross_zd, mask)
    r_mx, p_mx = aggregate_ratio(P_mx, P_de, cross_mx, mask)

    print(f"N_p={n_p}: A(local2LPT)={p_lo * 100:.4f}%  B(Zeldovich)={p_zd * 100:.4f}%  "
         f"C(mixed)={p_mx * 100:.4f}%  psi1_effect(A-C)={( p_lo - p_mx) * 100:.4f}%  "
         f"psi2absent_effect(B-C)={(p_zd - p_mx) * 100:.4f}%  [{time.time() - t0:.1f}s]",
         flush=True)
    return dict(n_p=n_p, p_ratio_A=p_lo, p_ratio_B=p_zd, p_ratio_C=p_mx,
               psi1_effect=p_lo - p_mx, psi2_absent_effect=p_zd - p_mx)


def main():
    t0 = time.time()
    print(f"=== G6 N_p sweep: {N_P_VALUES} ===", flush=True)
    delta_ini = build_delta_ini(RES, BOXSIZE)
    psi_1_de, psi_2_de = fft_2lpt(delta_ini, BOXSIZE, aliased=False)
    c1, c2 = fit_phi2_gain(delta_ini, BOXSIZE, MU_SPLIT, psi_2_de,
                          k_fit_max=onp.pi * RES / BOXSIZE / 2.0)
    print(f"phi2_gain fit: c1={c1:.6e} c2={c2:.6e}, {time.time() - t0:.1f}s", flush=True)
    psi_1_lo, psi_2_lo = local_2lpt(delta_ini, BOXSIZE, MU_SPLIT, phi2_gain=(c1, c2))
    psi_2_zeldovich = jnp.zeros_like(psi_2_de)

    results = []
    for n_p in N_P_VALUES:
        results.append(run_one_np(n_p, delta_ini, psi_1_de, psi_2_de, psi_1_lo, psi_2_lo,
                                  psi_2_zeldovich))

    print("\n--- Summary: does psi1_effect stay flat while psi2_absent_effect shrinks with N_p? ---",
         flush=True)
    for r in results:
        print(f"  N_p={r['n_p']:3d}: psi1_effect={r['psi1_effect'] * 100:.4f}%  "
             f"psi2_absent_effect={r['psi2_absent_effect'] * 100:.4f}%", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "g6_np_sweep.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
