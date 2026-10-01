"""Held-mode noise in the lightcone loop: the WF posterior/prior variance ratio g(k), per shell.

The loop holds every mode above k_pin at x_WF + sqrt(g) xi. g = N/(T^2 S + N) is Fourier-diagonal;
in the lightcone T and N are calibrated over the 500 Mpc/h super-box, of which only the cube
(f_obs = 1/8) is observed. Predicted: for data-constrained modes g -> 1 - f_obs = 0.875 (the
super-box AVERAGE, which is right outside the cube and far too large inside it), where the periodic
box's g -> N/(T^2 S) << 1. Prints the lightcone g per shell next to the periodic box's.

usage: LH_* as the loop, LH_START=wf python lightcone_wf_g.py
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC

EDGES = [0.025, 0.058, 0.1, 0.133, 0.2, 0.305, 0.4, 0.5, 0.7]


def main():
    P = LC.build_problem()
    g = onp.asarray(P["g_wf"])
    kmag = onp.asarray(P["kmag"])
    print("  LIGHTCONE g_wf (posterior/prior variance of the held-mode noise), shell means:")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (kmag >= lo) & (kmag < hi)
        print(f"    k [{lo:.3f},{hi:.3f}): g = {g[m].mean():.3f}  (min {g[m].min():.3f})", flush=True)


if __name__ == "__main__":
    main()
