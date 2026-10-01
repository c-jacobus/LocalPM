"""Planted-peak check (secs 54.4, 55): one-point statistics of band-limited initial fields.

A Gaussian field -- the truth, any prior draw -- has skewness and excess kurtosis ~0 in every band.
An optimiser that builds compact peaks out of aligned phases leaves positive skewness and large
excess kurtosis in the bands it used. Prints skew / exkurt / rms per band for the truth, the start
draw and every finished arm named on the command line (run-dir names under hyppm_runs).

usage: python hs_fixamp_gauss.py SEED DIR [DIR ...]
"""
import sys

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.stats import kurtosis, skew
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft

RES, BOX = 128, 250.0
R = "/pscratch/sd/c/cjacobus/hyppm_runs/"
BANDS = [(0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 3.0)]


def main():
    seed = int(sys.argv[1])
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))

    def stats(s_hat, lo, hi):
        f = np.asarray(jnp.fft.irfftn(jnp.where(jnp.asarray((kmag > lo) & (kmag <= hi)), s_hat, 0),
                                      s=(RES,) * 3)).ravel()
        return skew(f), kurtosis(f), f.std()

    rows = [("truth", x2s(s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0))),
            ("start draw", x2s(s2x(draw(np.random.default_rng(7))).at[0, 0, 0].set(0.0)))]
    for d in sys.argv[2:]:
        rows.append((d.replace("hs_collapse_anneal_", ""),
                     x2s(jnp.asarray(np.load(R + d + "/frames.npz")["x_final"]))))
    print(f"{'field':42s} " + "   ".join(f"({a},{b}]: skew / exkurt / rms" for a, b in BANDS))
    for lab, s in rows:
        print(f"{lab:42s} " + "   ".join("{:+6.2f} / {:+6.2f} / {:5.3f}".format(*stats(s, a, b))
                                        for a, b in BANDS), flush=True)


if __name__ == "__main__":
    main()
