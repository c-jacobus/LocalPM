"""Sec 54: a constrained realisation from the MAP -- the third way to keep the high-k modes.

The MAP of a Gaussian prior is a Wiener-type estimate: at a mode with likelihood Fisher `F` (in
whitened units, per real degree of freedom) it keeps a fraction `~F/(1+F)` of the amplitude, so
where `F << 1` it is zero. A Laplace-approximation posterior sample adds back exactly the missing
variance:

    x_CR = x_MAP + xi / sqrt(1 + F(k)),     xi a whitened prior draw (unit variance per real dof)

Its expected power is `|x_MAP|^2 + w/(1+F) ~ w` in every shell (Wiener identity, linear regime),
its phases at constrained modes are the MAP's, and at unconstrained modes it IS a prior draw. No
new optimisation: `F(k)` is measured AT THE MAP on fine shells with `build_mass_for_config`
(Rademacher probe, central FD of the LOG-LIKELIHOOD gradient -- not the reference preconditioner's
`-(f - log_prior)`, which adds 2 and would under-fill by a third where the data are silent), on the
final objective (s = 8, k_max = k_Nyq/4 taper). F is interpolated in log k between shell centres.

usage: python hs_fixamp_cr.py SEED                     (the sec 54 MAP: tslaved[_t1] -> ..._cr)
       python hs_fixamp_cr.py SEED SRC_DIR KMAX KPIN    (sec 55: any run; objective band KMAX; the
                                                        fluctuation is added ONLY at |k| <= KPIN,
                                                        the modes the run actually released --
                                                        above it the run already holds a prior
                                                        draw, and adding one more would double
                                                        the variance there)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import build_mass_for_config
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.inference.ladder_schedule import kmax_for_ngrid
from hyppm.tracer import hs_collapse_anneal as A

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0
CR_SEED = 2024          # the fluctuation draw; independent of truth (0/1), start (7), noise (12345)


def main():
    seed = int(sys.argv[1])
    suf = "" if seed == 0 else "_t1"
    if len(sys.argv) > 2:
        src = R / sys.argv[2]
        dst = R / (sys.argv[2] + "_cr")
        kmax_obj, kpin_cr = float(sys.argv[3]), float(sys.argv[4])
    else:
        src, dst = R / f"hs_collapse_anneal_tslaved{suf}", R / f"hs_collapse_anneal_tslaved_cr{suf}"
        kmax_obj, kpin_cr = None, None
    dst.mkdir(parents=True, exist_ok=True)
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = hermitian_weight((RES, RES, RES // 2 + 1))
    noise_var = 1.0 / (3.0e-4 * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    k_obj = float(kmax_for_ngrid(RES, BOX)) if kmax_obj is None else kmax_obj
    Wl = jnp.asarray(smoothstep_taper(kmag, k_obj, 6.0) ** 2 * wH)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))

    def loglik(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return -0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2)

    x_map = jnp.asarray(np.load(src / "frames.npz")["x_final"])
    edges = np.geomspace(2 * np.pi / BOX, np.pi * RES / BOX * np.sqrt(3) * 1.001, 15)
    t0 = time.time()
    print(f"  seed {seed}: likelihood Fisher AT THE MAP, {len(edges)-1} shells", flush=True)
    # build_mass_for_config prints each shell's raw F and returns mass = 1 + max(F, 0) on the grid
    mass = np.asarray(build_mass_for_config(loglik, x_map, kmag, edges, RES, BOX))
    F = mass - 1.0
    xi = s2x(draw(np.random.default_rng(CR_SEED))).at[0, 0, 0].set(0.0)
    add = xi / jnp.sqrt(jnp.asarray(mass))
    if kpin_cr is not None:
        add = jnp.where(jnp.asarray(kmag <= kpin_cr), add, 0.0)
    x_cr = (x_map + add).at[0, 0, 0].set(0.0)
    lik_map, lik_cr, lik_t = float(-loglik(x_map)), float(-loglik(x_cr)), float(-loglik(x_true))
    print(f"  -lnL on the final objective: MAP {lik_map:.1f}   CR {lik_cr:.1f}   truth {lik_t:.1f}"
          f"   ({time.time()-t0:.0f}s)", flush=True)
    np.savez(dst / "frames.npz", x_final=np.asarray(x_cr), F_grid=F.astype(np.float32))
    json.dump(dict(mode="cr", param="cr", source=str(src), cr_seed=CR_SEED, truth_seed=seed,
                   k_obj=k_obj, kpin_cr=kpin_cr,
                   shell_edges=edges.tolist(), nlL_map=lik_map, nlL_cr=lik_cr, nlL_truth=lik_t),
              open(dst / "meta.json", "w"), indent=1)
    print(f"  wrote {dst}")


if __name__ == "__main__":
    main()
