"""Does the PERIODIC box's Wiener-filter start overshoot at clusters the way the lightcone's does?

The lightcone loop's Wiener start already carries a nu = 5.0 peak (R = 8 Mpc/h) where the truth has
2.3 (seed 0; `lightcone_anneal_collapse.py`'s per-snapshot peak log), and the loop grows it within
ten iterations. The periodic loops (sec 60) end with no such peak. Rebuild the periodic WF start
exactly as `hs_collapse_anneal.py` (HS_WF=1) does -- same forward, same data seed, same calibration
seed and shells -- and report its peak height against the truth's at the same place, sigma_8 and
the Gaussian maximum from independent prior draws.

usage: python periodic_wf_peaks.py SEED
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.inference.heft_prior import build_whitening_heft, build_p_lin_grid
from hyppm.inference.heft_p3_1_wf_warmstart import calibrate_response, shell_to_grid

RES, BOX, N_BAR = 128, 250.0, 3.0e-4


def main():
    seed = int(sys.argv[1])
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    assert A.BARRIER_KIND == "sc"
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(onp.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    noise_var = 1.0 / (N_BAR * dx ** 3)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D_data = jnp.fft.rfftn(d_clean + jnp.asarray(onp.random.default_rng(12345).normal(
        scale=onp.sqrt(noise_var), size=d_clean.shape)))
    p_lin, _w, _k = build_p_lin_grid(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    k_edges_wf = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.sqrt(3) * onp.pi * RES / BOX * 1.001, 31)
    T_sh, N_sh = calibrate_response(lambda sh: fwd(sh, bvec, None, 8.0), draw,
                                    onp.random.default_rng(4242), kmag, k_edges_wf)
    T_g = shell_to_grid(T_sh, kmag, k_edges_wf)
    N_g = shell_to_grid(N_sh, kmag, k_edges_wf) + RES ** 3 * noise_var
    S_g = onp.where(onp.isfinite(onp.asarray(p_lin)), onp.asarray(p_lin), 0.0) * (RES ** 6 / BOX ** 3)
    filt = onp.where(S_g > 0, T_g * S_g / (T_g ** 2 * S_g + N_g), 0.0)
    x_wf = s2x(jnp.asarray(filt) * D_data).at[0, 0, 0].set(0.0)
    g_wf = onp.where(S_g > 0, N_g / (T_g ** 2 * S_g + N_g), 1.0)
    for lo, hi in ((0.025, 0.058), (0.058, 0.1), (0.1, 0.133), (0.133, 0.2), (0.2, 0.305),
                   (0.305, 0.4), (0.4, 0.5), (0.5, 0.7)):
        mm = (kmag >= lo) & (kmag < hi)
        print(f"  [held] PERIODIC k [{lo:.3f},{hi:.3f}): g = {float(g_wf[mm].mean()):.3f}", flush=True)

    g8 = jnp.asarray(onp.exp(-0.5 * (kmag * 8.0) ** 2))

    def f8(x):
        return onp.asarray(jnp.fft.irfftn(x2s(jnp.asarray(x).at[0, 0, 0].set(0.0)) * g8, s=(RES,) * 3))
    ds = [f8(s2x(draw(onp.random.default_rng(900 + i)))) for i in range(6)]
    sig = float(onp.sqrt(onp.mean([d.var() for d in ds])))
    mx = [d.max() / sig for d in ds]
    ft, fw = f8(x_true), f8(x_wf)
    c = onp.unravel_index(onp.argmax(fw), fw.shape)
    ct = onp.unravel_index(onp.argmax(ft), ft.shape)
    print(f"  seed {seed} PERIODIC WF start: T(k) " + " ".join(f"{t:.3g}" for t in T_sh[::6]))
    print(f"  sigma_8 {sig:.4f}; Gaussian max nu {onp.mean(mx):.2f} +- {onp.std(mx):.2f}; "
          f"truth max {ft.max()/sig:.2f} at {tuple(int(v) for v in ct)}")
    print(f"  WF start: max nu {fw.max()/sig:.2f} at {tuple(int(v) for v in c)}, truth there "
          f"{ft[c]/sig:.2f}; WF at the truth's peak {fw[ct]/sig:.2f}; frac nu>3 WF "
          f"{onp.mean(fw > 3*sig):.2e} truth {onp.mean(ft > 3*sig):.2e}")
    top = onp.argsort(fw.ravel())[::-1]
    seen = []
    for i in top:
        cc = onp.unravel_index(i, fw.shape)
        if all(sum(min(abs(a - b), RES - abs(a - b)) ** 2 for a, b in zip(cc, s)) > 36 for s in seen):
            seen.append(cc)
            print(f"    WF peak {len(seen)}: nu {fw[cc]/sig:.2f} at {tuple(int(v) for v in cc)}, "
                  f"truth there {ft[cc]/sig:.2f}")
        if len(seen) == 5:
            break


if __name__ == "__main__":
    main()
