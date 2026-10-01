"""MULTISCALE_LIKELIHOOD.md T1 step 1: build the planted alternative s_B.

`s_A` = the seed's truth (the data are generated from it). `s_B` equals `s_A` except inside a
localised patch around the truth's strongest proto-halo (radius 14 Mpc/h, 8 Mpc/h `sin^2` edge),
where the truth's own field DISPLACED by `sh` cells along x is blended in variance-preservingly,
`s_B = cos(th) s_A + sin(th) roll(s_A, sh)`, `th = pi w / 2` -- the same structure in a slightly
different place. The shift is scanned and the LARGEST with `|Delta(-ln L)| < 200` nats (plan §8.2)
is kept. (A first version blended an independent prior realisation into the patch: it exceeded
200 nats at every radius, and a linear blend lowers the prior variance in the edge zone, so the
prior rewarded the planted state.) Both starts are saved in `band_hmc` npz format (`x_last`) so
the chains start from them directly, plus `T1_patch.npz` (window, centre, both fields).

The likelihood is the sec 58.9 unconditional chains' target: band `k_max = 0.6`, factor-6 taper
(the target whose posterior-mean ceiling is known). The patch centre is chosen where the TRUTH has
a large proto-halo, so the planted alternative removes/moves real structure.

usage: python hs_t1_construct.py SEED
"""
import json
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.tracer import hs_collapse_anneal as A
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map_improve import hermitian_weight, smoothstep_taper
from hyppm.tracer.hs_marginal_noise import FISHER

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUTJ = Path(__file__).resolve().parent.parent / "results"
RES, BOX, N_BAR = 128, 250.0, 3.0e-4


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    dx = BOX / RES
    cosmo = hc.build_cosmo()
    B, tau, masses, bvec, sig_los, gamma = A.load_collapse_config()
    fwd = A.make_collapse_forward_at_s(cosmo, RES, BOX, hc.A_INI, 1.0, 8, B, tau, sig_los)
    s2x, x2s, log_prior, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)
    x_true = s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0)
    x_alt = s2x(draw(np.random.default_rng(10_000 + seed))).at[0, 0, 0].set(0.0)
    kv = get_fourier_grid((RES,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = np.sqrt(sum(k ** 2 for k in np.broadcast_arrays(*kv)))
    wH = np.asarray(hermitian_weight((RES, RES, RES // 2 + 1)))
    noise_var = 1.0 / (N_BAR * dx ** 3)
    norm_ll = 1.0 / (RES ** 3 * noise_var)
    d_clean = fwd(x2s(x_true), bvec, None, 8.0)
    D = jnp.fft.rfftn(d_clean + jnp.asarray(np.random.default_rng(12345).normal(
        scale=np.sqrt(noise_var), size=d_clean.shape)))
    Wl = jnp.asarray(smoothstep_taper(kmag, 0.6, 6.0) ** 2 * wH)

    @jax.jit
    def terms(xx):
        rk = jnp.fft.rfftn(fwd(x2s(xx), bvec, None, 8.0)) - D
        return 0.5 * norm_ll * jnp.sum(Wl * jnp.abs(rk) ** 2), -log_prior(xx)

    dl_A = np.asarray(jnp.fft.irfftn(x2s(x_true), s=(RES,) * 3))
    dl_alt = np.asarray(jnp.fft.irfftn(x2s(x_alt), s=(RES,) * 3))
    # patch centre: the truth's strongest large-scale peak (smoothed at 8 Mpc/h) -- real structure
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(dl_A, 8.0 / dx, mode="wrap")
    c = np.array(np.unravel_index(np.argmax(sm), sm.shape))
    grid = np.arange(RES) * dx
    d = np.sqrt(sum((((grid - grid[c[ax]] + BOX / 2) % BOX - BOX / 2) ** 2)
                    .reshape([-1 if a == ax else 1 for a in range(3)]) for ax in range(3)))
    lA, pA = [float(v) for v in terms(x_true)]
    rows = []
    best = None
    # s_B = the truth with its strongest-peak patch DISPLACED by `sh` cells along x: the same
    # structure in a slightly different place -- the cycle-skipping configuration the plan is
    # about. Variance-preserving blend (cos/sin), so the prior does not reward the transition zone.
    Rp, edge = 14.0, 8.0
    w = np.clip((Rp + edge - d) / edge, 0.0, 1.0)
    w = np.sin(0.5 * np.pi * w) ** 2
    th = 0.5 * np.pi * w
    for sh in (1, 2, 3, 4, 5, 6, 8):
        dl_S = np.roll(dl_A, sh, axis=0)
        dl_B = np.cos(th) * dl_A + np.sin(th) * dl_S
        x_B = s2x(jnp.fft.rfftn(jnp.asarray(dl_B))).at[0, 0, 0].set(0.0)
        lB, pB = [float(v) for v in terms(x_B)]
        corr = float(np.corrcoef(dl_B[d < Rp], dl_A[d < Rp])[0, 1])
        rows.append(dict(shift_cells=sh, shift_mpc=sh * dx, R=Rp, dnll=lB - lA, dprior=pB - pA,
                         dU=lB + pB - lA - pA, patch_corr_with_truth=corr))
        print(f"  shift {sh} cells ({sh*dx:4.1f} Mpc/h), patch R = {Rp}: d(-lnL) {lB-lA:+9.1f}  "
              f"d(-lnprior) {pB-pA:+8.1f}  dU {lB+pB-lA-pA:+9.1f}  corr(patch, truth) {corr:+.2f}",
              flush=True)
        if abs(lB - lA) < 200.0:
            best = (sh, x_B, w)
    assert best is not None, "no patch radius keeps |d(-lnL)| < 200"
    sh, x_B, w = best
    run = FISHER[seed]
    np.savez_compressed(R / run / "band_hmc_T1A.npz", x_last=np.asarray(x_true))
    np.savez_compressed(R / run / "band_hmc_T1B.npz", x_last=np.asarray(x_B))
    np.savez_compressed(R / run / "T1_patch.npz", w=w.astype(np.float32), centre=c, R=Rp,
                        shift=sh, x_A=np.asarray(x_true), x_B=np.asarray(x_B))
    OUTJ.mkdir(parents=True, exist_ok=True)
    json.dump(dict(seed=seed, centre=[int(v) for v in c], R=Rp, shift_chosen=sh, scan=rows),
              open(OUTJ / f"T1_construct_seed{seed}.json", "w"), indent=1)
    print(f"  chosen shift = {sh} cells (largest with |d(-lnL)| < 200); wrote "
          f"{R / run}/band_hmc_T1{{A,B}}.npz and T1_patch.npz", flush=True)


if __name__ == "__main__":
    main()
