"""Gate G4's log-det unit test (DESIGN_ladder_and_painting.md sec 7.3).

The design's requirement: "with the log-det term omitted, the recovered `A_1h` should be visibly
biased; with it included, unbiased on simulated data."

The result is SHARPER than "biased", and the sharper statement is the useful one: without the
log-det the objective is `sum_k w |r_k|^2 / P(k)`, which is monotonically DECREASING in `A_1h`
for every mode, so it has no minimum at all -- the fit is unbounded, not merely offset. The test
demonstrates that directly (by evaluating the objective along `A_1h`) as well as by running the
fit both ways over several noise realizations.

Isolated on purpose: the "residual" fed in IS the noise, i.e. the test is run at the true field,
so nothing about the forward model or the bias coefficients can contaminate the measurement of
the noise model.
"""
import sys

import numpy as onp

from paint_stochastic import p_stoch, draw_stoch_noise, fit_stoch_params

RES, BOX = 64, 250.0
N_BAR = 3.0e-4
# sigma_1h in Mpc/h (= 400 km/s / (a H0) at z=0). See `paint_stochastic.p_stoch`'s units note:
# passing the km/s number directly is a real bug that makes the parameter unidentifiable.
TRUE = dict(a_1h=2.5, r_s=1.0, sigma_1h_mpch=4.0)
# r_s = 0.2 Mpc/h -- the design's own "physically plausible" range -- modulates u^2 by only 13.9%
# over this grid's whole Brillouin zone, so it is barely identifiable here; 1.0 Mpc/h gives 88.4%
# and is used so the test measures the log-det question rather than a degeneracy. The
# identifiability table is printed below, because it is the more useful output.
N_SEEDS = 6


def grids(res, boxsize):
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, d=boxsize / res)
    kz = 2 * onp.pi * onp.fft.rfftfreq(res, d=boxsize / res)
    KX = k1[:, None, None] + 0 * kz[None, None, :]
    KY = k1[None, :, None] + 0 * kz[None, None, :]
    KZ = kz[None, None, :] + 0 * k1[:, None, None]
    kmag = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    mu = onp.where(kmag > 0, onp.abs(KZ) / onp.maximum(kmag, 1e-30), 0.0)
    w = onp.full(kmag.shape, 2.0)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    return kmag, mu, w


def main():
    kmag, mu, w_H = grids(RES, BOX)
    n_vox = RES ** 3
    print(f"=== Gate G4 log-det unit test (RES={RES}, L={BOX}, n_bar={N_BAR:.1e}) ===")
    print(f"    truth: A_1h={TRUE['a_1h']}, r_s={TRUE['r_s']} Mpc/h, "
          f"sigma_1h={TRUE['sigma_1h_mpch']} Mpc/h (= {TRUE['sigma_1h_mpch']*100:.0f} km/s at z=0)")
    print("\n  [0] identifiability: how much does each factor modulate P over the zone?")
    for rs in (0.2, 0.5, 1.0, 2.0):
        u2 = 1.0 / (1.0 + (kmag * rs) ** 2) ** 2
        print(f"      r_s={rs:4.1f} Mpc/h -> u^2 in [{u2.min():.4f}, 1.0], modulation "
              f"{100*(1-u2.min()):5.1f}%")
    for sg in (1.0, 4.0, 10.0):
        d = 1.0 / (1.0 + (kmag * mu * sg) ** 2 / 2.0)
        print(f"      sigma_1h={sg:4.1f} Mpc/h -> D in [{d.min():.4f}, 1.0], modulation "
              f"{100*(1-d.min()):5.1f}%")
    print("      -> the design's quoted r_s ~ 0.1-0.3 Mpc/h is only ~7-14% identifiable on a "
          "dx=3.9 Mpc/h grid;\n         Gate G4's 'recovered r_s physically plausible' "
          "criterion is not checkable at this resolution.")
    print(f"    1/n_bar = {1/N_BAR:.1f} (Mpc/h)^3;  P_stoch/(1/n_bar) ranges "
          f"{p_stoch(kmag,mu,N_BAR,**TRUE).min()*N_BAR:.4f} to "
          f"{p_stoch(kmag,mu,N_BAR,**TRUE).max()*N_BAR:.4f} over the grid")

    # (1) the structural point: without the log-det the objective has no minimum in A_1h
    rng = onp.random.default_rng(0)
    noise = draw_stoch_noise(rng, kmag, mu, N_BAR, res=RES, **TRUE)
    rh = onp.fft.rfftn(noise)
    r2 = onp.abs(rh) ** 2
    print("\n  [1] objective vs A_1h at the true (r_s, sigma_1h), both ways:")
    print(f"      {'A_1h':>10} {'no log-det':>18} {'with log-det':>18}")
    for a in (0.5, 1.0, 2.5, 10.0, 100.0, 1e4, 1e6):
        P = p_stoch(kmag, mu, N_BAR, a, TRUE["r_s"], TRUE["sigma_1h_mpch"])
        q = 0.5 * onp.sum(w_H * r2 / P) / n_vox
        print(f"      {a:10.1f} {q:18.6e} {q + 0.5*onp.sum(w_H*onp.log(P)):18.6e}")
    print("      -> the no-log-det column decreases without bound: the fit is UNBOUNDED, not")
    print("         merely biased. The with-log-det column has an interior minimum.")

    # (2) the design's own test: fit both ways over several realizations
    print(f"\n  [2] fits over {N_SEEDS} noise realizations")
    print(f"      {'':22} {'A_1h':>22} {'r_s':>20} {'sigma_1h [Mpc/h]':>20}")
    out = {}
    for tag, ld in (("with log-det", True), ("WITHOUT log-det", False)):
        vals = []
        for sd in range(N_SEEDS):
            nz = draw_stoch_noise(onp.random.default_rng(100 + sd), kmag, mu, N_BAR,
                                  res=RES, **TRUE)
            f = fit_stoch_params(onp.fft.rfftn(nz), kmag, mu, w_H, n_vox, N_BAR,
                                 include_logdet=ld, x0=(1.0, 0.5, 2.0))
            vals.append((f["a_1h"], f["r_s"], f["sigma_1h_mpch"]))
        v = onp.asarray(vals)
        out[tag] = v
        m, s = v.mean(0), v.std(0)
        print(f"        per-seed A_1h: " + " ".join(f"{x:.4g}" for x in v[:, 0]))
        print(f"      {tag:22} {m[0]:11.4f} +-{s[0]:8.4f} {m[1]:10.4f} +-{s[1]:7.4f} "
              f"{m[2]:10.1f} +-{s[2]:7.1f}")
    print(f"      {'truth':22} {TRUE['a_1h']:11.4f} {'':10} {TRUE['r_s']:10.4f} {'':7} "
          f"{TRUE['sigma_1h_mpch']:10.1f}")

    v = out["with log-det"]
    bias = (v[:, 0].mean() - TRUE["a_1h"]) / (v[:, 0].std() / onp.sqrt(N_SEEDS))
    print(f"\n      with log-det:    A_1h bias = {v[:,0].mean()-TRUE['a_1h']:+.4f} "
          f"= {bias:+.2f} sigma of the mean  -> "
          f"{'UNBIASED' if abs(bias) < 3 else 'BIASED'}")
    vb = out["WITHOUT log-det"]
    print(f"      without log-det: A_1h = {vb[:,0].mean():.3e} (ratio to truth "
          f"{vb[:,0].mean()/TRUE['a_1h']:.2e}) -- runs away, as [1] predicts")
    ok = abs(bias) < 3 and vb[:, 0].mean() > 10 * TRUE["a_1h"]
    print(f"\nGATE G4 (log-det unit test) {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
