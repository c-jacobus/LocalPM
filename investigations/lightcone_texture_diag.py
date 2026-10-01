"""Isolate the late-time small-scale texture of the lightcone loop's endpoint (sec 60.5 movies).

Observed in the movie frames: from the moment the band opens past the freeze cap (k_max 0.47 ->
0.78, iterations 62 -> 78) the fit's late-time matter field loses its empty voids (cells with
rho/rhobar < 0.05: 0.8% in the truth, 0.0% in the fit) and gains small-scale power (P_fit/P_truth
1.1-2.5 at k = 0.4-1.2). Hypothesis (user): the smallest free scales are fitting the noise.

Three measurements, each with a known limit:

1. RESIDUAL SPECTRUM. At the truth, model - data is pure noise, so its shell power equals the noise
   power `sigma^2` at every k (limit: ratio 1). A fit whose residual power sits BELOW the noise at
   high k has absorbed noise into the model -- overfitting, directly.
2. ABLATIONS of the endpoint's initial field, forwarded: modes above the freeze cap (k > 0.6, the
   held draw) or in the last-fitted band (0.4 < k <= 0.6) replaced by the truth's, by zero, or by a
   fresh prior draw. Whichever replacement restores the voids and the spectrum locates the cause.
3. PLANTED PEAKS: excess kurtosis of the initial field band-limited to 0.3-0.6 in the observed
   cube (limit: 0 for a Gaussian field; sec 54 found planting at +2 to +35).

usage: LH_BOX=500 LH_RES_SUPER=256 LH_NC=128 LH_BUF=26 LH_RES_GH=64 LH_NP=8 LH_NBAR=3e-4 \
       LH_SEED=0 LH_START=truth python lightcone_texture_diag.py RUN_TAG [RUN_TAG ...]
"""
import json
import os
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC
from lightcone_anneal_collapse import tukey3

EDGES = onp.array([0.03, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6])


def main():
    tags = sys.argv[1:]
    P = LC.build_problem()
    forward, D_obs, d_clean, x_true = P["forward"], P["D_obs"], P["d_clean"], P["x_true"]
    s2x, x2s, draw = P["s2x"], P["x2s"], P["draw"]
    kmag = onp.asarray(P["kmag"])
    NC, DX, RES, SEED = LC.NC, LC.DX, LC.RES, LC.SEED
    noise_var = float(P["noise_var"])
    TW = tukey3(NC)
    kc = onp.fft.fftfreq(NC, d=DX) * 2 * onp.pi
    kcr = onp.fft.rfftfreq(NC, d=DX) * 2 * onp.pi
    kmc = onp.sqrt(kc[:, None, None] ** 2 + kc[None, :, None] ** 2 + kcr[None, None, :] ** 2)
    SH = [(kmc >= lo) & (kmc < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    wtw = float(onp.mean(TW ** 2))

    def shell_pow(a):
        f = onp.fft.rfftn(onp.asarray(a) * TW)
        return onp.array([onp.mean(onp.abs(f[m]) ** 2) for m in SH])

    def shell_cross(a, b):
        fa, fb = onp.fft.rfftn(onp.asarray(a) * TW), onp.fft.rfftn(onp.asarray(b) * TW)
        return onp.array([onp.sum(onp.real(fa[m] * onp.conj(fb[m])))
                          / onp.sqrt(onp.sum(onp.abs(fa[m]) ** 2) * onp.sum(onp.abs(fb[m]) ** 2))
                          for m in SH])

    # noise power per shell for white noise of variance sigma^2 on a Tukey-windowed cube
    p_noise = noise_var * NC ** 3 * wtw
    g_t, dm_t, ic_t = [onp.asarray(v) for v in forward(x_true, collect=True)]
    P_dm_t = shell_pow(dm_t)
    band_ic = (kmc >= 0.3) & (kmc < 0.6)

    def ic_band_kurt(ic):
        f = onp.fft.rfftn(ic * TW)
        b = onp.fft.irfftn(onp.where(band_ic, f, 0.0), s=(NC,) * 3)
        b = b[NC // 8:-NC // 8, NC // 8:-NC // 8, NC // 8:-NC // 8]   # inside the Tukey flat part
        return float(((b - b.mean()) ** 4).mean() / b.var() ** 2 - 3.0)

    def stats(label, x):
        g, dm, ic = [onp.asarray(v) for v in forward(x, collect=True)]
        res = g - onp.asarray(D_obs)
        row = dict(label=label,
                   void_frac=float(onp.mean(dm < 0.05)),
                   dm_P_ratio=(shell_pow(dm) / P_dm_t).tolist(),
                   dm_r=shell_cross(dm, dm_t).tolist(),
                   resid_over_noise=(shell_pow(res) / p_noise).tolist(),
                   ic_kurt_0p3_0p6=ic_band_kurt(ic))
        print(f"  {label:44s} voids {row['void_frac']*100:5.2f}%  kurt(IC 0.3-0.6) "
              f"{row['ic_kurt_0p3_0p6']:+6.2f}\n      P_dm/P_true "
              + " ".join(f"{v:5.2f}" for v in row["dm_P_ratio"])
              + "\n      resid/noise " + " ".join(f"{v:5.3f}" for v in row["resid_over_noise"]),
              flush=True)
        return row

    print(f"  shells {EDGES.tolist()}", flush=True)
    out = {"seed": SEED, "edges": EDGES.tolist(), "rows": []}
    out["rows"].append(stats("TRUTH (limit: voids as truth, resid/noise = 1)", x_true))
    hi = jnp.asarray(kmag > 0.6)
    mid = jnp.asarray((kmag > 0.4) & (kmag <= 0.6))
    xd = s2x(draw(onp.random.default_rng(99))).at[0, 0, 0].set(0.0)
    for tag in tags:
        z = onp.load(f"{LC.OUT}/anneal_{SEED}{tag}.npz")
        xe = jnp.asarray(z["x_final"])
        out["rows"].append(stats(f"{tag}: endpoint as fitted", xe))
        out["rows"].append(stats(f"{tag}: k>0.6 <- truth", jnp.where(hi, x_true, xe)))
        out["rows"].append(stats(f"{tag}: k>0.6 <- 0", jnp.where(hi, 0.0, xe)))
        out["rows"].append(stats(f"{tag}: k>0.6 <- fresh draw", jnp.where(hi, xd, xe)))
        out["rows"].append(stats(f"{tag}: 0.4<k<=0.6 <- truth", jnp.where(mid, x_true, xe)))
        out["rows"].append(stats(f"{tag}: 0.4<k<=0.6 <- 0", jnp.where(mid, 0.0, xe)))
    name = f"{LC.OUT}/texture_diag_{SEED}_" + "+".join(t.strip("_") for t in tags) + ".json"
    json.dump(out, open(name, "w"), indent=1)
    print(f"  wrote {name}", flush=True)


if __name__ == "__main__":
    main()
