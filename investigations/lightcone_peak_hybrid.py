"""Is the loop's giant initial-field peak a LOCAL MINIMUM, or what the objective actually prefers?

`lightcone_ic_peaks.py` found the loop endpoint's peak at nu = 9.6 (seed 0) / 8.8 (seed 1) at
R = 8 Mpc/h, where a Gaussian field of this cube reaches 3.7 +- 0.2 and the truth has 2.6 / 2.1
at the same spot, and that the fit's local chi^2 there is WORSE than the truth's. Evaluate the
loop's own final objective

    U = -log prior(x) + chi2_tapered(forward(x), W_{k_max = 0.4})

(same taper, same padding, same data as `lightcone_anneal_collapse.py`) at:
  fit            the endpoint as the loop left it (held modes above k_pin at the loop's last draw)
  global swap    every fitted mode (k < 0.4) replaced by the truth's; the fit's held modes kept
  local swap     the fitted modes replaced by the truth's ONLY within 20 Mpc/h of the peak
                 (cos^2 edge to 30 Mpc/h, then band-limited back to k < 0.4)
  truth          the truth itself
If a swap lowers U, the loop sits in a local minimum and a better point exists that it did not
find; if every swap raises U, the peak is what this objective prefers given the held modes.

usage: LH_* as the loop, LH_START=truth python lightcone_peak_hybrid.py TAG
"""
import json
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC
from hyppm.inference.heft_p3_1_map_improve import smoothstep_taper, hermitian_weight

K_BAND, TAPER_W = 0.4, 6.0


def main():
    tag = sys.argv[1]
    P = LC.build_problem()
    forward, D_obs, x_true = P["forward"], P["D_obs"], P["x_true"]
    s2x, x2s, log_prior, norm_ll = P["s2x"], P["x2s"], P["log_prior"], P["norm_ll"]
    RES, NC, DX, SEED = LC.RES, LC.NC, LC.DX, LC.SEED
    kmag = onp.asarray(P["kmag"])
    NPD = 2 * NC
    kp = onp.fft.fftfreq(NPD, d=DX) * 2 * onp.pi
    kpr = onp.fft.rfftfreq(NPD, d=DX) * 2 * onp.pi
    kmag_pad = onp.sqrt(kp[:, None, None] ** 2 + kp[None, :, None] ** 2 + kpr[None, None, :] ** 2)
    W2h = jnp.asarray(smoothstep_taper(kmag_pad, K_BAND, TAPER_W) ** 2
                      * onp.asarray(hermitian_weight((NPD, NPD, NPD // 2 + 1))))

    def chi2(model):
        r = jnp.zeros((NPD,) * 3, dtype=model.dtype).at[:NC, :NC, :NC].set(model - D_obs)
        return 0.5 * norm_ll * jnp.sum(W2h * jnp.abs(jnp.fft.rfftn(r)) ** 2) / NPD ** 3

    def terms(x):
        x = jnp.asarray(x).at[0, 0, 0].set(0.0)
        return float(-log_prior(x)), float(chi2(forward(x)))

    z = onp.load(f"{LC.OUT}/anneal_{SEED}{tag}.npz")
    x_fit = jnp.asarray(z["x_final"])
    band = jnp.asarray(kmag < K_BAND)
    # the fit's peak on the fitted band, R = 8 Mpc/h
    g8 = jnp.asarray(onp.exp(-0.5 * (kmag * 8.0) ** 2))
    f8 = onp.asarray(jnp.fft.irfftn(x2s(jnp.where(band, x_fit, 0.0)) * g8, s=(RES,) * 3))[:NC, :NC, :NC]
    c = onp.unravel_index(onp.argmax(f8), f8.shape)
    ii, jj, kk = onp.meshgrid(*(onp.arange(RES),) * 3, indexing="ij")
    d = onp.sqrt(sum(((g - ci + RES // 2) % RES - RES // 2) ** 2 for g, ci in zip((ii, jj, kk), c))) * DX
    w = onp.clip((30.0 - d) / 10.0, 0.0, 1.0)
    w = onp.sin(0.5 * onp.pi * w) ** 2
    d_band = jnp.fft.irfftn(x2s(jnp.where(band, x_true - x_fit, 0.0)), s=(RES,) * 3)
    x_loc = x_fit + jnp.where(band, s2x(jnp.fft.rfftn(jnp.asarray(w) * d_band)), 0.0)

    cands = {"fit": x_fit, "global swap (k<0.4 <- truth)": jnp.where(band, x_true, x_fit),
             "local swap (<=20-30 Mpc/h of the peak)": x_loc, "truth": x_true}
    print(f"  seed {SEED} tag {tag}: fit peak at cell {tuple(int(v) for v in c)}", flush=True)
    rows = {}
    p0, l0 = terms(x_fit)
    for nm, x in cands.items():
        p, l = terms(x)
        f = onp.asarray(jnp.fft.irfftn(x2s(jnp.where(band, x, 0.0)) * g8, s=(RES,) * 3))[:NC, :NC, :NC]
        rows[nm] = dict(prior=p, chi2=l, U=p + l, dU_vs_fit=p + l - p0 - l0, nu_peak=float(f[c]))
        print(f"    {nm:42s} -ln prior {p:13.1f}  chi2_taper {l:13.1f}  U {p+l:13.1f}  "
              f"dU vs fit {p+l-p0-l0:+10.1f}  (d prior {p-p0:+9.1f}, d chi2 {l-l0:+9.1f})  "
              f"field at the peak (R=8, k<0.4) {f[c]:+.3f}", flush=True)
    import os
    knobs = f"_ef{os.environ.get('LH_EFOLDS', '3.5')}_gh{LC.RES_GH}"   # the model the mock was built with
    json.dump(dict(seed=SEED, tag=tag, knobs=knobs, peak_cell=[int(v) for v in c], rows=rows),
              open(f"{LC.OUT}/peak_hybrid_{SEED}_{tag.strip('_')}{knobs}.json", "w"), indent=1)
    print("  done", flush=True)


if __name__ == "__main__":
    main()
