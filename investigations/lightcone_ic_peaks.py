"""How extreme is the loop's initial-field peak at the big cluster, and does the likelihood demand it?

User report (movies of the texture-fixed lightcone loop, both seeds): the fitted initial field
carries a massive overdensity around a galaxy cluster, higher than the truth's -- "not penalised
for overcommitting". Three absolute measurements, none ratioed against the field under test:

1. PEAK HEIGHTS nu = delta_R / sigma_R, Gaussian smoothing R = 4 / 8 / 12 Mpc/h, in the observed
   cube. sigma_R and the extreme-value reference (the maximum nu a Gaussian field of this cube
   reaches) come from INDEPENDENT PRIOR DRAWS -- the cosmology, never the fit. Truth and fit are
   compared on the SAME band (k < 0.4, the band the fit was allowed to move) and on the full
   field, at the fit's peak and at the truth's own peak.
2. WHICH MODES carry the excess: the fit-minus-truth value at the fit's peak, split by k shell.
3. THE LIKELIHOOD AT THE CLUSTER: galaxies within 20 Mpc/h of the peak (data, noiseless truth
   model, fit model) and the local chi^2 sum (r^2 / sigma^2, the loop's own residual) for the
   truth and for the fit. A fit that is closer to the DATA than the truth is there is fitting
   noise; one that is further away is paying likelihood for something else.

usage: LH_* as the loop, LH_START=truth python lightcone_ic_peaks.py TAG [TAG...]
"""
import json
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import lightcone_hmc_collapse as LC

RS = (4.0, 8.0, 12.0)
BAND = 0.4
SHELLS = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 9.0)]


def main():
    tags = sys.argv[1:]
    P = LC.build_problem()
    forward, D_obs, d_clean, x_true = P["forward"], P["D_obs"], P["d_clean"], P["x_true"]
    s2x, x2s, draw = P["s2x"], P["x2s"], P["draw"]
    RES, NC, DX, SEED, BOX = LC.RES, LC.NC, LC.DX, LC.SEED, LC.BOX
    nv = float(P["noise_var"])
    kv = onp.fft.fftfreq(RES, d=DX) * 2 * onp.pi
    kmag = onp.sqrt(sum(k ** 2 for k in onp.meshgrid(kv, kv, kv[:RES // 2 + 1], indexing="ij")))

    def field(x, R=0.0, kmax=None, klo=0.0):
        f = x2s(jnp.asarray(x).at[0, 0, 0].set(0.0))
        w = onp.exp(-0.5 * (kmag * R) ** 2)
        if kmax is not None:
            w = w * ((kmag >= klo) & (kmag < kmax))
        return onp.asarray(jnp.fft.irfftn(f * jnp.asarray(w), s=(RES,) * 3))[:NC, :NC, :NC]

    # sigma_R and the extreme-value reference from independent prior draws (the cosmology)
    draws = [s2x(draw(onp.random.default_rng(900 + i))).at[0, 0, 0].set(0.0) for i in range(6)]
    ref = {}
    for R in RS:
        for lab, km in (("full", None), (f"k<{BAND}", BAND)):
            fs = [field(d, R, km) for d in draws]
            sig = float(onp.sqrt(onp.mean([f.var() for f in fs])))
            mx = [float(f.max() / sig) for f in fs]
            ref[(R, lab)] = sig
            print(f"  prior draws R={R:4.1f} {lab:7s}: sigma_R = {sig:.4f}; max nu in the cube over "
                  f"6 draws = {onp.mean(mx):.2f} +- {onp.std(mx):.2f} (range {min(mx):.2f}-"
                  f"{max(mx):.2f}); frac nu>3 {onp.mean([onp.mean(f > 3 * sig) for f in fs]):.2e}",
                  flush=True)
    out = {"seed": SEED, "ref": {f"{k[0]}_{k[1]}": v for k, v in ref.items()}, "fits": {}}

    fields = {"truth": x_true}
    for t in tags:
        z = onp.load(f"{LC.OUT}/anneal_{SEED}{t}.npz")
        fields[f"{t}:rb"] = jnp.asarray(z["x_rb"])
        fields[f"{t}:final"] = jnp.asarray(z["x_final"])

    # locations: the truth's peak and each fit's peak, at R = 8 on the fitted band
    loc = {}
    for nm, x in fields.items():
        f = field(x, 8.0, BAND)
        loc[nm] = onp.unravel_index(onp.argmax(f), f.shape)
    ii, jj, kk = onp.meshgrid(*(onp.arange(NC),) * 3, indexing="ij")

    def ball(c, r_mpc):
        d2 = sum(((g - ci + NC // 2) % NC - NC // 2) ** 2 for g, ci in zip((ii, jj, kk), c))
        return d2 * DX ** 2 <= r_mpc ** 2

    g_true = onp.asarray(d_clean)
    D = onp.asarray(D_obs)
    for nm, x in fields.items():
        row = {"peak_cell": [int(v) for v in loc[nm]]}
        print(f"\n  {nm}: peak (R=8, k<{BAND}) at cell {tuple(int(v) for v in loc[nm])}", flush=True)
        for R in RS:
            for lab, km in (("full", None), (f"k<{BAND}", BAND)):
                sig = ref[(R, lab)]
                f = field(x, R, km)
                ft = field(x_true, R, km)
                c = loc[nm]
                row[f"nu_max_R{R:g}_{lab}"] = float(f.max() / sig)
                row[f"nu_at_peak_R{R:g}_{lab}"] = float(f[c] / sig)
                row[f"truth_nu_at_peak_R{R:g}_{lab}"] = float(ft[c] / sig)
                row[f"frac_nu_gt3_R{R:g}_{lab}"] = float(onp.mean(f > 3 * sig))
                print(f"    R={R:4.1f} {lab:7s}: max nu {f.max()/sig:5.2f} | at this peak: this "
                      f"field {f[c]/sig:5.2f}, truth {ft[c]/sig:5.2f} | frac nu>3 "
                      f"{onp.mean(f > 3*sig):.2e}", flush=True)
        if nm != "truth":
            c = loc[nm]
            parts = [float((field(x, 8.0, hi, lo)[c] - field(x_true, 8.0, hi, lo)[c])
                           / ref[(8.0, "full")]) for lo, hi in SHELLS]
            row["excess_by_shell_R8"] = parts
            print("    fit - truth at the peak (R=8, units of sigma_8), by k shell "
                  + " ".join(f"[{lo:.2f},{hi:.2f}): {p:+.2f}" for (lo, hi), p in zip(SHELLS, parts)),
                  flush=True)
            g_fit = onp.asarray(forward(x))
            for rb in (10.0, 20.0):
                m = ball(c, rb)
                row[f"gal_sum_r{rb:g}"] = dict(data=float(D[m].sum()), truth_model=float(g_true[m].sum()),
                                               fit_model=float(g_fit[m].sum()))
                chi_t = float(((g_true - D)[m] ** 2).sum() / nv)
                chi_f = float(((g_fit - D)[m] ** 2).sum() / nv)
                row[f"chi2_r{rb:g}"] = dict(truth=chi_t, fit=chi_f, n_cells=int(m.sum()))
                print(f"    within {rb:.0f} Mpc/h of the peak: sum delta_g data {D[m].sum():9.0f}  "
                      f"truth model {g_true[m].sum():9.0f}  fit model {g_fit[m].sum():9.0f} | chi^2 "
                      f"truth {chi_t:9.1f}  fit {chi_f:9.1f}  ({int(m.sum())} cells)", flush=True)
        out["fits"][nm] = row
    json.dump(out, open(f"{LC.OUT}/ic_peaks_{SEED}_" + "+".join(t.strip("_") for t in tags)
                        + ".json", "w"), indent=1)
    print("  done", flush=True)


if __name__ == "__main__":
    main()
