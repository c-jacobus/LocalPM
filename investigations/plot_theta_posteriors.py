"""Corner plots of the hydro sub-grid parameter posteriors (FLUID_RESULTS sec 20) from results/gate_hydro_theta_hmc.json.

  fisher  per code: the Laplace / Fisher forecast at each likelihood's MAP (Gaussian in the sampling coordinates q with covariance
          inverse(mass), the saddle-free finite-difference Hessian + prior precision), summary vs field; plus all codes' field-level
          forecasts in one panel set. Keys map256_<code>_<lik>.
  hmc     per code: the HMC samples after warm-up (keys <code>_<lik>), summary vs field, with the Fisher forecast of the same run.
Axes: log10 theta for the positive parameters, log10 M_kin as is, f_kin,SN = sigmoid(q). House corner format (hyppm/plotting/corner.py).

usage: python plot_theta_posteriors.py {fisher|hmc}   -> figures/hydro_theta_<mode>_<code>.{pdf,png}, figures/hydro_theta_<mode>_codes.{pdf,png}
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as onp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
REC = os.path.join(ROOT, "results", "gate_hydro_theta_hmc.json")
CODES = ("TNG", "SIMBA", "Astrid")
LABEL = {"eps_star": r"$\log_{10}\epsilon_\star$", "eps_sn": r"$\log_{10}\epsilon_{\rm SN}$", "sn_kin_frac": r"$f_{\rm kin,SN}$",
         "dT_kin_sn": r"$\log_{10}\Delta T_{\rm kin,SN}$", "f_bh": r"$\log_{10}f_{\rm BH}$", "eps_rf": r"$\log_{10}\epsilon_{\rm r}$",
         "eps_kin": r"$\log_{10}\epsilon_{\rm kin}$", "dT_kin": r"$\log_{10}\Delta T_{\rm kin}$", "log10_m_kin": r"$\log_{10}M_{\rm kin}$"}


def display(Q, params, bound=None):
    out = onp.empty_like(Q)
    bound = bound or {}
    for i, k in enumerate(params):
        if k in bound:                                                       # sec 20.11: logit of log10 dT on [lo, hi]
            lo, hi = bound[k]
            out[:, i] = lo + (hi - lo) / (1 + onp.exp(-Q[:, i]))
        elif k == "sn_kin_frac":
            out[:, i] = 1 / (1 + onp.exp(-Q[:, i]))
        elif k == "log10_m_kin":
            out[:, i] = Q[:, i]
        else:
            out[:, i] = Q[:, i] / math.log(10)
    return out


def tk(params, series=None):
    """explicit ticks only for f_kin,SN (bounded in [0, 1]: automatic ticks crowd), chosen from the data's extent."""
    out = []
    for i, k in enumerate(params):
        if k != "sn_kin_frac":
            out.append(None); continue
        hi = max(float(onp.percentile(v[:, i], 99.5)) for v in series.values()) if series else 1.0
        out.append(onp.array([0.0, 0.5, 1.0]) if hi > 0.6 else (onp.array([0.0, 0.1, 0.2, 0.3]) if hi > 0.25 else onp.array([0.0, 0.05, 0.1, 0.15])))
    return out


def laplace_draws(r, n=40000, seed=0):
    C = onp.linalg.inv(onp.asarray(r["mass"]))
    return onp.random.default_rng(seed).multivariate_normal(onp.asarray(r["q_map"]), C, n)


def hmc_draws(r):
    S = onp.asarray(r["samples_q"])
    if os.environ.get("PT_RANGE"):                                           # e.g. "10:56": a chosen stretch (sec 20.12), not the record's warm-up
        a, b = (int(x) for x in os.environ["PT_RANGE"].split(":"))
        return S[a:b]
    return S[r["n_warm"]:] if len(S) > r["n_warm"] + 10 else None


def main(mode):
    import matplotlib
    matplotlib.use("Agg")
    from hyppm.plotting.style import use_prd_style
    from hyppm.plotting.corner import corner
    use_prd_style()
    R = json.load(open(REC))
    combined, combined_s, params = {}, {}, None
    for c in CODES:
        series = {}
        for lik in ("summary", "field"):
            if mode == "fisher":
                r = R.get(f"map256_{c}_{lik}") or R.get(f"{c}_{lik}")             # node MAP run, else the batch chain's MAP / mass
                if r is None or "mass" not in r:
                    continue
                series[f"{lik} (Fisher)"] = display(laplace_draws(r), r["params"], r.get("bound")); params = r["params"]
                (combined if lik == "field" else combined_s)[c] = series[f"{lik} (Fisher)"]
            else:
                r = R.get(f"{c}_{lik}_bnd") or R.get(f"{c}_{lik}")                 # sec 20.11: the bounded-temperature chain first
                if r is None or hmc_draws(r) is None:
                    continue
                series[f"{lik} HMC ({len(hmc_draws(r))})"] = display(hmc_draws(r), r["params"], r.get("bound")); params = r["params"]
                rf = r                                                        # the Fisher forecast of the SAME run (same coordinates)
                if rf is not None and "mass" in rf:
                    series[f"{lik} (Fisher)"] = display(laplace_draws(rf), rf["params"], rf.get("bound"))
                (combined if lik == "field" else combined_s)[c] = series[f"{lik} HMC ({len(hmc_draws(r))})"]
        if not series:
            continue
        fig, _ = corner(series, [LABEL[k] for k in params], cell=1.2, ticks=tk(params, series), title=f"{c}: sub-grid posterior at fixed phases"
                        + (" (Fisher forecast)" if mode == "fisher" else ""))
        out = os.path.join(ROOT, "figures", f"hydro_theta_{mode}_{c}")
        fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
        print("->", out + ".{pdf,png}", flush=True)
    for lik, comb in (("field", combined), ("summary", combined_s)):
        if len(comb) < 2:
            continue
        fig, _ = corner(comb, [LABEL[k] for k in params], cell=1.2, ticks=tk(params, comb),
                        title=f"{lik}, three codes" + (" (Fisher forecast)" if mode == "fisher" else " (HMC)"))
        out = os.path.join(ROOT, "figures", f"hydro_theta_{mode}_codes_{lik}")
        fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
        print("->", out + ".{pdf,png}", flush=True)
    if False:
        fig, _ = corner(combined, [LABEL[k] for k in params], cell=1.2, ticks=tk(params, comb),
                        title="field level, three codes" + (" (Fisher forecast)" if mode == "fisher" else " (HMC)"))
        out = os.path.join(ROOT, "figures", f"hydro_theta_{mode}_codes")
        fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
        print("->", out + ".{pdf,png}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fisher")
