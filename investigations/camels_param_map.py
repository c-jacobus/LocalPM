"""Map each CAMELS code's own astrophysical parameters (A_SN1, A_AGN1, A_SN2, A_AGN2) onto our sub-grid theta (FLUID_RESULTS sec 21), so
that the SAME numbers in their code and ours give the same result.

Calibration data: the CAMELS 1P set (seed 67; one parameter varied at a time over 0.25, 0.5, 1, 2, 4 x the code's fiducial), each run fitted
by `hydro_theta_hmc.py` (summary likelihood, MAP + Laplace sigma, records map256_<code>_1P_<run>_summary; the fiducial p1_0 is A = 1).
Model, per code and per our parameter i, in the sampling coordinates q (ln theta; logit for bounded ones):
    q_i(A) = q_i0 + sum_j b_ij ln A_j  [+ c_ij (ln A_j)^2 with QUAD]
weighted least squares with each fit's Laplace sigma (prior-dominated parameters get correspondingly uncertain slopes).

usage: python camels_param_map.py fit [--holdout]        -> results/camels_param_map.json (holdout: fit on 0.25 / 4 / 1, keep 0.5 / 2 apart)
       python camels_param_map.py validate CODE RUN ...  forward at theta(A) of each run vs that run's own MAP: delta chi^2 of the
                                                         summary likelihood -> results/gate_camels_param_map.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REC = os.path.join(ROOT, "results", "gate_hydro_theta_hmc.json")
OUT = os.path.join(ROOT, "results", "camels_param_map.json")
GATE = os.path.join(ROOT, "results", "gate_camels_param_map.json")
CODES = ("TNG", "SIMBA", "Astrid")
ANAMES = ("A_SN1", "A_AGN1", "A_SN2", "A_AGN2")            # CAMELS 1P p3, p4, p5, p6
VAL = {"n2": 0.25, "n1": 0.5, "0": 1.0, "1": 2.0, "2": 4.0}


def run_A(run):
    """1P run name -> (A_SN1, A_AGN1, A_SN2, A_AGN2)."""
    A = [1.0] * 4
    p, v = run.split("_")[0][1:], run.split("_")[1]
    if int(p) in (3, 4, 5, 6):
        A[int(p) - 3] = VAL[v]
    return A


def gather(code, runs=None):
    R = json.load(open(REC))
    rows = []
    for k, r in R.items():
        pre = f"map256_{code}_1P_"
        if not (k.startswith(pre) and k.endswith("_summary")):
            continue
        run = k[len(pre):-len("_summary")]
        if runs is not None and run not in runs:
            continue
        sig = onp.sqrt(onp.diag(onp.linalg.inv(onp.asarray(r["mass"]))))
        rows.append(dict(run=run, A=run_A(run), q=onp.asarray(r["q_map"]), sig=sig, params=r["params"], bound=r.get("bound") or {}))
    return rows


def fit(holdout=False, quad=False):
    out = {}
    for code in CODES:
        keep = None
        if holdout:
            keep = ["p1_0"] + [f"p{p}_{v}" for p in (3, 4, 5, 6) for v in ("n2", "2")]
        rows = gather(code, keep)
        if not rows or not any(r["run"] == "p1_0" for r in rows):
            print(f"[fit] {code}: {len(rows)} runs, no fiducial yet -- skipped"); continue
        params = rows[0]["params"]
        X = onp.array([[1.0] + [math.log(a) for a in r["A"]] + ([math.log(a) ** 2 for a in r["A"]] if quad else []) for r in rows])
        coef, err = [], []
        for i in range(len(params)):
            y = onp.array([r["q"][i] for r in rows]); w = 1.0 / onp.array([r["sig"][i] for r in rows]) ** 2
            A_ = X * w[:, None]
            C = onp.linalg.pinv(X.T @ A_)
            b = C @ (A_.T @ y)
            coef.append(b.tolist()); err.append(onp.sqrt(onp.diag(C)).tolist())
        out[code] = dict(params=params, bound=rows[0]["bound"], runs=[r["run"] for r in rows], quad=quad, coef=coef, coef_err=err,
                         terms=["1"] + [f"ln {a}" for a in ANAMES] + ([f"(ln {a})^2" for a in ANAMES] if quad else []))
        print(f"[fit] {code}: {len(rows)} runs ({', '.join(r['run'] for r in rows)})")
        for i, k in enumerate(params):
            b, e = coef[i], err[i]
            print(f"   {k:12s} q0 {b[0]:+7.3f} | " + " ".join(f"d/d{ANAMES[j]} {b[j + 1]:+6.2f}+-{e[j + 1]:.2f}" for j in range(4)), flush=True)
    rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
    rec["holdout" if holdout else "all"] = out
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
    return out


def q_of_A(code, A, which="all"):
    m = json.load(open(OUT))[which][code]
    x = [1.0] + [math.log(a) for a in A] + ([math.log(a) ** 2 for a in A] if m["quad"] else [])
    return onp.array([float(onp.dot(c, x)) for c in m["coef"]]), m


def validate(code, runs, which="holdout"):
    os.environ.setdefault("SM_IC", "dL_unit_256_1P.npy")
    import jax.numpy as jnp
    import hydro_theta_hmc as ht
    R = json.load(open(REC))
    gate = json.load(open(GATE)) if os.path.exists(GATE) else {}
    for run in runs:
        q_pred, m = q_of_A(code, run_A(run), which)
        ht.BOUND.clear(); ht.BOUND.update({k: tuple(v) for k, v in m["bound"].items()})
        rmap = R[f"map256_{code}_1P_{run}_summary"]
        q_map = onp.asarray(rmap["q_map"])
        mdl, vg, info = ht.build(f"{code}_1P_{run}", "summary", 256, 96, q_pred, float(os.environ.get("HT_CFL", 0.6)))
        (U_p, (chi_p, c_p)), _ = vg(jnp.asarray(q_pred, jnp.float32))
        (U_m, (chi_m, c_m)), _ = vg(jnp.asarray(q_map, jnp.float32))      # the run's own MAP, on the SAME schedule
        sig = onp.sqrt(onp.diag(onp.linalg.inv(onp.asarray(rmap["mass"]))))
        pull = (q_pred - q_map) / sig
        g = dict(code=code, run=run, A=run_A(run), which=which, U_pred=float(U_p), U_map=float(U_m), dU=float(U_p - U_m),
                 chi2_pred={k: float(v) for k, v in chi_p.items()}, chi2_map={k: float(v) for k, v in chi_m.items()},
                 pull_q=dict(zip(m["params"], pull.tolist())), theta_pred=ht.theta_phys(q_pred))
        gate[f"{code}_{run}_{which}"] = g
        print(f"[validate] {code} {run} A={run_A(run)}: U(theta(A)) {U_p:.1f} vs U(own MAP) {U_m:.1f} -> dU {U_p - U_m:+.1f}; pulls "
              + " ".join(f"{k} {v:+.1f}" for k, v in zip(m["params"], pull)), flush=True)
        json.dump(gate, open(GATE + ".tmp", "w"), indent=1); os.replace(GATE + ".tmp", GATE)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fit":
        fit(holdout="--holdout" in a, quad="--quad" in a)
    else:
        validate(a[1], a[2:], os.environ.get("PM_WHICH", "holdout"))
