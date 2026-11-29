"""Fisher analysis of the per-suite sub-grid fits (FLUID_RESULTS sec 16): at each suite's best-fit u, the Jacobian of the whitened residual
vector (reverse mode: the hydro kernels define custom VJPs, so forward mode is not available), F = J^T J, its eigen-directions, and
the marginal errors; then the suite-to-suite spread of the best fits measured in units of those errors -- the size of the model
misspecification in parameter space, and the directions a marginalisation prior has to open.

usage: python camels_fit_fisher.py [SUITE ...]   (reads results/gate_camels_fit.json; env CF_N / CF_STEPS as the fit)
-> results/gate_camels_fit_fisher.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camels_fit_subgrid as cf  # noqa: E402
from hyppm.fluid import subgrid_model as sm  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gate_camels_fit_fisher.json")


def main(suites):
    fits = json.load(open(cf.OUT))
    suites = suites or [s for s in ("TNG", "SIMBA", "Astrid") if s in fits]
    n, steps = int(os.environ.get("CF_N", 128)), int(os.environ.get("CF_STEPS", 24))
    dtype = jnp.float32
    base = sm.Model(n=n, n_steps=steps, fp=None, dtype=dtype)
    ob = base.forward()
    e = base.band_edges(kmax=4.0)
    P_tot0 = onp.asarray(base.band_power((1 - base.fbar) * ob["dm"] + base.fbar * ob["gas"], e))
    P_dm0 = onp.asarray(base.band_power(ob["dm"], e))
    rec = {k: v for k, v in (json.load(open(OUT)).items() if os.path.exists(OUT) else []) if k not in ("spread", "spread_over_err")}
    for s in suites:
        t0 = time.time()
        u = {k: jnp.asarray(v, dtype) for k, v in fits[s]["best_u"].items()}
        fp = cf.fiducial()
        m = sm.Model(n=n, n_steps=steps, fp=fp, dtype=dtype, cfl=0.6, theta0=sm.to_theta(u))
        T = cf.targets(s, base)
        TN = P_dm0 / T["P_dmo"]
        sig, sig_s = 0.05, 0.3 * onp.log(10)

        def rvec(u):
            out = m.forward(sm.to_theta(u))
            tot = (1 - m.fbar) * out["dm"] + m.fbar * out["gas"]
            pr = out["P"] / jnp.mean(out["P"])
            return jnp.concatenate([
                (jnp.log(m.band_power(tot, e) / P_tot0) - jnp.log(T["P_tot"] / T["P_dmo"])) / sig,
                (jnp.log(m.band_power(out["gas"], e) / T["P_gas"]) - jnp.log(TN)) / sig,
                (jnp.log(m.band_power(pr, e) / T["P_press"]) - jnp.log(TN)) / sig,
                jnp.stack([jnp.log(jnp.mean(out["P"]) / T["mean_p"]), jnp.log(out["m_star"] / cf.VOL / T["rho_star"]),
                           jnp.log(out["m_bh"] / cf.VOL / T["rho_bh"])]) / sig_s])
        # one reverse pass per residual row (jax.jacrev vmaps the backward over all rows: 247 GiB at 256^3)
        keys = list(cf.FIT)
        r0 = onp.asarray(jax.jit(rvec)(u))
        row = jax.jit(lambda u, ct: jax.vjp(rvec, u)[1](ct)[0])
        Jm = onp.zeros((r0.size, len(keys)))
        for i in range(r0.size):
            g = row(u, jnp.zeros(r0.size, dtype).at[i].set(1.0))
            Jm[i] = [float(g[k]) for k in keys]
        F = Jm.T @ Jm
        w, V = onp.linalg.eigh(F)
        cov = onp.linalg.pinv(F, rcond=1e-10)
        err = onp.sqrt(onp.clip(onp.diag(cov), 0, None))
        rec[s] = dict(keys=keys, F=F.tolist(), eig=w.tolist(), eigvec=V.T.tolist(), marg_err=dict(zip(keys, err.tolist())),
                      best_u=fits[s]["best_u"], t_s=time.time() - t0)
        print(f"[fisher {s}] eigenvalues " + " ".join(f"{x:.2g}" for x in w) + f" ({time.time() - t0:.0f} s)", flush=True)
        print(f"[fisher {s}] marginal errors (u: ln for positive params) " + " ".join(f"{k} {v:.3g}" for k, v in zip(keys, err)),
              flush=True)
        top = V[:, -1]
        print(f"[fisher {s}] best-constrained direction: " + " ".join(f"{k} {c:+.2f}" for k, c in zip(keys, top) if abs(c) > 0.15),
              flush=True)
        low = V[:, 0]
        print(f"[fisher {s}] least-constrained direction: " + " ".join(f"{k} {c:+.2f}" for k, c in zip(keys, low) if abs(c) > 0.15),
              flush=True)
    if len([s for s in rec if s in fits]) > 1:
        keys = list(cf.FIT)
        sl = [s for s in rec if s in fits]
        U = onp.array([[rec[s]["best_u"][k] for k in keys] for s in sl])
        spread = U.std(0)
        err = onp.array([[rec[s]["marg_err"][k] for k in keys] for s in sl]).mean(0)
        rec["spread"] = dict(zip(keys, spread.tolist()))
        rec["spread_over_err"] = dict(zip(keys, (spread / onp.maximum(err, 1e-12)).tolist()))
        print("[fisher] suite-to-suite spread of the best fits / mean marginal error: "
              + " ".join(f"{k} {v:.2g}" for k, v in rec["spread_over_err"].items()), flush=True)
    json.dump(rec, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
