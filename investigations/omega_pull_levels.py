"""REALISTIC_HALO_MODEL.md 7.35: WHICH SCALES PULL OMEGA_M? The target likelihood (OM_LIK_GPYR level l) is
0.5 n dx^3 |P r|^2 (P the pyramid projector, r = g - d on the footprint); the HAAR decomposition of the projected residual
P r into levels j = 0 (cell-scale details) .. coarsest (the footprint mean) is ORTHOGONAL, so the per-level chi^2 sum
EXACTLY to the target likelihood. At each chain snapshot, dU/dOm is split into: prior quadratic, prior Jacobian, and the
likelihood per Haar level, by central differences (h = OM_H) in two directions:
  fixed s  -- (s, Om +- h): the conditional pull;
  valley   -- (s +- C h, Om +- h) with the chain's FROZEN shear C: the direction the chain moves along.
dU/dOm < 0 pulls Omega_m UP (toward the 0.45 wall).
    OM_LIK_GPYR=1 ... python omega_pull_levels.py TAG[,TAG...]   -> results/omega_pull_levels.json"""
import json, os, sys
from pathlib import Path
import numpy as onp
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_hmc_open as OH
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
PO = OH.Posterior(); SH = OH.SHAPE; h = OH.H_FD; ninv = OH.N_BAR * OH.DX ** 3; sig2 = 1.0 / ninv
km = OH.kgrid(); w = onp.full(km.shape[-1], 2.0); w[0] = 1.0; w[-1] = 1.0; wH = jnp.asarray(onp.broadcast_to(w, km.shape) * (km > 0))
F = onp.load(OH.FISHER_FILE); a = jnp.asarray(F / (1 + F)); Sf = PO.p0["sqrt_var"]
Kf = lambda x, f: jnp.fft.irfftn(jnp.fft.rfftn(x) * f, s=SH)
lev = OH.GPYR


def parts(s, om):
    p = OH.pack(om); S = p["sqrt_var"]; Rr = jnp.where(S > 0, Sf / jnp.where(S > 0, S, 1.0), 1.0)
    q = 0.5 * float(jnp.sum(Kf(s, Rr ** a) ** 2)); ld = -float(jnp.sum(wH * a * jnp.log(Rr)))
    g = PO.galaxy(s, Sf / Rr ** (1.0 - a), p["vfac"], p["tab"])
    r = g - PO.data
    Pr = OH.gpyr_proj_quad(r, lev)[1] if lev > 0 else r
    lv = OH.haar_level_chi2(Pr, 0, sig2)
    return dict(quad=q, jac=ld, levels=[(f"{t[0][0]}{t[1]}", 0.5 * t[2]) for t in lv])


def slope(sp, sm):
    d = dict(quad=(sp["quad"] - sm["quad"]) / (2 * h), jac=(sp["jac"] - sm["jac"]) / (2 * h))
    d["levels"] = {n: (vp - vm) / (2 * h) for (n, vp), (_, vm) in zip(sp["levels"], sm["levels"])}
    d["lik"] = sum(d["levels"].values()); d["total"] = d["quad"] + d["jac"] + d["lik"]
    return d


rows = []
for tag in sys.argv[1].split(","):
    for c in range(4):
        cd = R / f"omega_hmc_{tag}" / f"chain{c}"
        if not (cd / "state.npz").exists():
            continue
        z = onp.load(cd / "state.npz", allow_pickle=True); da = json.loads(str(z["da"]))
        rel = da.get("hold_until"); C = jnp.asarray(onp.load(cd / "shear_C_current.npy")) if (cd / "shear_C_current.npy").exists() else None
        for f in sorted(cd.glob("snap_*.npz")):
            it = int(f.stem[5:]); zz = onp.load(f); s = jnp.asarray(zz["s"], jnp.float64); om = float(zz["om"])
            if not (OH.LO + 3 * h < om < OH.HI - 3 * h):
                continue
            fixed = slope(parts(s, om + h), parts(s, om - h))
            valley = slope(parts(s + C * h, om + h), parts(s - C * h, om - h)) if (C is not None and rel and it > rel) else None
            rows.append(dict(tag=tag, chain=c, it=it, om=om, released=bool(rel and it > rel), fixed=fixed, valley=valley))
            print(f"{tag}/c{c}/{it}: Om {om:.3f} fixed-s total {fixed['total']:+.0f} (prior {fixed['quad'] + fixed['jac']:+.0f}, lik "
                  + " ".join(f"{k}:{v:+.0f}" for k, v in fixed["levels"].items()) + ")"
                  + (f" | valley total {valley['total']:+.0f} (prior {valley['quad'] + valley['jac']:+.0f}, lik "
                     + " ".join(f"{k}:{v:+.0f}" for k, v in valley["levels"].items()) + ")" if valley else ""), flush=True)
(RES / "omega_pull_levels.json").write_text(json.dumps(rows, indent=1))
for grp, sel in (("truth start, released", lambda r: r["tag"].endswith("_t") and r["released"]),
                 ("truth-free, released", lambda r: r["tag"].endswith("_w") and r["released"]),
                 ("all held (pre-release)", lambda r: not r["released"])):
    v = [r for r in rows if sel(r)]
    for kind in ("fixed", "valley"):
        vv = [r[kind] for r in v if r[kind]]
        if not vv:
            continue
        names = list(vv[0]["levels"].keys())
        m = lambda key: onp.mean([x[key] for x in vv]); e = lambda key: onp.std([x[key] for x in vv]) / onp.sqrt(len(vv))
        lm = {n: (onp.mean([x["levels"][n] for x in vv]), onp.std([x["levels"][n] for x in vv]) / onp.sqrt(len(vv))) for n in names}
        print(f"== {grp} [{kind}], n {len(vv)}, Om {onp.mean([r['om'] for r in v]):.3f}: total {m('total'):+.0f}+-{e('total'):.0f} | "
              f"prior quad+jac {onp.mean([x['quad'] + x['jac'] for x in vv]):+.0f}+-{onp.std([x['quad'] + x['jac'] for x in vv]) / onp.sqrt(len(vv)):.0f} | "
              + " ".join(f"{n} {lm[n][0]:+.0f}+-{lm[n][1]:.0f}" for n in names))
