"""REALISTIC_HALO_MODEL.md 7.31 tests 4-5 (diagnostic; uses the truth):
  4. U from linearly INTERPOLATED packs vs packs built EXACTLY at mid-lattice-cell Omega_m, at the true phases: the
     difference and the dU/dOm it implies;
  5. dU/dOm at fixed s, decomposed (quadratic prior, Jacobian, likelihood), at 7.30's chain snapshots (physical s): in
     equilibrium its posterior mean is 0, and a systematic sign shows which term pushes Omega_m.
-> results/omega_iso_target.json"""
import json, os, sys
from pathlib import Path
import numpy as onp
import jax.numpy as jnp
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omega_hmc_open as OH
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); RES = Path(__file__).resolve().parents[1] / "results"
PO = OH.Posterior(); SH = OH.SHAPE; h = OH.H_FD; ninv = OH.N_BAR * OH.DX ** 3
km = OH.kgrid(); w = onp.full(km.shape[-1], 2.0); w[0] = 1.0; w[-1] = 1.0; wH = jnp.asarray(onp.broadcast_to(w, km.shape) * (km > 0))
F = onp.load(OH.FISHER_FILE); a = jnp.asarray(F / (1 + F)); Sf = PO.p0["sqrt_var"]
if OH.PARAM == "whitened":             # SAMPLING_RESULTS 9.3: a = 0 gives prior 0.5|s|^2, no Jacobian, galaxy at S(Om)
    a = jnp.zeros_like(a)
assert OH.PARAM in ("partial", "whitened"), "parts() scores only the partial / whitened priors"
Kf = lambda x, f: jnp.fft.irfftn(jnp.fft.rfftn(x) * f, s=SH)


def parts(s, p):
    """(quadratic prior, Jacobian, likelihood) of U at phases s with the pack p."""
    S = p["sqrt_var"]; Rr = jnp.where(S > 0, Sf / jnp.where(S > 0, S, 1.0), 1.0)
    q = 0.5 * float(jnp.sum(Kf(s, Rr ** a) ** 2)); ld = -float(jnp.sum(wH * a * jnp.log(Rr)))
    g = PO.galaxy(s, Sf / Rr ** (1.0 - a), p["vfac"], p["tab"])
    if OH.GPYR:                            # 7.35-7.36: the Gaussian-pyramid projection likelihood
        return q, ld, 0.5 * ninv * float(OH.gpyr_proj_quad(g - PO.data, OH.GPYR)[0])
    if OH.POOL:                            # 7.34: the pooled (Haar) multi-scale likelihood
        return q, ld, 0.5 * ninv * (8.0 ** OH.POOL) * float(jnp.sum(OH.pool_l(g - PO.data, OH.POOL) ** 2))
    if PO.Tk is not None:                  # 7.33: the band-limited (tapered) target, OM_LIK_KCAP
        o_, n_ = OH.ORIGIN, OH.NC
        rk = jnp.fft.rfftn(jnp.zeros(SH).at[o_:o_ + n_, o_:o_ + n_, o_:o_ + n_].set(g - PO.data))
        w0 = onp.full(km.shape[-1], 2.0); w0[0] = 1.0; w0[-1] = 1.0
        return q, ld, 0.5 * ninv * float(jnp.sum(jnp.asarray(onp.broadcast_to(w0, km.shape)) * PO.Tk * jnp.abs(rk) ** 2)) / float(SH[0] ** 3)
    return q, ld, 0.5 * ninv * float(jnp.sum((g - PO.data) ** 2))


out = dict(interp=[], snapshots=[])
# ---- 4. interpolation vs exact, at the true phases
for om in (() if os.environ.get("ISO_SKIP_INTERP") == "1" else (0.30, 0.3175 + OH.LAT / 2, 0.35, 0.40, 0.44)):
    om_mid = (onp.floor(om / OH.LAT) + 0.5) * OH.LAT
    pi, pe = OH.pack(om_mid), OH.build_pack(om_mid)
    ui, ue = parts(PO.s_true, pi), parts(PO.s_true, pe)
    # dU/dOm from the interpolated packs (what the sampler sees) vs from exact packs at +-h
    gi = (sum(parts(PO.s_true, OH.pack(om_mid + h))) - sum(parts(PO.s_true, OH.pack(om_mid - h)))) / (2 * h)
    ge = (sum(parts(PO.s_true, OH.build_pack(om_mid + h))) - sum(parts(PO.s_true, OH.build_pack(om_mid - h)))) / (2 * h)
    r = dict(om=float(om_mid), dU_interp_minus_exact=[float(x - y) for x, y in zip(ui, ue)], dUdOm_interp=gi, dUdOm_exact=ge)
    out["interp"].append(r)
    print(f"[interp] Om {om_mid:.5f}: U_interp - U_exact (quad / jac / lik) = " + " / ".join(f"{v:+.3f}" for v in r["dU_interp_minus_exact"])
          + f"; dU/dOm interp {gi:+.2f} exact {ge:+.2f}", flush=True)
# ---- 5. the score along 7.30's chains (snapshots hold PHYSICAL s)
TAGS = os.environ.get("ISO_TAGS", "p128shtN,p128shwN").split(",")
for tag in TAGS:
    for c in [int(v) for v in os.environ.get("ISO_CHAINS", "0,1,2,3,4,5,6,7").split(",")]:
        for f in sorted((R / f"omega_hmc_{tag}" / f"chain{c}").glob("snap_*.npz")):
            z = onp.load(f); s = jnp.asarray(z["s"], jnp.float64); om = float(z["om"])
            if not (OH.LO + 3 * h < om < OH.HI - 3 * h):
                continue
            pp, pm = OH.pack(om + h), OH.pack(om - h)
            d = [(x - y) / (2 * h) for x, y in zip(parts(s, pp), parts(s, pm))]
            r = dict(tag=tag, chain=c, snap=f.stem, om=om, dq=d[0], djac=d[1], dlik=d[2], total=sum(d))
            out["snapshots"].append(r)
            print(f"[score] {tag}/c{c}/{f.stem}: Om {om:.4f} dU/dOm = quad {d[0]:+.3e} + jac {d[1]:+.3e} + lik {d[2]:+.3e} = {sum(d):+.3e}", flush=True)
for tag in TAGS:
    tot = [r["total"] for r in out["snapshots"] if r["tag"] == tag and r["snap"] != "snap_00000"]
    if tot:
        print(f"[score] {tag}: mean over {len(tot)} non-initial snapshots {onp.mean(tot):+.3e} +- "
              f"{onp.std(tot) / onp.sqrt(len(tot)):.2e} (equilibrium: 0)")
(RES / os.environ.get("ISO_OUT", "omega_iso_target.json")).write_text(json.dumps(out, indent=1))
