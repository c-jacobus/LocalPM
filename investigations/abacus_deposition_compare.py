"""Galaxy deposition on a MATCHED forward against AbacusSummit HOD galaxies: ours (Lagrangian HEFT operators carried by the particles, CIC) vs
MujicLambda's (arXiv:2604.26823: Eulerian  lambda = Nbar (1 + delta_m)^alpha sigmoid(K (delta_m - delta_th))  on the evolved matter mesh). SAMPLING_RESULTS 9.130.

    python abacus_deposition_compare.py TRAIN TEST [TARGET]      # e.g. 3000 3001 sat   (one GPU; TARGET = sat | bgs, abacus_tracer_validation.HODS)

Forward (shared by both models): the saved state of abacus_evolved_ops.py `build` -- Abacus's own ICs at 256^3 / 500 Mpc/h, Zel'dovich + BullFrog
PM to z = 0.2 (abacus_tracer_validation.py protocol); real-space positions q + psi_ev, redshift-space `s` (LOS = z). Targets: CompaSO HOD galaxies
of the same box in real and in redshift space (same random draws; the redshift-space one must equal the cached T_<TARGET>).
  ours            : 5 operators (1, delta, delta^2, s^2, lap delta at Lambda = k_Nyq / 2) deposited at the particles; coefficients by least squares
                    at k <= K_FIT on TRAIN, per space.  + potential-width LOS dispersion (redshift space): sigma_i = A sqrt((D_i - D0)_+), D the
                    potential-well depth of the forward's own matter (Gaussian R 7.8 Mpc/h), frozen draws; (A, D0) by a grid on TRAIN (max r at k <= 0.4).
  theirs          : matter CIC mesh from the same particles (real: x, redshift: s) -> lambda; (alpha, delta_th, K) by maximising THEIR Poisson
                    likelihood of the CIC galaxy counts on TRAIN, per space; also their fiducial (0.7, 1.2, 3.0). Nbar fixes the total count.
Scored on TEST: T(k, mu) = sqrt(P_model / P_target) and r(k, mu), 3 mu bins; fields of overdensity. -> figures/abacus_deposition_{fields,tr}_<TEST>_<TARGET>.png,
results/abacus_deposition_compare_<TEST>_<TARGET>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as onp

TRAIN, TEST = sys.argv[1], sys.argv[2]; TARGET = sys.argv[3] if len(sys.argv) > 3 else "sat"; sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abacus_tracer_validation as AV                  # noqa: E402
import abacus_evolved_ops as AEO                       # noqa: E402
import heft_operators as hops                          # noqa: E402
import jax.numpy as jnp                                # noqa: E402
from scipy.optimize import minimize                    # noqa: E402
from hyppm.paint import deposit_plain                  # noqa: E402
from hyppm.inference.heft_rsd_forward import build_q_grid   # noqa: E402

RES, BOX, DX = AV.RES, AV.BOX, AV.DX; ROOT = Path(__file__).resolve().parents[1]; K_FIT = 0.4; t0 = time.time(); log = lambda m: print(f"{m}  ({time.time() - t0:.0f}s)", flush=True)
kx, ky, kz = AV.kgrid(); KM = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2) * onp.ones((RES, RES, RES // 2 + 1)); MU = onp.abs(kz) / onp.where(KM > 0, KM, 1.0) * onp.ones_like(KM)
dep = lambda pos, w=None: onp.asarray(deposit_plain(jnp.asarray(pos), jnp.ones((len(pos), 1)) if w is None else jnp.asarray(w).reshape(-1, 1), RES, BOX, worder=AV.WORDER)).astype(onp.float64)
od = lambda f: f / f.mean() - 1.0
FIT = (KM > 0) & (KM <= K_FIT)


def load(ph):
    st = onp.load(AEO.OUT2 / f"ph{ph}_state.npz"); meta = json.loads(str(st["meta"])); q = onp.asarray(build_q_grid(RES, BOX)).reshape(-1, 3)
    x = (q + st["psi_ev"].astype(onp.float64)) % BOX; s = st["s"].astype(onp.float64); del q
    ops = hops.build_operators(st["dL"].astype(onp.float64) * meta["D_z"], BOX, 0.5 * onp.pi / DX); W = {nm: onp.asarray(ops[nm]).reshape(-1) for nm in hops.OPERATOR_NAMES}
    mr, ms = dep(x), dep(s); dm = od(mr); k2 = KM ** 2; phi = onp.fft.irfftn(onp.where(k2 > 0, -onp.fft.rfftn(dm) / onp.where(k2 > 0, k2, 1.0), 0.0) * onp.exp(-0.5 * (KM * 4 * DX) ** 2), s=(RES,) * 3)
    ix = onp.floor(x / DX).astype(int) % RES; depth = -phi[ix[:, 0], ix[:, 1], ix[:, 2]]                      # potential-well depth at each particle (nearest cell)
    M, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph); seed = int(ph) * 7 + len(TARGET)
    sg, info = AV.hod_galaxies(TARGET, M, hx, hv, ps, pn, sp, sv, seed=seed); fac = AV.RSD_FAC; AV.RSD_FAC = 0.0
    xg, _ = AV.hod_galaxies(TARGET, M, hx, hv, ps, pn, sp, sv, seed=seed); AV.RSD_FAC = fac
    Tr, Ts = dep(xg), dep(sg); cached = onp.load(AV.OUT / f"ph{ph}.npz")["T_" + TARGET]
    log(f"[ph{ph}] ABSOLUTE: sigma_8(delta_L) {meta['sigma8']:.4f} (expected {meta['sigma8_expected']:.4f}); evolved matter sigma {dm.std():.3f} skew {((dm - dm.mean()) ** 3).mean() / dm.std() ** 3:+.1f} max {dm.max():.0f}; "
        f"{info['n_gal']} galaxies (f_sat {info['f_sat']:.3f}, {info['n_gal'] / RES ** 3:.4f} per cell); redshift-space target vs cached max |diff| {onp.abs(Ts - cached).max():.2e}; depth range {depth.min():.0f}..{depth.max():.0f}")
    return dict(x=x, s=s, W=W, mr=mr, ms=ms, depth=depth, Tr=Tr, Ts=Ts, ngal=info["n_gal"], xi=onp.random.default_rng(int(ph)).standard_normal(len(x)))


def heft_fields(B, pos):
    return [onp.fft.rfftn(dep(pos, B["W"][nm])) for nm in hops.OPERATOR_NAMES]


def heft_fit(Fo, Ft):                                   # least squares over the fit band: sum_k |T - sum c_i O_i|^2
    A = onp.array([[(a[FIT] * onp.conj(b[FIT])).real.sum() for b in Fo] for a in Fo]); b = onp.array([(a[FIT] * onp.conj(Ft[FIT])).real.sum() for a in Fo]); return onp.linalg.solve(A, b)


def fog_pos(B, A, D0):
    p = B["s"].copy(); p[:, 2] = (p[:, 2] + A * onp.sqrt(onp.clip(B["depth"] - D0, 0, None)) * B["xi"]) % BOX; return p


def eul(m, par, ngal):
    al, dth, K = par; d = od(m); lam = (1 + d) ** al / (1 + onp.exp(-K * (d - dth))); return lam * ngal / lam.sum()


def eul_fit(m, T, ngal, x0=(0.7, 1.2, 3.0)):            # their objective: Poisson log-likelihood of the CIC counts
    def nll(par):
        if par[0] <= 0 or par[2] <= 0:
            return 1e30
        lam = eul(m, par, ngal); return float((lam - T * onp.log(lam + 1e-300)).sum())
    r = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1.0, maxiter=400)); return r.x, r.fun


def eb_fields(m, R):                                    # Eulerian expansion on the matter mesh smoothed with a Gaussian of R Mpc/h: delta, delta^2 - <delta^2>
    d = onp.fft.irfftn(onp.fft.rfftn(od(m)) * onp.exp(-0.5 * (KM * R) ** 2), s=(RES,) * 3); return [onp.fft.rfftn(d), onp.fft.rfftn(d * d - (d * d).mean())]


def rk(Fa, Fb, sel):
    return float((Fa[sel] * onp.conj(Fb[sel])).real.sum() / onp.sqrt((onp.abs(Fa[sel]) ** 2).sum() * (onp.abs(Fb[sel]) ** 2).sum()))


# ------------------------------------------------------------------ TRAIN
B = load(TRAIN); par = {}; Ftr, Fts = onp.fft.rfftn(od(B["Tr"])), onp.fft.rfftn(od(B["Ts"])); nrm_t = B["Tr"].mean()
for sp_, pos, Ft in [("real", B["x"], Ftr), ("rsd", B["s"], Fts)]:
    Fo = [f / nrm_t for f in heft_fields(B, pos)]; par["heft_" + sp_] = heft_fit(Fo, Ft)
    log(f"[train] HEFT {sp_}: c = {onp.round(par['heft_' + sp_], 4)}; r(k <= {K_FIT}) = {rk(sum(c * f for c, f in zip(par['heft_' + sp_], Fo)), Ft, FIT):.4f}")
best = (-1, None)
for A in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
    for D0 in ((0.0,) if A == 0 else (0.0, 50.0, 100.0, 200.0)):
        Fo = [f / nrm_t for f in heft_fields(B, fog_pos(B, A, D0))]; c = heft_fit(Fo, Fts); r_ = rk(sum(ci * f for ci, f in zip(c, Fo)), Fts, FIT); log(f"[train] HEFT + potential width A {A} D0 {D0}: r {r_:.4f}")
        if r_ > best[0]:
            best = (r_, (A, D0, c))
par["fog"] = best[1]; log(f"[train] potential width chosen: A {best[1][0]}, D0 {best[1][1]} (dispersion rms over displaced particles {best[1][0] * onp.sqrt(onp.clip(B['depth'] - best[1][1], 0, None)[B['depth'] > best[1][1]].mean()) if best[1][0] else 0:.2f} Mpc/h, fraction displaced {(B['depth'] > best[1][1]).mean():.3f})")
for sp_, m, T in [("real", B["mr"], B["Tr"]), ("rsd", B["ms"], B["Ts"])]:
    par["eul_" + sp_], f_ = eul_fit(m, T, B["ngal"]); nf = float((eul(m, (0.7, 1.2, 3.0), B["ngal"]) - T * onp.log(eul(m, (0.7, 1.2, 3.0), B["ngal"]) + 1e-300)).sum())
    log(f"[train] Eulerian {sp_}: (alpha, delta_th, K) = {onp.round(par['eul_' + sp_], 3)}; Poisson -lnL {f_:.0f} (their fiducial {nf:.0f})")
# Eulerian b1 + b2 (least squares at k <= K_FIT, smoothing R by a grid on TRAIN); redshift space also with the potential-width dispersion of the MATTER particles
for sp_, m, Ft in [("real", B["mr"], Ftr), ("rsd", B["ms"], Fts)]:
    bb = (-1, None)
    for R_ in (0.0, 2.0, 4.0, 6.0):
        Fo = eb_fields(m, R_); c = heft_fit(Fo, Ft); r_ = rk(sum(ci * f for ci, f in zip(c, Fo)), Ft, FIT); log(f"[train] Eulerian b1 b2 {sp_}: R {R_}: (b1, b2) = {onp.round(c, 4)}, r {r_:.4f}")
        bb = max(bb, (r_, (R_, c)), key=lambda t: t[0])
    par["eb_" + sp_] = bb[1]
Rb = par["eb_rsd"][0]; bb = (-1, None)
for A in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
    for D0 in ((0.0,) if A == 0 else (0.0, 50.0, 100.0, 200.0)):
        Fo = eb_fields(dep(fog_pos(B, A, D0)), Rb); c = heft_fit(Fo, Fts); r_ = rk(sum(ci * f for ci, f in zip(c, Fo)), Fts, FIT); log(f"[train] Eulerian b1 b2 + potential width A {A} D0 {D0}: r {r_:.4f}")
        bb = max(bb, (r_, (A, D0, c)), key=lambda t: t[0])
par["eb_fog"] = bb[1]; log(f"[train] Eulerian b1 b2: real R {par['eb_real'][0]}, rsd R {Rb}; potential width chosen A {bb[1][0]} D0 {bb[1][1]}")
del B

# ------------------------------------------------------------------ TEST
B = load(TEST); nt = B["Tr"].mean(); M_ = {}
M_["real"] = {"Abacus galaxies": od(B["Tr"]), "ours: HEFT deposit": onp.fft.irfftn(sum(c * f / nt for c, f in zip(par["heft_real"], heft_fields(B, B["x"]))), s=(RES,) * 3),
              "theirs: Eulerian (fitted)": od(eul(B["mr"], par["eul_real"], B["ngal"])), "theirs: Eulerian (their fiducial)": od(eul(B["mr"], (0.7, 1.2, 3.0), B["ngal"]))}
A, D0, cf = par["fog"]
M_["rsd"] = {"Abacus galaxies": od(B["Ts"]), "ours: HEFT deposit": onp.fft.irfftn(sum(c * f / nt for c, f in zip(par["heft_rsd"], heft_fields(B, B["s"]))), s=(RES,) * 3),
             "ours: HEFT + potential width": onp.fft.irfftn(sum(c * f / nt for c, f in zip(cf, heft_fields(B, fog_pos(B, A, D0)))), s=(RES,) * 3),
             "theirs: Eulerian (fitted)": od(eul(B["ms"], par["eul_rsd"], B["ngal"])), "theirs: Eulerian (their fiducial)": od(eul(B["ms"], (0.7, 1.2, 3.0), B["ngal"]))}
ebf = lambda m, R_, c: onp.fft.irfftn(sum(ci * f for ci, f in zip(c, eb_fields(m, R_))), s=(RES,) * 3)
M_["real"]["Eulerian b1, b2"] = ebf(B["mr"], *par["eb_real"]); M_["rsd"]["Eulerian b1, b2"] = ebf(B["ms"], *par["eb_rsd"])
M_["rsd"]["Eulerian b1, b2 + potential width"] = ebf(dep(fog_pos(B, par["eb_fog"][0], par["eb_fog"][1])), par["eb_rsd"][0], par["eb_fog"][2])
kb = onp.arange(0.02, 1.02, 0.04); mub = [0, 1 / 3, 2 / 3, 1.0001]; out = dict(train=TRAIN, test=TEST, target=TARGET, k=(0.5 * (kb[1:] + kb[:-1])).tolist(), mu_edges=mub, shot=BOX ** 3 / B["ngal"],
                                                                                 par={k: [onp.asarray(x).tolist() for x in v] if isinstance(v, tuple) else onp.asarray(v).tolist() for k, v in par.items()}, tr={})
kbin = onp.digitize(KM, kb) - 1; mbin = onp.digitize(MU, mub) - 1; nrm = BOX ** 3 / RES ** 6
for sp_ in ("real", "rsd"):
    Ft = onp.fft.rfftn(M_[sp_]["Abacus galaxies"]); out["tr"][sp_] = {}
    for lab, f in M_[sp_].items():
        if lab == "Abacus galaxies":
            continue
        Fm = onp.fft.rfftn(f); T_, R_, Pt = onp.zeros((3, len(kb) - 1)), onp.zeros((3, len(kb) - 1)), onp.zeros((3, len(kb) - 1))
        for j in range(3):
            for i in range(len(kb) - 1):
                q = (kbin == i) & (mbin == j); pm, pt, px = (onp.abs(Fm[q]) ** 2).sum(), (onp.abs(Ft[q]) ** 2).sum(), (Fm[q] * onp.conj(Ft[q])).real.sum(); T_[j, i] = onp.sqrt(pm / pt); R_[j, i] = px / onp.sqrt(pm * pt); Pt[j, i] = pt / q.sum() * nrm
        out["tr"][sp_][lab] = dict(T=T_.tolist(), r=R_.tolist(), Pt=Pt.tolist())
        s_ = lambda a: " ".join(f"{a[:, [2, 4, 7, 12]].mean(0)[i]:.3f}" for i in range(4))
        log(f"[test {sp_}] {lab:34s} mu-averaged at k = 0.12 / 0.20 / 0.32 / 0.52:  T {s_(T_)}   r {s_(R_)}")
(ROOT / "results" / f"abacus_deposition_compare_{TEST}_{TARGET}.json").write_text(json.dumps(out, indent=1))
onp.savez_compressed(AEO.OUT2 / f"deposition_compare_{TEST}_{TARGET}.npz", **{f"{sp_}|{lab}": f[:, :, :].astype(onp.float32) for sp_ in M_ for lab, f in M_[sp_].items()})
log("fields saved")
