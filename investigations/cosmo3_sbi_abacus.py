"""The score-compression SBI applied to the Abacus c000 galaxy boxes (SAMPLING_RESULTS 9.129).
    source cosmo3_sbi_env.sh; SB_RUN=aba128 SB_N=0 python cosmo3_sbi_abacus.py prep       # GPU: the boxes -> $R/cosmo3_sbi_aba128/sim_<ph>.npz + checks
    (then the usual compression:  SB_RUN=aba128 SB_I0=3000 SB_N=3040 SB_RESTART=40 SB_CHECK=0,40,80 python cosmo3_sbi_score.py comp)
    python cosmo3_sbi_abacus.py fit BANK [ITS0]                                             # CPU: posteriors of the boxes from the self-mock bank
prep: each box's 256^3 galaxy field (cosmo3_dm/sbc_data_ph<ph>.npz, mean 1) brought to the 128^3 model grid by heft_res_cycle.py's recipe (exact
Fourier truncation, the 256 CIC window divided out and the 128 one applied), its true whitened phases truncated likewise. Checks at the TRUE
phases and the true theta (= the bank's fiducial): P_data / P_model, the cross-correlation and the residual power against the simulator's white
noise 1 / N_BAR, per k band -- how well the 128^3 simulator the bank was made with describes Abacus at all.
fit: the bank's regressions (fitted on ALL bank simulations) applied to each box's summary, local-linear ABC in the bank; plus where the boxes'
summaries sit in the simulator's distribution at the truth (z-scores from the bank's quadratic mean and residual scatter near the fiducial).
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]; ARGS = sys.argv[2:]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); TAG = os.environ.get("ABA_TAG", "aba128"); OUT = R / f"cosmo3_sbi_{TAG}"; ROOT = Path(__file__).resolve().parents[1]
LO = onp.array([0.115, 2.6, 0.56, 1.0]); HI = onp.array([0.175, 3.5, 0.80, 1.45])
BOXES = sorted(int(f.stem.split("ph")[1]) for f in (R / "cosmo3_dm").glob("sbc_data_ph*.npz")); NH, BOX = 256, 500.0


def trunc(Fh, n, scale):                               # heft_res_cycle.py
    h = n // 2; idx = onp.r_[0:h, NH - h + 1:NH]; out = onp.zeros((n, n, h + 1), complex); dst = onp.r_[0:h, h + 1:n]
    out[onp.ix_(dst, dst, onp.arange(h))] = Fh[onp.ix_(idx, idx, onp.arange(h))]; return out * scale


def cic_window(n):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, BOX / n); k3 = 2 * onp.pi * onp.fft.rfftfreq(n, BOX / n); h = BOX / n / 2; sc = lambda k: onp.sinc(k * h / onp.pi) ** 2
    return sc(k1)[:, None, None] * sc(k1)[None, :, None] * sc(k3)[None, None, :]


if MODE == "prep":
    sys.argv = [sys.argv[0], "none"]
    import jax.numpy as jnp
    import cosmo3_sbi_score as S                       # SB_N=0: nothing runs
    M = S.M; n = M.RES; assert n == 128 and M.BOX == BOX; OUT.mkdir(parents=True, exist_ok=True); p = S.P0; WH, WN = cic_window(NH), cic_window(n); KM = S.KMG; chk = {}
    Sv, vf, tb = S.T3.pack(jnp.asarray(p[:3])); s8 = float(S.T3.jit_s8(jnp.asarray(p[:3]))); ed = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    print(f"[aba] {len(BOXES)} boxes; truth = fiducial p {onp.round(p, 4)}, sigma_8 {s8:.4f}; simulator noise power 1/N_BAR {1 / M.N_BAR:.0f}, per cell sigma {1 / onp.sqrt(M.N_BAR * M.DX ** 3):.3f}")
    for b in BOXES:
        z = onp.load(R / "cosmo3_dm" / f"sbc_data_ph{b}.npz"); d = 1.0 + onp.fft.irfftn(trunc(onp.fft.rfftn(z["data"] - 1.0) / WH, n, (n / NH) ** 3) * WN, s=(n,) * 3)
        if os.environ.get("ABA_ADDNOISE") == "1":           # the re-windowing also windows the data's shot noise; the simulator's noise is WHITE: add the missing
            e = onp.random.default_rng(900000 + b).standard_normal((n,) * 3) / onp.sqrt(M.N_BAR * M.DX ** 3)   # (1 - W128^2) / N_BAR back, as an independent Gaussian field
            d = d + onp.fft.irfftn(onp.fft.rfftn(e) * onp.sqrt(onp.clip(1 - WN ** 2, 0, None)), s=(n,) * 3)
        s = onp.fft.irfftn(trunc(onp.fft.rfftn(z["s"]), n, (n / NH) ** 1.5), s=(n,) * 3)
        G = S.GCH(jnp.asarray(s), Sv, vf, tb); Gf, dd = S.SPF(G, jnp.zeros(M.SHAPE)); m = onp.asarray(-dd + jnp.tensordot(jnp.asarray(p[3:]), Gf, 1))      # forward(truth, TRUE phases), no noise
        Fd, Fm = onp.fft.rfftn(d - d.mean()), onp.fft.rfftn(m - m.mean()); nrm = BOX ** 3 / n ** 6; rows = []
        for a_, b_ in zip(ed[:-1], ed[1:]):
            q = (KM > a_) & (KM <= b_); pd, pm_, px, pr = [float((x[q]).mean() * nrm) for x in (onp.abs(Fd) ** 2, onp.abs(Fm) ** 2, (Fd * onp.conj(Fm)).real, onp.abs(Fd - Fm) ** 2)]
            rows.append([pd / (pm_ + 1 / M.N_BAR), px / onp.sqrt(pd * pm_), pr * M.N_BAR])
        rows = onp.array(rows); chk[b] = rows.tolist()
        onp.savez(OUT / f"sim_{b:05d}.npz", d=d.astype(onp.float32), p=p, pk=S.pk_summary(d), s8=s8); onp.save(OUT / f"strue_{b:05d}.npy", s.astype(onp.float32))
        print(f"[aba] ph{b}: field mean {d.mean():.4f} sigma {d.std():.3f} max {d.max():.1f} (model at true phases sigma {m.std():.3f}; + noise {onp.sqrt(m.var() + 1 / (M.N_BAR * M.DX ** 3)):.3f}); true phases sd {s.std():.4f}; "
              f"P_data/(P_model+N) {onp.round(rows[:, 0], 3)}  r {onp.round(rows[:, 1], 3)}  P_res N_BAR {onp.round(rows[:, 2], 2)}", flush=True)
    A = onp.array([chk[b] for b in BOXES]); print("[aba] k bands", ed, "\n[aba] mean over boxes: P_data/(P_model+N)", onp.round(A[:, :, 0].mean(0), 3), " r", onp.round(A[:, :, 1].mean(0), 3), " residual power x N_BAR", onp.round(A[:, :, 2].mean(0), 2))
    (ROOT / "results" / f"cosmo3_sbi_abacus_prep_{TAG}.json").write_text(json.dumps(dict(edges=ed, boxes=BOXES, check=chk, cols=["P_data/(P_model+N)", "r", "P_res*N_BAR"]), indent=1)); sys.exit(0)

BANK = ARGS[0]; ITS0 = int(ARGS[1]) if len(ARGS) > 1 else 0; sys.argv = sys.argv[:1]
import cosmo3_sbi_score_fit as F                      # noqa: E402
sys.path.insert(0, str(ROOT))
from hyppm.plotting.corner import corner             # noqa: E402

its, P, s8, T, U, pk, _ = F.load(BANK); Y = onp.c_[P, P[:, 0] / P[:, 2] ** 2, s8]; nb = len(P); cols = [4, 5, 2, 3]; NM = ["Omega_m", "sigma_8", "h", "b1"]
# ABA_ONLY=3001: one box (its posterior samples are then saved)
fs = sorted(OUT.glob("t_*.npz")); fs = [f for f in fs if not os.environ.get("ABA_ONLY") or int(f.stem.split("_")[1]) in [int(v) for v in os.environ["ABA_ONLY"].split(",")]]; zs = [onp.load(f) for f in fs]; boxes = [int(f.stem.split("_")[1]) for f in fs]; j = list(zs[0]["its"]).index(its[-1]); p0 = zs[0]["p"][:4]
truth = onp.r_[p0, p0[0] / p0[2] ** 2, float(zs[0]["s8"])]; To = onp.stack([onp.r_[z["t"][j], z["U"][j], z["s2"][j]] for z in zs]); pko = onp.stack([z["pk"] for z in zs])
pkx = lambda q: onp.c_[onp.log(onp.abs(q[:, 0::2])), q[:, 1::2] / q[:, 0::2]]
print(f"{len(boxes)} Abacus boxes, {nb} bank simulations ({BANK}), MAPs of {its[-1] + ITS0} its; truth {onp.round(truth[cols], 4)}")

# (1) is Abacus inside the simulator's distribution at the truth? quadratic mean of each summary number in theta, residual scatter near the fiducial
W = onp.array([0.06, 0.9, 0.24, 0.45]); Zb = (P - p0) / W; r = onp.sqrt((Zb ** 2).sum(1)); o = onp.argsort(r)[:int(0.6 * nb)]; oj = onp.argsort(r)[:int(0.3 * nb)]
qd = lambda Z: onp.stack([onp.ones(len(Z))] + [Z[:, i] for i in range(4)] + [Z[:, i] * Z[:, k] for i in range(4) for k in range(i, 4)], 1)
for lab, Xb, Xo in [("field summary (4 scores, U, mean s^2)", T[:, -1], To), ("log P0 / P2:P0 band powers", pkx(pk), pkx(pko))]:
    beta = onp.linalg.lstsq(qd(Zb[o]), Xb[o], rcond=None)[0]; res = Xb[oj] - qd(Zb[oj]) @ beta; C = onp.cov(res.T); zsc = (Xo - beta[0]) / res.std(0); dl = Xo - beta[0]
    chi = onp.einsum("ij,jk,ik->i", dl, onp.linalg.inv(C), dl); print(f"\n{lab}: Abacus minus the simulator's mean at the truth, in simulator sd (mean over boxes | sd over boxes):")
    print("   " + " ".join(f"{v:+.1f}" for v in zsc.mean(0)) + "\n   " + " ".join(f"{v:4.1f}" for v in zsc.std(0)) + f"\n   chi^2 per box, {Xb.shape[1]} numbers: median {onp.median(chi):.0f}, range {chi.min():.0f}-{chi.max():.0f}")

# (2) posteriors
tpb = F.crossfit(pkx(pk), P, quad=False); A = F.design(onp.r_[pkx(pk), pkx(pko)], False); tpo = (A @ onp.linalg.lstsq(A[:nb], P, rcond=None)[0])[nb:]; out = dict(bank=BANK, truth=truth[cols].tolist(), boxes=boxes); post = {}; post6 = {}
for lab, Xb, Xo, q in [("P0+P2 band powers", pkx(pk), pkx(pko), False), ("field summary", T[:, -1], To, True), ("field + band powers", onp.c_[T[:, -1], tpb], onp.c_[To, tpo], True)]:
    A = F.design(onp.r_[Xb, Xo], q); tho = (A @ onp.linalg.lstsq(A[:nb], P, rcond=None)[0])[nb:]; Thb = F.crossfit(Xb, P, quad=q); res = Thb - P; Ci = onp.linalg.inv(onp.cov(res.T)); k = max(40, int(0.15 * nb)); M_, S_, post[lab] = [], [], []
    dmin = []
    for i in range(len(boxes)):
        dl = Thb - tho[i]; r2 = onp.einsum("ij,jk,ik->i", dl, Ci, dl); oo = onp.argsort(r2)[:k]; w = 1 - r2[oo] / r2[oo[-1]]; Aa = onp.c_[onp.ones(k), dl[oo]]
        beta = onp.linalg.lstsq(Aa * onp.sqrt(w)[:, None], Y[oo] * onp.sqrt(w)[:, None], rcond=None)[0]; adj = Y[oo] - dl[oo] @ beta[1:]; ws = w / w.sum(); m = ws @ adj; M_.append(m[cols]); S_.append(onp.sqrt(ws @ (adj - m) ** 2)[cols]); post[lab].append((adj[:, cols], ws)); post6.setdefault(lab, []).append(adj); dmin.append(r2[oo[0]])
    M_, S_ = onp.array(M_), onp.array(S_); pl = (M_ - truth[cols]) / S_; out[lab] = dict(mean=M_.tolist(), sd=S_.tolist(), pull=pl.tolist(), theta_hat=tho.tolist())
    print(f"\n{lab}: {len(boxes)} boxes ({' '.join(NM)})\n   mean of the box means " + " ".join(f"{v:.4f}" for v in M_.mean(0)) + "   median sd " + " ".join(f"{v:.4f}" for v in onp.median(S_, 0)) +
          "\n   pull mean " + " ".join(f"{v:+.2f}" for v in pl.mean(0)) + "   pull sd " + " ".join(f"{v:.2f}" for v in pl.std(0)) + "   (mean pull x sqrt(n) = " + " ".join(f"{v:+.1f}" for v in pl.mean(0) * onp.sqrt(len(boxes))) + f" sigma of a common offset)\n   theta_hat outside the prior box: {int(((tho < LO) | (tho > HI)).any(1).sum())} boxes; nearest-neighbour distance^2 median {onp.median(dmin):.2f}")
(ROOT / "results" / f"cosmo3_sbi_abacus_fit_{TAG}.json").write_text(json.dumps(out, indent=1))
if len(boxes) <= 4:                                    # few observations: keep the posterior samples (all 6 columns of Y via the 4 plotted ones) for later comparisons
    onp.savez(OUT / f"posterior_{BANK.replace('+', '_').replace('@', '_')}.npz", **{f"{lab}|{b}|{q}": v for lab in post for b, (a_, w_) in zip(boxes, post[lab]) for q, v in (("samples", a_), ("w", w_))}, **{f"{lab}|{b}|samples6": v for lab in post6 for b, v in zip(boxes, post6[lab])}, cols=onp.array(cols), truth=truth[cols], truth6=truth)
bx = 3001 if 3001 in boxes else boxes[0]; i = boxes.index(bx); rng = onp.random.default_rng(0); S = {}
for lab in post:
    a, w = post[lab][i]; S[lab + " (SBI, unknown phases)"] = a[rng.choice(len(w), 6000, p=w)]; m = w @ a; s = onp.sqrt(w @ (a - m) ** 2); print(f"ph{bx} {lab:22s} " + " ".join(f"{x:.4f}+-{y:.4f} ({(x - t) / y:+.1f})" for x, y, t in zip(m, s, truth[cols])))
fig, _ = corner(S, names=[r"$\Omega_m$", r"$\sigma_8$", r"$h$", r"$b_1$"], truth=list(truth[cols]), title=f"Abacus ph{bx} ({TAG}) through the self-mock SBI bank (128$^3$, 500 Mpc/$h$, $k\\leq0.3$)\n{nb} simulations; $b_1$ 'truth' = the calibrated value")
f = ROOT / "figures" / f"cosmo3_sbi_abacus_{TAG}_ph{bx}.png"; fig.savefig(f, dpi=170); print("->", f)
