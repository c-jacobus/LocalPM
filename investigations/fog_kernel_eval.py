"""SAMPLING_RESULTS 9.51 step 1: pick the sampled conditional FoG kernel on fit boxes by P0, P2 at k <= 0.3 at the true ICs (phases cancel), score on held-out boxes against the mixture (sampled and convolved).
    python fog_kernel_eval.py select                -> LISTS/best.txt (top kernels)
    python fog_kernel_eval.py score KEY [KEY ...]   -> results/fog_kernel_eval.json"""
import json, sys
from pathlib import Path
import numpy as onp
MODE = sys.argv[1]; R = Path("/pscratch/sd/c/cjacobus/hyppm_runs"); MD = R / "abacus_trueic_modes"; SC = R / "abacus_fog_scan"; LI = R / "abacus_fog_scan_lists"; D = R / "cosmo3_pk_sat_fog"; RES = Path("/global/u1/c/cjacobus/LocalPM/results")
rd = lambda f: [l.strip() for l in open(LI / f) if l.strip()]; FIT, TST = rd("ph_fit30.txt"), rd("ph_tst.txt"); KS = {l.split()[0]: l.split()[1:] for l in rd("kernels.txt")}
meta = onp.load(MD / "meta.npz"); k, kz, w = meta["k"], meta["kz"], meta["w"]; mu = kz / k; L2 = 0.5 * (3 * mu ** 2 - 1); V = 500.0 ** 3; nb = 15; kf = 2 * onp.pi / 500; ed = kf * (0.5 + 2 * onp.arange(nb + 1)); ib = onp.digitize(k, ed) - 1; ok = (ib >= 0) & (ib < nb); cnt = onp.bincount(ib[ok], w[ok], nb); b1 = lambda f: onp.bincount(ib[ok], (w * f)[ok], nb) / cnt; kc = 0.5 * (ed[1:] + ed[:-1]); s2 = k <= 0.2; use3 = kc <= 0.3
Kf = lambda fs, sg: (1 - fs) + fs * onp.exp(-0.5 * (kz * sg) ** 2)
BASE = {p: dict(onp.load(MD / f"ph{p}.npz")) for p in FIT + (TST if MODE == "score" else [])}


def chan(p, key):
    if key.startswith("conv:"):
        f_, s_ = key[5:].split(","); return BASE[p]["O"] * Kf(float(f_), float(s_))
    return onp.load(SC / f"ph{p}_k{key}.npz")["O"]


def self_term(key, x, boxes):
    """P_eta(k): the sampling's self-pair power, sum w_i^2 (1 - K_i^2) / V, from |g_1 - g_2|^2 / 2 of two displacement draws (0 for a convolved kernel). It sits in the sampled model's own power, so the noise channel must NOT carry it too."""
    if key.startswith("conv:"):
        return onp.zeros(nb), onp.zeros(nb)
    a0, a2 = [], []
    for p in boxes:
        mm = BASE[p]["m"]; G1 = chan(p, key); G2 = onp.load(SC / f"ph{p}_k{key}_d1.npz")["O"]; f1 = G1[0] + x @ (G1[1:] - (mm[1:] / mm[0])[:, None] * G1[0]); f2 = G2[0] + x @ (G2[1:] - (mm[1:] / mm[0])[:, None] * G2[0]); e = abs(f1 - f2) ** 2 / 2
        a0.append(b1(e) * V); a2.append(5 * b1(e * L2) * V)
    return onp.mean(a0, 0), onp.mean(a2, 0)


def fit(key, boxes):
    A = onp.zeros((4, 4)); b = onp.zeros(4); ws = w[s2]; Pe = []; St = []
    Gs = {p: chan(p, key) for p in boxes}
    for p in boxes:
        z = BASE[p]; G = Gs[p][:, s2]; mm = z["m"]; H = G[1:] - (mm[1:] / mm[0])[:, None] * G[0]; r = z["T"][s2] - G[0]; A += ((H * ws) @ H.conj().T).real; b += ((H * ws) @ r.conj()).real
        if not key.startswith("conv:"):                # errors in the variables: the displacement noise of the regressors (12% of the Laplacian channel's power) attenuates x; subtract its covariance, from two draws
            G2 = onp.load(SC / f"ph{p}_k{key}_d1.npz")["O"][:, s2]; H2 = G2[1:] - (mm[1:] / mm[0])[:, None] * G2[0]; dH = H - H2; A -= 0.5 * ((dH * ws) @ dH.conj().T).real
            dt = G[0] - G2[0]; b += 0.5 * ((dH * ws) @ dt.conj()).real           # r carries -eta_0, correlated with the regressors' noise: remove that too
    x = onp.linalg.solve(A, b)
    for p in boxes:
        z = BASE[p]; mm = z["m"]; g = Gs[p][0] + x @ (Gs[p][1:] - (mm[1:] / mm[0])[:, None] * Gs[p][0]); d = z["T"]; e = d - g; Pe.append(b1(abs(e) ** 2) * V)
        St.append(dict(d0=b1(abs(d) ** 2) * V, m0=b1(abs(g) ** 2) * V, d2=5 * b1(abs(d) ** 2 * L2) * V, m2=5 * b1(abs(g) ** 2 * L2) * V, e2=5 * b1(abs(e) ** 2 * L2) * V))
    Pe = onp.mean(Pe, 0) - self_term(key, x, boxes)[0]; d0 = onp.array([(s["d0"] - s["m0"] - Pe) / s["d0"] for s in St]); d2 = onp.array([(s["d2"] - s["m2"]) / s["d0"] for s in St]); return x, Pe, d0, d2


if MODE == "select":
    rows = []
    for key in KS:
        x, Pe, d0, d2 = fit(key, FIT); m0, m2 = d0.mean(0), d2.mean(0); rows.append((float((m0[use3] ** 2).sum() + (m2[use3] ** 2).sum()), key, float((m2[use3] ** 2).sum()), float((m0[use3] ** 2).sum()), x))
    x, Pe, d0, d2 = fit("conv:0.28,7.5", FIT); m0, m2 = d0.mean(0), d2.mean(0); ref = (float((m0[use3] ** 2).sum() + (m2[use3] ** 2).sum()), float((m2[use3] ** 2).sum()), float((m0[use3] ** 2).sum()))
    rows.sort(key=lambda r: r[0]); print(f"objective x 1e4 (P0^2 + P2^2 residual, k <= 0.3), reference CONVOLVED mixture (0.28, 7.5): {1e4 * ref[0]:.2f} (P2 {1e4 * ref[1]:.2f}, P0 {1e4 * ref[2]:.2f})")
    for r in rows[:12]:
        print(f"  {r[1]:14s} {1e4 * r[0]:7.2f} (P2 {1e4 * r[2]:6.2f}, P0 {1e4 * r[3]:6.2f}); x {onp.round(r[4], 3)}")
    print("sampled mixture:", [f"{1e4 * r[0]:.2f}" for r in rows if r[1].startswith("mix")]); (LI / "best.txt").write_text("\n".join(r[1] for r in rows[:3]) + "\n")
else:
    # the response of the posterior
    LO = onp.array([0.15, onp.log(0.68), 0.55]); HI = onp.array([0.50, onp.log(0.95), 0.85]); E = onp.load(D / "emu.npz"); bX, bm = E["bX"], E["bm"]; sh = tuple(E["sh"]); DEG = int(E["deg"]); Z = onp.load(D / "data.npz")
    def feat(phi):
        z = 2 * (onp.atleast_2d(phi) - LO) / (HI - LO) - 1; t = [onp.ones(len(z))]
        for a in range(DEG + 1):
            for b in range(DEG + 1 - a):
                for c in range(DEG + 1 - a - b):
                    if a + b + c > 0:
                        t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
        return onp.stack(t, -1)
    ctil = lambda mm, x, a: onp.concatenate([(1.0 - (mm[..., 1:5] / mm[..., :1]) @ x)[..., None], onp.broadcast_to(x, mm.shape[:-1] + (4,)), onp.full(mm.shape[:-1] + (1,), a)], -1)
    Zs = [onp.load(f) for f in sorted(D.glob("w*_b*.npz"))]; phi = onp.concatenate([q["phi"] for q in Zs]); X = onp.concatenate([q["X"] for q in Zs]); m = onp.concatenate([q["m"] for q in Zs]); near = (abs(phi[:, 0] - .325) < .075) & (abs(phi[:, 1] - onp.log(.81)) < .07) & (abs(phi[:, 2] - .7) < .09); Xn, mn = X[near][:3000], m[near][:3000]; Xne = (feat(phi[near][:3000]) @ bX).reshape((len(Xn),) + sh); p0 = onp.r_[.31522, onp.log(.8079), .6736, Z["x0"], 1.0]; hh = onp.array([.002, .003, .003, .005, .005, .005, .05, .01])
    def resp(kcut):
        u = kc <= kcut; KK = onp.r_[u, u]
        def my(p):
            F = feat(p[:3])[0]; c_ = ctil(F @ bm, p[3:7], p[7]); P = onp.einsum("lbij,i,j->lb", (F @ bX).reshape(sh), c_, c_); return onp.concatenate([onp.log(P[0]), P[1]])[KK]
        J = onp.stack([(my(p0 + onp.eye(8)[i] * hh[i]) - my(p0 - onp.eye(8)[i] * hh[i])) / (2 * hh[i]) for i in range(8)], -1); c_ = ctil(mn, p0[3:7], 1.0); P = onp.einsum("rlbij,ri,rj->rlb", Xn, c_, c_); Pm = onp.einsum("rlbij,ri,rj->rlb", Xne, c_, c_); W = onp.concatenate([onp.log(P[:, 0]) - onp.log(Pm[:, 0]), P[:, 1] - Pm[:, 1]], -1)[:, KK]; Ci = onp.linalg.inv(onp.cov(W, rowvar=False))
        Si = onp.diag(onp.r_[0, 0, 0, 1 / onp.array([.2, .1, .1, .5]) ** 2, 1 / .15 ** 2]); Fm = 216 * J.T @ Ci @ J + Si; return onp.linalg.solve(Fm, 216 * J.T @ Ci), onp.sqrt(onp.diag(onp.linalg.inv(Fm)))
    GR = {q: resp(q) for q in (0.2, 0.3)}; OUT = {}
    print("k bands of 3 bins:", onp.round([kc[i:i + 3].mean() for i in range(0, 15, 3)], 3)); mb = onp.minimum((abs(mu) * 5).astype(int), 4); BANDS = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4)]
    for key in sys.argv[2:]:
        x, Pe, _, _ = fit(key, FIT); nT = len(TST); St = []; Ta = onp.zeros((3, 5, 2))
        for p in TST:
            z = BASE[p]; G = chan(p, key); mm = z["m"]; g = G[0] + x @ (G[1:] - (mm[1:] / mm[0])[:, None] * G[0]); d = z["T"]; St.append(dict(d0=b1(abs(d) ** 2) * V, m0=b1(abs(g) ** 2) * V, d2=5 * b1(abs(d) ** 2 * L2) * V, m2=5 * b1(abs(g) ** 2 * L2) * V, r=b1((g * d.conj()).real) * V / onp.sqrt(b1(abs(g) ** 2) * b1(abs(d) ** 2)) / V))
            for i, (a, b) in enumerate(BANDS):
                s_ = (k > a) & (k <= b)
                for j in range(5):
                    q = s_ & (mb == j); Ta[i, j, 0] += (w[q] * (g[q] * d[q].conj()).real).sum(); Ta[i, j, 1] += (w[q] * abs(g[q]) ** 2).sum()
        D0 = onp.array([(s["d0"] - s["m0"] - Pe) / s["d0"] for s in St]); D2 = onp.array([s["d2"] - s["m2"] for s in St]); d0m = onp.mean([s["d0"] for s in St], 0); bd = lambda v: onp.round(100 * onp.array([v[i:i + 3].mean() for i in range(0, 15, 3)]), 2)
        Pet0, Pet2 = self_term(key, x, FIT); print(f"\n== {key}: self term P_eta / P_shot at k bands {onp.round(onp.array([Pet0[i:i + 3].mean() for i in range(0, 15, 3)]) * onp.mean([BASE[p]['n'] for p in TST]) / V, 4)}, its l = 2 {onp.round(onp.array([Pet2[i:i + 3].mean() for i in range(0, 15, 3)]) * onp.mean([BASE[p]['n'] for p in TST]) / V, 4)}")
        print(f"   x {onp.round(x, 3)}, P_noise/P_shot k 0.2 {Pe[7] * onp.mean([BASE[p]['n'] for p in TST]) / V:.3f}"); print("  P0 data/(model+P_e)-1 %", bd(D0.mean(0)), " err", bd(D0.std(0) / nT ** .5)); print("  P2 (data-model)/P0 %   ", bd((D2 / d0m).mean(0)), " err", bd((D2 / d0m).std(0) / nT ** .5)); print("  r per band             ", onp.round([onp.mean([s['r'] for s in St], 0)[i:i + 3].mean() for i in range(0, 15, 3)], 4))
        for i, b_ in enumerate(BANDS):
            print(f"  T(mu) k {b_[0]}-{b_[1]}: {onp.round(Ta[i, :, 0] / Ta[i, :, 1], 3)}")
        rec = dict(x=x.tolist(), Pe=Pe.tolist(), d0=D0.mean(0).tolist(), d2=(D2 / d0m).mean(0).tolist())
        for q, (G_, sg) in GR.items():
            u = kc <= q; dv = onp.concatenate([D0[:, u], D2[:, u]], 1); sf = dv @ G_.T; mn_ = sf.mean(0); er = sf.std(0) / nT ** .5; print(f"  k_max {q}: predicted shift Om {mn_[0]:+.4f}+-{er[0]:.4f}, ln s8 {mn_[1]:+.4f}+-{er[1]:.4f}, h {mn_[2]:+.4f}+-{er[2]:.4f}"); rec[f"shift_k{q}"] = mn_[:3].tolist(); rec[f"err_k{q}"] = er[:3].tolist()
        OUT[key] = rec
    (RES / "fog_kernel_eval.json").write_text(json.dumps(OUT, indent=1, default=float))
