"""REALISTIC_HALO_MODEL 7.57: Potential Gradient Descent (Dai, Feng & Seljak 2018, arXiv:1804.00671) applied POST HOC to our evolved
state against Abacus's own particles, real space. Each particle is displaced once, at the output epoch, by

    S = -alpha grad [ O_l O_s phi ],    grad^2 phi = delta (our own CIC deposit),   O_l = exp(-k_l^2 / k^2),   O_s = exp(-k^4 / k_s^4)

(the paper's PM form, eq. 6; here alpha multiplies grad phi in Mpc/h under DISCO-DJ's normalisation grad^2 phi = delta, so the paper's
alpha_PM = alpha / (1.5 Omega_m); the sign moves particles DOWN the band-passed potential, into wells). Nothing else changes: no
velocity update ("infinite viscosity"), one potential solve, one gradient, one gather. Per shell to k = 1.5 against the Abacus 3%
subsample: r(k) and the shot-subtracted power ratio, for a grid of (k_l, k_s, alpha), alpha = 0 being the untouched forward
(= abacus_matter_trust's "real" row). Periodic FFTs are used here because this is a periodic test box; the production form of the
band-passed potential is a reweighted short-range Gaussian sum on the convf operator (no FFT).

    AV_RES=256|512 python abacus_pgd_test.py matter PH      -> results/abacus_pgd_matter_ph{PH}{RTAG}.json
Env: PG_KL ("0.2,0.35,0.5,0.8" h/Mpc), PG_KS ("1.0,1.6,3.0"), PG_ALPHA ("0.02,0.05,0.1,0.2,0.4,0.8"), PG_SUB (use every n-th Abacus
subsample particle for the reference deposit; 1 = all).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV          # noqa: E402
import abacus_evolved_ops as AEO               # noqa: E402
import abacus_fog_mass as FM                   # noqa: E402
import abacus_fog_oos as FO                    # noqa: E402
import abacus_matter_trust as MT               # noqa: E402

RES, BOX, DX, RTAG = AV.RES, AV.BOX, AV.DX, AV.RTAG
ROOT = FM.ROOT
KLS = [float(v) for v in os.environ.get("PG_KL", "0.2,0.35,0.5,0.8").split(",") if v]
KSS = [float(v) for v in os.environ.get("PG_KS", "1.0,1.6,3.0").split(",") if v]
ALPHAS = [float(v) for v in os.environ.get("PG_ALPHA", "0.02,0.05,0.1,0.2,0.4,0.8").split(",") if v]
SUB = int(os.environ.get("PG_SUB", 1))
log = AV.log


def matter(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    pos, _, _ = MT.subsample(ph)
    pos = pos[::SUB]
    n_sub = len(pos)
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    N = st["psi_ev"].shape[0]
    m2 = MT.Modes2()
    sel_idx = jnp.asarray(onp.nonzero(m2.sel.reshape(-1))[0])
    dep = lambda p: deposit_plain(p, jnp.ones((p.shape[0], 1)), RES, BOX, worder=AV.WORDER)
    fk = lambda d: jnp.fft.rfftn(d).reshape(-1)[sel_idx] / RES ** 3
    # Abacus, real space (the target)
    dA = dep(jnp.asarray(pos, jnp.float64))
    fA = onp.asarray(fk(dA / dA.mean() - 1.0))
    del dA
    # our particles and our own potential
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX
    del q
    dF = dep(xF)
    kx, ky, kz = AV.kgrid()
    kx, ky, kz = (jnp.asarray(v) for v in (kx, ky, kz))
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    dk = jnp.fft.rfftn(dF / dF.mean() - 1.0)
    phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0)
    del dF, dk
    log(f"[ph{ph}] RES {RES} (dx {DX:.3f}): {N} particles, Abacus subsample {n_sub} (every {SUB}); potential ready  ({time.time() - t0:.0f}s)")
    e = MT.EDGES2
    out = dict(ph=ph, res=RES, dx=DX, edges=e.tolist(), k_l=KLS, k_s=KSS, alphas=ALPHAS, results={})
    log("   shells      " + " ".join(f"{a:g}-{b_:g}" for a, b_ in zip(e[:-1], e[1:])))

    def score(x, key):
        sh = MT.shells_of(fA, onp.asarray(fk(dep(x))) * (RES ** 3 / N), m2, m2.L2)   # counts -> 1 + delta: the mean drops out at k > 0
        shot_a, shot_b = sh["ctsc"] / n_sub, sh["ctsc"] / N
        r = sh["X"] / onp.sqrt(sh["Pa"] * sh["Pb"])
        ratio = (sh["Pb"] - shot_b) / (sh["Pa"] - shot_a)
        out["results"][key] = dict(r=r.tolist(), P_ratio=ratio.tolist())
        log(f"   {key:28s}: r    " + " ".join(f"{v:.3f}" for v in r))
        log(f"   {'':28s}  P/PA " + " ".join(f"{v:.3f}" for v in ratio))

    score(xF, "alpha 0")
    for kl in KLS:
        for ks in KSS:
            band = jnp.where(k2 > 0, jnp.exp(-kl ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / ks ** 4)
            Bk = phi_k * band
            G = jnp.stack([onp.asarray(FO.gather_gpu(jnp.fft.irfftn(1j * kj * Bk, s=(RES,) * 3), xF, jnp)) for kj in (kx, ky, kz)], 1)
            g_rms = float(jnp.sqrt((G ** 2).sum(1).mean()))
            log(f"[ph{ph}] k_l {kl:g} k_s {ks:g}: |grad(O phi)| rms {g_rms:.3f} Mpc/h per unit alpha  ({time.time() - t0:.0f}s)")
            for a_ in ALPHAS:
                score((xF - a_ * G) % BOX, f"kl{kl:g}_ks{ks:g}_a{a_:g}")
            del G
            (ROOT / "results" / f"abacus_pgd_matter_ph{ph}{RTAG}.json").write_text(json.dumps(out, indent=1))
    log(f"-> results/abacus_pgd_matter_ph{ph}{RTAG}.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "matter":
    matter(sys.argv[2])


def figs():
    """figures/abacus_pgd_test.png: the power ratio and 1 - r vs k against Abacus's particles, real space, z = 0.2: the untouched 1x
    forward, the PGD displacement that flattens its power (k_l 0.35, k_s 1.6, alpha 0.1) and the one that holds it within 2% to
    k = 1.2 (k_l 0.35, k_s 3, alpha 0.05), the untouched 2x mesh (abacus_matter_trust, 9 boxes) and, when measured, its best PGD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FM._style(plt)
    mt = json.loads((ROOT / "results" / "abacus_matter_trust.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    kc_of = lambda e: onp.sqrt(onp.array(e)[:-1] * onp.array(e)[1:])
    series = []
    d1 = json.loads((ROOT / "results" / "abacus_pgd_matter_ph3001.json").read_text())
    series += [(d1, "alpha 0", "1x (dx 1.95), untouched", FM.C_HEFT, ":"),
               (d1, "kl0.35_ks1.6_a0.1", "1x + PGD, k_l 0.35, k_s 1.6, alpha 0.1 (power flat to k 0.8)", FM.C_E, "-"),
               (d1, "kl0.35_ks3_a0.05", "1x + PGD, k_l 0.35, k_s 3, alpha 0.05 (within 2% to k 1.2)", FM.C_EVR, "-")]
    f2 = ROOT / "results" / "abacus_pgd_matter_ph3001_r512.json"
    if f2.exists():
        d2 = json.loads(f2.read_text())
        series.append((d2, "alpha 0", "2x (dx 0.98), untouched", FM.C_L, ":"))
        best = min((k for k in d2["results"] if k != "alpha 0"),
                   key=lambda k: float(onp.abs(onp.log(onp.array(d2["results"][k]["P_ratio"])[6:10])).sum()))
        series.append((d2, best, f"2x + PGD, {best.replace('kl', 'k_l ').replace('_ks', ', k_s ').replace('_a', ', alpha ')}", FM.C_L, "-"))
    for d, key, lab, col, ls in series:
        kc = kc_of(d["edges"]); v = d["results"][key]
        ax[0].semilogx(kc, v["P_ratio"], ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
        ax[1].loglog(kc, 1 - onp.array(v["r"]), ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
    for res_, col in (("256", FM.C_HEFT), ("512", FM.C_L)):
        rs = mt[res_]["real"]
        ax[0].semilogx(kc_of(mt[res_]["edges"]), rs["P_ratio"], "--", lw=1.2, color=col, alpha=0.6,
                       label=f"{'1x' if res_ == '256' else '2x'} untouched, 9 boxes pooled")
    for a in ax:
        a.axvline(0.5, color=FM.GRID, lw=1, ls="--")
        a.grid(True, color=FM.GRID, lw=0.5)
        a.set_xlabel("k [h/Mpc]")
        a.set_xlim(0.09, 1.6)
    ax[0].axhline(1, color="#c3c2b7", lw=1)
    ax[0].set_ylabel("P_ours / P_Abacus (real space, shot-subtracted)")
    ax[0].set_ylim(0.5, 1.35)
    ax[1].set_ylabel("1 - r(k)")
    ax[1].set_ylim(3e-4, 0.4)
    ax[0].legend(fontsize=7.2, loc="lower left")
    fig.suptitle("Potential Gradient Descent (Dai, Feng & Seljak 2018) applied once to our evolved particles, ph3001, z = 0.2: "
                 "it restores the power and never the phases", fontsize=10)
    fig.tight_layout()
    out = FM.FIG / "abacus_pgd_test.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "figs":
    figs()


# ----------------------------------------------------------------------------------------------------------------------------------
# rsd: PGD on the positions, and the velocities from the same band-passed potential -- coherent (the displacement's own rate) or
# virialised (the dispersion its well depth implies) -- against Abacus in real AND redshift space.
#     AV_RES=256 python abacus_pgd_test.py rsd PH      -> results/abacus_pgd_rsd_ph{PH}{RTAG}.json
# Env: PG_SET ("0.35,1.6,0.1" = k_l, k_s, alpha of the PGD displacement), PG_NU ("0.5,1" coherent: D_extra = nu S_z), PG_AV
# ("0.6,0.8,1,1.2" virial alpha on the PGD band-pass), PG_R (8, the 7.56 Gaussian well-depth scale, Mpc/h), PG_NB (24 sigma bins).
NB_K = int(os.environ.get("PG_NB", 24))


def rsd(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    KL, KS, AL = [float(v) for v in os.environ.get("PG_SET", "0.35,1.6,0.1").split(",")]
    NUS = [float(v) for v in os.environ.get("PG_NU", "0.5,1").split(",") if v]
    AVS = [float(v) for v in os.environ.get("PG_AV", "0.6,0.8,1,1.2").split(",") if v]
    RW = float(os.environ.get("PG_R", 8.0))
    pos, vel, _ = MT.subsample(ph)
    n_sub = len(pos)
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    N = st["psi_ev"].shape[0]
    m2 = MT.Modes2()
    sel_idx = jnp.asarray(onp.nonzero(m2.sel.reshape(-1))[0])
    kzs = jnp.asarray(m2.kz)
    dep = lambda p: deposit_plain(p, jnp.ones((p.shape[0], 1)), RES, BOX, worder=AV.WORDER)
    fk = lambda d: jnp.fft.rfftn(d).reshape(-1)[sel_idx] / RES ** 3
    xA = jnp.asarray(pos, jnp.float64)
    dA = dep(xA); fA_real = onp.asarray(fk(dA / dA.mean() - 1.0)); del dA
    sA = xA.at[:, 2].set((xA[:, 2] + jnp.asarray(vel[:, 2], jnp.float64) * AV.RSD_FAC) % BOX); del xA
    dA = dep(sA); fA_rsd = onp.asarray(fk(dA / dA.mean() - 1.0)); del dA, sA, pos, vel
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX; del q
    sF = jnp.asarray(st["s"], jnp.float64)
    dF = dep(xF)
    kx, ky, kz = (jnp.asarray(v) for v in AV.kgrid())
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    dk = jnp.fft.rfftn(dF / dF.mean() - 1.0)
    phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0); del dF, dk
    band = jnp.where(k2 > 0, jnp.exp(-KL ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / KS ** 4)
    psi_k = phi_k * band
    G = jnp.stack([FO.gather_gpu(jnp.fft.irfftn(1j * kj * psi_k, s=(RES,) * 3), xF, jnp) for kj in (kx, ky, kz)], 1)
    S = -AL * G; del G
    xP = (xF + S) % BOX; sP = (sF + S) % BOX
    psi_x = jnp.fft.irfftn(psi_k, s=(RES,) * 3)
    depth_psi_P = onp.maximum(-onp.asarray(FO.gather_gpu(psi_x, xP, jnp)), 0.0)        # the PGD band-pass well depth at the displaced position
    depth_psi_F = onp.maximum(-onp.asarray(FO.gather_gpu(psi_x, xF, jnp)), 0.0); del psi_x
    phiR_minus_phi = jnp.fft.irfftn(phi_k * jnp.exp(-0.5 * k2 * RW ** 2), s=(RES,) * 3) - jnp.fft.irfftn(phi_k, s=(RES,) * 3)
    depth_R_P = onp.maximum(onp.asarray(FO.gather_gpu(phiR_minus_phi, xP, jnp)), 0.0)    # the 7.56 well depth (Phi_R - Phi), R = RW
    depth_R_F = onp.maximum(onp.asarray(FO.gather_gpu(phiR_minus_phi, xF, jnp)), 0.0); del phiR_minus_phi
    S_rms = float(jnp.sqrt((S ** 2).sum(1).mean()))
    log(f"[ph{ph}] RES {RES}: PGD k_l {KL:g} k_s {KS:g} alpha {AL:g}: |S| rms {S_rms:.2f} Mpc/h; well depth at x+S: PGD band median "
        f"{onp.median(depth_psi_P[depth_psi_P > 0]):.2f}, 7.56 (R {RW:g}) median {onp.median(depth_R_P[depth_R_P > 0]):.2f} (Mpc/h)^2; "
        f"in a well {float((depth_psi_P > 0).mean()):.2f} / {float((depth_R_P > 0).mean()):.2f}  ({time.time() - t0:.0f}s)")
    e = MT.EDGES2
    out = dict(ph=ph, res=RES, dx=DX, edges=e.tolist(), pgd=dict(k_l=KL, k_s=KS, alpha=AL, S_rms=S_rms), R=RW, results={})
    log("   shells      " + " ".join(f"{a:g}-{b_:g}" for a, b_ in zip(e[:-1], e[1:])))

    def shells(fB, space):
        fA = fA_real if space == "real" else fA_rsd
        sh = MT.shells_of(fA, fB, m2, m2.L2)
        shot_a, shot_b = sh["ctsc"] / n_sub, sh["ctsc"] / N
        r = sh["X"] / onp.sqrt(sh["Pa"] * sh["Pb"]); ratio = (sh["Pb"] - shot_b) / (sh["Pa"] - shot_a)
        d = dict(r=r.tolist(), P_ratio=ratio.tolist())
        if space == "rsd":
            d["dP2_over_P0"] = (5 * sh["Pb2"] / (sh["Pb"] - shot_b) - 5 * sh["Pa2"] / (sh["Pa"] - shot_a)).tolist()
        return d

    def score(key, space, fB):
        out["results"].setdefault(key, {})[space] = d = shells(fB, space)
        log(f"   {key:34s} {space:4s}: r    " + " ".join(f"{v:.3f}" for v in d["r"]))
        log(f"   {'':34s}       P/PA " + " ".join(f"{v:.3f}" for v in d["P_ratio"]))
        if space == "rsd":
            log(f"   {'':34s}       dP2  " + " ".join(f"{v:+.3f}" for v in d["dP2_over_P0"]))

    plain = lambda x: onp.asarray(fk(dep(x))) * (RES ** 3 / N)

    def kicked(spos, s_i, alphas):
        """Expectation of a per-particle LOS Gaussian smearing of width alpha s_i: NB_K equal-count sigma bins (one deposit shape),
        kernel exp(-k_z^2 (alpha sigma_b)^2 / 2) per bin with sigma_b the bin's rms width."""
        order = onp.argsort(s_i, kind="stable"); n_b = -(-N // NB_K)
        acc = onp.zeros((len(alphas), int(m2.sel.sum())), onp.complex128)
        for i in range(NB_K):
            idx = order[i * n_b:(i + 1) * n_b]
            if len(idx) == 0:
                continue
            gb = float(onp.sqrt((s_i[idx] ** 2).mean()))
            Z = onp.asarray(fk(dep(spos[jnp.asarray(idx)])))
            for j, a_ in enumerate(alphas):
                acc[j] += onp.asarray(jnp.exp(-0.5 * (kzs * a_ * gb) ** 2)) * Z
        return acc * (RES ** 3 / N)

    score("baseline", "real", plain(xF)); score("baseline", "rsd", plain(sF))
    score("PGD", "real", plain(xP)); score("PGD", "rsd", plain(sP))
    for nu in NUS:                                                      # coherent: the LOS velocity the displacement's own growth implies
        score(f"PGD + coherent nu {nu:g}", "rsd", plain(sP.at[:, 2].set((sP[:, 2] + nu * S[:, 2]) % BOX)))
    sig = onp.sqrt(depth_psi_P / 3.0)
    for j, a_ in enumerate(AVS):
        pass
    acc = kicked(sP, sig, AVS)
    for j, a_ in enumerate(AVS):
        score(f"PGD + virial(PGD band) alpha {a_:g}", "rsd", acc[j])
    acc = kicked(sP, onp.sqrt(depth_R_P / 3.0), [0.6, 0.8])
    for j, a_ in enumerate([0.6, 0.8]):
        score(f"PGD + virial(R {RW:g}) alpha {a_:g}", "rsd", acc[j])
    acc = kicked(sF, onp.sqrt(depth_R_F / 3.0), [0.6])
    score(f"virial(R {RW:g}) alpha 0.6, no PGD", "rsd", acc[0])
    acc = kicked(sF, onp.sqrt(depth_psi_F / 3.0), AVS[-2:])
    for j, a_ in enumerate(AVS[-2:]):
        score(f"virial(PGD band) alpha {a_:g}, no PGD", "rsd", acc[j])
    (ROOT / "results" / f"abacus_pgd_rsd_ph{ph}{RTAG}.json").write_text(json.dumps(out, indent=1))
    log(f"-> results/abacus_pgd_rsd_ph{ph}{RTAG}.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "rsd":
    rsd(sys.argv[2])


def figs_rsd():
    """figures/abacus_pgd_rsd.png: real- and redshift-space P ratio, 1 - r and the quadrupole difference vs Abacus, ph3001, 1x:
    baseline, PGD, PGD + coherent velocity, PGD + virialised velocity from the PGD band, the 7.56 kick alone, PGD + the 7.56 kick."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FM._style(plt)
    d = json.loads((ROOT / "results" / f"abacus_pgd_rsd_ph3001{RTAG}.json").read_text())
    e = onp.array(d["edges"]); kc = onp.sqrt(e[:-1] * e[1:]); R = d["results"]; RW = d["R"]
    band = (kc > 0.3) & (kc < 0.5)
    q2 = lambda key: onp.abs(onp.array(R[key]["rsd"]["dP2_over_P0"])[band]).sum() + onp.abs(onp.log(onp.array(R[key]["rsd"]["P_ratio"])[band])).sum()
    nu_best = min((k for k in R if k.startswith("PGD + coherent")), key=q2)
    av_best = min((k for k in R if k.startswith("PGD + virial(PGD band)")), key=q2)
    p = d["pgd"]
    series = [("baseline", "1x forward, untouched", FM.C_HEFT, ":"),
              ("PGD", f"+ PGD (k_l {p['k_l']:g}, k_s {p['k_s']:g}, alpha {p['alpha']:g}; |S| {p['S_rms']:.1f} Mpc/h rms)", FM.C_E, "-"),
              (nu_best, "+ PGD + coherent LOS velocity, " + nu_best.split("coherent ")[1].replace("nu", "nu ="), FM.C_EVR, "-"),
              (av_best, "+ PGD + virialised velocity from the PGD band, " + av_best.split("band) ")[1], FM.C_S3, "-"),
              (f"virial(R {RW:g}) alpha 0.6, no PGD", f"7.56 virial kick alone (R {RW:g}, alpha 0.6)", FM.C_L, ":"),
              (f"PGD + virial(R {RW:g}) alpha 0.6", f"+ PGD + 7.56 virial kick (R {RW:g}, alpha 0.6)", FM.C_L, "-")]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6))
    for key, lab, col, ls in series:
        v = R[key]
        if "real" in v:
            ax[0, 0].semilogx(kc, v["real"]["P_ratio"], ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
            ax[0, 1].loglog(kc, 1 - onp.array(v["real"]["r"]), ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
        ax[1, 0].semilogx(kc, v["rsd"]["P_ratio"], ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
        ax[1, 1].loglog(kc, 1 - onp.array(v["rsd"]["r"]), ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
        ax[1, 2].semilogx(kc, v["rsd"]["dP2_over_P0"], ls, marker="o", ms=3.5, lw=2.0, color=col, label=lab)
    for a in ax.ravel():
        a.axvline(0.5, color=FM.GRID, lw=1, ls="--"); a.grid(True, color=FM.GRID, lw=0.5); a.set_xlabel("k [h/Mpc]"); a.set_xlim(0.09, 1.6)
    for a in (ax[0, 0], ax[1, 0]):
        a.axhline(1, color="#c3c2b7", lw=1); a.set_ylim(0.5, 1.4)
    ax[1, 2].axhline(0, color="#c3c2b7", lw=1)
    ax[0, 0].set_ylabel("P_ours / P_Abacus, REAL space"); ax[0, 1].set_ylabel("1 - r(k), REAL space")
    ax[1, 0].set_ylabel("P0_ours / P0_Abacus, REDSHIFT space"); ax[1, 1].set_ylabel("1 - r(k), REDSHIFT space")
    ax[1, 2].set_ylabel("(P2/P0)_ours - (P2/P0)_Abacus"); ax[1, 2].set_ylim(-0.4, 0.9)
    for a in (ax[0, 1], ax[1, 1]):
        a.set_ylim(3e-4, 0.5)
    ax[0, 2].axis("off")
    hs, ls_ = ax[1, 2].get_legend_handles_labels()
    ax[0, 2].legend(hs, ls_, loc="center", fontsize=8.5, frameon=False, title="ph3001, z = 0.2, dx 1.95, vs Abacus's own particles")
    fig.suptitle("PGD on the positions, and what to do with the velocities: real and redshift space against Abacus", fontsize=11)
    fig.tight_layout()
    out = FM.FIG / f"abacus_pgd_rsd{RTAG}.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "figs_rsd":
    figs_rsd()


# ----------------------------------------------------------------------------------------------------------------------------------
# Galaxy level, out of sample (the 7.54 protocol of abacus_fog_oos): PGD-displaced positions + the virialised width from the same
# band-passed potential, for the HEFT operators AND the S3 collapse ladder's per-level weights.
#     AV_RES=256 python abacus_pgd_test.py oos PH             -> $OUT3/ph{PH}_pgd.npz   (channels on the k <= 0.8 modes)
#     python abacus_pgd_test.py oos_fit TRAIN TEST            -> results/abacus_pgd_oos.json (+ printed table)
#     python abacus_pgd_test.py oos_figs                      -> figures/abacus_pgd_oos.png
# Env: PG_SET (k_l, k_s, alpha of the displacement; "0.35,1.6,0.1"), PG_AVG (virial alpha grid, "0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.4"),
# PG_NB (24 sigma bins). Reads the HEFT operators, the state and the targets exactly as abacus_fog_oos.box does.
AVG = tuple(float(v) for v in os.environ.get("PG_AVG", "0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.4").split(",") if v)


def ladder_weights(st, meta):
    """Per-particle collapse weights of the S3 ladder's 10 levels on the box's own linear field (abacus_tracer_validation.build's
    production path, verbatim): returns (10, N) float64 and the per-level LOS widths of the ladder's own FoG at this epoch."""
    import jax.numpy as jnp
    from hyppm.tracer import halo_surrogate as hs
    from hyppm.tracer import hs_collapse_anneal as A
    Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    lad = hs.build_ladder(DX, RES)
    dLz = jnp.asarray(st["dL"].astype(onp.float64).reshape((RES,) * 3) * meta["D_z"])
    tot = hs.survival_totals(dLz, lad, Bb, tau_l)
    efac = AV.E_Z ** (0.3361 - 1.0) / AV.A_END
    W, widths = {}, {}
    for L, p_l, d_l in hs.first_crossing_iter(dLz, lad, Bb, tau_l, tot):
        if L.index not in A.LEVELS:
            continue
        w = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
        if L.n_dec:
            w = hs.prolong(w, L.n_dec) / (8.0 ** L.n_dec)
        W[L.index] = onp.asarray(w).reshape(-1) * bvec[f"C{L.index}"]
        widths[L.index] = sig_los[L.index] / gamma * efac
    return onp.stack([W[l] for l in AV.LEV]), onp.array([widths[l] for l in AV.LEV])


def oos(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    KL, KS, AL = [float(v) for v in os.environ.get("PG_SET", "0.35,1.6,0.1").split(",")]
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    z, cached = FO.targets(ph)
    assert cached, "the 7.5 cache is needed for the ladder's reference"
    md = FM.Modes(z)
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    Wf = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    Od = FO.heft_ops_gpu(jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,)), Wf, kv, k2, jnp)
    Wl, own_w = ladder_weights(st, meta)
    hats = AV.hats(3)                                                          # (3, 10)
    Wh = jnp.asarray(hats @ Wl)                                                 # (3, N) the hat-combined collapse weights
    del Wl
    sd = jnp.asarray(st["s"], jnp.float64)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX; del q
    N = int(sd.shape[0])
    log(f"[ph{ph}] operators, ladder weights ({float(Wh.sum()):.3e} total) and positions ready  ({time.time() - t0:.0f}s)")
    # the band-passed potential of our own deposit, the displacement, the well depth at the displaced position
    m = deposit_plain(xF, jnp.ones((N, 1)), RES, BOX, worder=AV.WORDER)
    dk = jnp.fft.rfftn(m / m.mean() - 1.0); del m
    phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0); del dk
    psi_k = phi_k * jnp.where(k2 > 0, jnp.exp(-KL ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / KS ** 4); del phi_k
    G = jnp.stack([FO.gather_gpu(jnp.fft.irfftn(1j * kj * psi_k, s=(RES,) * 3), xF, jnp) for kj in kv], 1)
    S = -AL * G; del G
    xP = (xF + S) % BOX; sP = (sd + S) % BOX; del S, xF
    depth = onp.maximum(-onp.asarray(FO.gather_gpu(jnp.fft.irfftn(psi_k, s=(RES,) * 3), xP, jnp)), 0.0); del psi_k, xP
    g = onp.sqrt(depth / 3.0)                                                   # the virial width at alpha_v = 1
    log(f"[ph{ph}] PGD (k_l {KL:g}, k_s {KS:g}, alpha {AL:g}); virial width at alpha_v 1: median (kicked) "
        f"{onp.median(g[g > 0]):.2f}, 90% {onp.percentile(g, 90):.2f} Mpc/h, in a well {float((g > 0).mean()):.2f}  ({time.time() - t0:.0f}s)")
    sel_idx = jnp.asarray(onp.nonzero(md.sel.reshape(-1))[0])
    kzs = jnp.asarray(md.kz)
    avg = jnp.asarray(onp.array(AVG))
    nsel = int(md.sel.sum())
    to_sel = lambda D: jnp.stack([jnp.fft.rfftn(D[n]).reshape(-1)[sel_idx] for n in range(D.shape[0])]) / RES ** 3
    dep_w = lambda pos, w: jnp.stack([deposit_plain(pos, w[n][:, None], RES, BOX, worder=AV.WORDER) for n in range(w.shape[0])])
    OdT = Od.T                                                                  # (5, N)
    ones = jnp.ones((1, N))
    out = dict(k=md.k, kz=md.kz, w=md.w, ctsc=md.ctsc, avg=onp.array(AVG), pgd=onp.array([KL, KS, AL]))
    out["C_pgd"] = onp.asarray(to_sel(dep_w(sP, OdT))).astype(onp.complex64)                 # HEFT operators at the displaced RSD positions
    out["lad_cen_pgd"] = onp.asarray(to_sel(dep_w(sP, Wh))).astype(onp.complex64)           # 3 cen hats at the displaced positions
    out["O1_pgd"] = onp.asarray(to_sel(dep_w(sP, ones))).astype(onp.complex64)
    kzf = onp.asarray(onp.exp(-0.5 * onp.asarray(md.kz) ** 2))
    log(f"[ph{ph}] base channels at the displaced positions  ({time.time() - t0:.0f}s)")
    # the ladder's OWN per-level FoG at the displaced positions: smear each level's deposit by its own width, then hat-combine
    Wl_full, _ = ladder_weights(st, meta)
    lad_own = onp.zeros((3, nsel), onp.complex128)
    for i in range(len(AV.LEV)):
        Zi = onp.asarray(to_sel(dep_w(sP, jnp.asarray(Wl_full[i][None]))))[0] * kzf ** (own_w[i] ** 2)
        for j in range(3):
            if hats[j, i] > 0:
                lad_own[j] += hats[j, i] * Zi
    out["lad_sat_own_pgd"] = lad_own.astype(onp.complex64); del Wl_full
    log(f"[ph{ph}] ladder's own FoG at the displaced positions  ({time.time() - t0:.0f}s)")
    # the virialised width, in expectation: equal-count sigma bins, one deposit shape, kernel per bin and per alpha_v
    order = onp.argsort(g, kind="stable"); n_b = -(-N // NB_K)
    S_h = onp.zeros((len(AVG), 5, nsel), onp.complex128)
    S_l = onp.zeros((len(AVG), 3, nsel), onp.complex128)
    for i in range(NB_K):
        idx = order[i * n_b:(i + 1) * n_b]
        if len(idx) == 0:
            continue
        gb = float(onp.sqrt((g[idx] ** 2).mean()))
        jidx = jnp.asarray(idx)
        K = onp.asarray(jnp.exp(-0.5 * (kzs[None, :] * avg[:, None] * gb) ** 2))            # (n_av, nsel)
        Zh = onp.asarray(to_sel(dep_w(sP[jidx], OdT[:, jidx])))
        Zl = onp.asarray(to_sel(dep_w(sP[jidx], Wh[:, jidx])))
        S_h += K[:, None, :] * Zh[None]
        S_l += K[:, None, :] * Zl[None]
    out["S_heft_pgd_vir"] = S_h.astype(onp.complex64); out["S_lad_pgd_vir"] = S_l.astype(onp.complex64)
    fo = FM.OUT3 / f"ph{ph}_pgd{RTAG}.npz"
    onp.savez(fo, meta=json.dumps(dict(ph=ph, res=RES, pgd=[KL, KS, AL], avg=list(AVG), nb=NB_K)), **out)
    log(f"[ph{ph}] saved {fo}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "oos":
    oos(sys.argv[2])


class PBox(FO.Box):
    """The 7.54 box (its targets, HEFT channels, ladder, k-weights) plus the PGD channels of ph{ph}_pgd.npz."""
    def __init__(self, ph):
        super().__init__(ph)
        self.p = onp.load(FM.OUT3 / f"ph{ph}_pgd{RTAG}.npz")
        self.avg = [float(v) for v in self.p["avg"]]
        self._cache = {}

    def arr(self, name):
        if name not in self._cache:
            self._cache[name] = self.p[name].astype(onp.complex128)
        return self._cache[name]

    def base(self, model):
        """(base channels, smeared channels or None, mixes with f_s?)"""
        if model == "HEFT + PGD (no FoG)":
            return self.arr("C_pgd"), None, False
        if model == "HEFT + PGD + virialised":
            return self.arr("C_pgd"), self.arr("S_heft_pgd_vir"), True
        if model == "S3 ladder + PGD, own FoG":
            return onp.concatenate([self.arr("lad_cen_pgd"), self.arr("lad_sat_own_pgd"), self.arr("O1_pgd")]), None, False
        if model == "S3 ladder + PGD + virialised":
            return None, None, False
        raise KeyError(model)

    def chans(self, model, j=None, fs=None):
        if model == "S3 ladder + PGD + virialised":
            return onp.concatenate([self.arr("lad_cen_pgd"), self.arr("S_lad_pgd_vir")[j], self.arr("O1_pgd")])
        B, S, mixes = self.base(model)
        if S is None:
            return B
        return (1 - fs) * B + fs * S[j]


PGD_MODELS = ["HEFT + PGD (no FoG)", "HEFT + PGD + virialised", "S3 ladder + PGD, own FoG", "S3 ladder + PGD + virialised"]
REF_MODELS = ["HEFT (no FoG)", "HEFT + mixture", "HEFT + sigma(P8), vir 1", "S3 ladder"]


def oos_fit(train, test):
    """The 7.54 protocol: hyperparameters (alpha_v, f_s) by the pooled train residual over k 0.1-0.4 (FO.CRIT 'band'), coefficients
    on the train boxes at k <= K_FIT, everything scored per shell on the test boxes."""
    boxes = {ph: PBox(ph) for ph in train + test}
    solve = lambda A, b: onp.linalg.solve(A + 1e-10 * onp.trace(A) / len(b) * onp.eye(len(b)), b)
    NSH = FO.NSH
    res = dict(train=train, test=test, K_FIT=AV.K_FIT, edges=AV.EDGES.tolist(), avg=boxes[train[0]].avg, fs=list(FO.FS), crit=FO.CRIT,
               pgd=boxes[train[0]].p["pgd"].tolist(), targets={})
    avg = boxes[train[0]].avg

    def crit(c, Ash, bsh, TT, SS):
        rs = TT - 2 * bsh @ c + onp.einsum("i,sij,j->s", c, Ash, c)
        if FO.CRIT == "shells":
            return float(onp.mean(rs / SS))
        return float(rs[4:NSH].sum() / SS[4:NSH].sum())

    def pooled_grams(chan_of, t):
        acc = None
        for ph in train:
            g = boxes[ph].grams(chan_of(boxes[ph]), t)
            acc = g if acc is None else tuple(x + y for x, y in zip(acc, g))
        return acc

    def mix(A, b, fs, n):
        P = onp.concatenate([(1 - fs) * onp.eye(n), fs * onp.eye(n)], 1)
        return onp.einsum("ij,...jk,lk->...il", P, A, P), onp.einsum("ij,...j->...i", P, b)

    for t in FM.TARGETS:
        res["targets"][t] = {}
        for model in REF_MODELS + PGD_MODELS:
            t1 = time.time()
            best = None                                       # (train crit, j, fs, c)
            if model in REF_MODELS:
                if model in ("HEFT (no FoG)", "S3 ladder"):
                    A1, b1, Ash, bsh, TT, SS = pooled_grams(lambda bx: bx.channels(model), t)
                    c = solve(A1, b1); best = (crit(c, Ash, bsh, TT, SS), None, None, c)
                    chan = lambda bx, j, fs: bx.channels(model)
                else:                                          # mixture / the 7.56 f virial proxy: (sigma_1, f_s) on the 7.54 grids
                    for j in range(len(FO.SIG)):
                        A1, b1, Ash, bsh, TT, SS = pooled_grams(lambda bx: onp.concatenate([bx.C, bx.C * (bx.kzf ** (FO.SIG[j] ** 2))[None]
                                                                                            if model == "HEFT + mixture" else bx.S(model)[j]]), t)
                        for fs in FO.FS:
                            a5, b5 = mix(A1, b1, fs, 5); a5s, b5s = mix(Ash, bsh, fs, 5)
                            c = solve(a5, b5); tb = crit(c, a5s, b5s, TT, SS)
                            if best is None or tb < best[0]:
                                best = (tb, j, fs, c)
                    chan = lambda bx, j, fs: bx.channels(model, j, fs)
                    hp_grid = FO.SIG
            elif model in ("HEFT + PGD (no FoG)", "S3 ladder + PGD, own FoG"):
                A1, b1, Ash, bsh, TT, SS = pooled_grams(lambda bx: bx.chans(model), t)
                c = solve(A1, b1); best = (crit(c, Ash, bsh, TT, SS), None, None, c)
                chan = lambda bx, j, fs: bx.chans(model)
            elif model == "HEFT + PGD + virialised":
                for j in range(len(avg)):
                    A1, b1, Ash, bsh, TT, SS = pooled_grams(lambda bx: onp.concatenate([bx.arr("C_pgd"), bx.arr("S_heft_pgd_vir")[j]]), t)
                    for fs in FO.FS:
                        a5, b5 = mix(A1, b1, fs, 5); a5s, b5s = mix(Ash, bsh, fs, 5)
                        c = solve(a5, b5); tb = crit(c, a5s, b5s, TT, SS)
                        if best is None or tb < best[0]:
                            best = (tb, j, fs, c)
                chan = lambda bx, j, fs: bx.chans(model, j, fs)
                hp_grid = avg
            else:                                              # S3 ladder + PGD + virialised: alpha_v only
                for j in range(len(avg)):
                    A1, b1, Ash, bsh, TT, SS = pooled_grams(lambda bx: bx.chans(model, j), t)
                    c = solve(A1, b1); tb = crit(c, Ash, bsh, TT, SS)
                    if best is None or tb < best[0]:
                        best = (tb, j, None, c)
                chan = lambda bx, j, fs: bx.chans(model, j)
                hp_grid = avg
            tb, j, fs, c = best
            sh = [boxes[ph].shells(chan(boxes[ph], j, fs), c, t) for ph in test]
            r = FO.reduce(sh)
            hpv = None if j is None else float(hp_grid[j])
            r.update(train_band=float(tb), coef=c.tolist(), n_par=len(c), hyper=hpv, f_s=fs,
                     band=float(sum(s["err"][4:9].sum() for s in sh) / sum(s["shot"][4:9].sum() for s in sh)))
            res["targets"][t][model] = r
            hp = "" if j is None else f" ({'alpha_v' if model in PGD_MODELS else 'sigma_1'} {hpv:g}" + ("" if fs is None else f", f_s {fs:.2f}") + ")"
            log(f"  {t} {model:34s}{hp:24s} train {tb:.3f} | TEST band {r['band']:.3f} | P_err/P_shot "
                + " ".join(f"{v:.2f}" for v in r["Perr_over_Pshot"]) + " | r " + " ".join(f"{v:.3f}" for v in r["r"]) + f"  ({time.time() - t1:.0f}s)")
    e = AV.EDGES
    log("\n[trust] residual quadrupole P2_err / P_shot per shell (pooled test boxes): " + " ".join(f"{a:g}-{b:g}" for a, b in zip(e[:-1], e[1:])))
    for t in FM.TARGETS:
        for model in REF_MODELS + PGD_MODELS:
            r = res["targets"][t][model]
            log(f"  {t} {model:34s} " + " ".join(f"{v:+.3f}" for v in r["P2err_over_Pshot"]))
    (ROOT / "results" / f"abacus_pgd_oos{RTAG}.json").write_text(json.dumps(res, indent=1))
    log(f"-> results/abacus_pgd_oos{RTAG}.json")


if __name__ == "__main__" and sys.argv[1] == "oos_fit":
    oos_fit(sys.argv[2].split(","), sys.argv[3].split(","))


def oos_figs():
    """figures/abacus_pgd_oos.png: the out-of-sample galaxy-level comparison (test boxes pooled): residual power / shot noise, r(k)
    and the residual quadrupole per shell, both targets, the 7.54 references against the PGD + virialised variants of HEFT and S3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FM._style(plt)
    res = json.loads((ROOT / "results" / f"abacus_pgd_oos{RTAG}.json").read_text())
    e = onp.array(res["edges"]); kc = onp.sqrt(e[:-1] * e[1:])
    series = [("HEFT (no FoG)", "HEFT, no FoG", FM.C_HEFT, ":"),
              ("HEFT + mixture", "HEFT + mixture kernel (production)", FM.C_HEFT, "--"),
              ("HEFT + sigma(P8), vir 1", "HEFT + 7.56 virial kick (R 8)", "#6250d6", ":"),
              ("HEFT + PGD (no FoG)", "HEFT + PGD, no FoG", FM.C_E, "--"),
              ("HEFT + PGD + virialised", "HEFT + PGD + virialised width (same potential)", FM.C_E, "-"),
              ("S3 ladder", "S3 ladder, own per-level FoG", FM.C_S3, ":"),
              ("S3 ladder + PGD, own FoG", "S3 ladder + PGD, own FoG", FM.C_S3, "--"),
              ("S3 ladder + PGD + virialised", "S3 ladder + PGD + virialised width", FM.C_S3, "-")]
    fig, ax = plt.subplots(3, 2, figsize=(13.5, 11.5), sharex=True)
    for j, t in enumerate(FM.TARGETS):
        R = res["targets"][t]
        for key, lab, col, ls in series:
            if key not in R:
                continue
            r = R[key]
            hp = "" if r["hyper"] is None else (f" (alpha_v {r['hyper']:g}" if "PGD" in key else f" (sigma_1 {r['hyper']:g}") + ("" if r["f_s"] is None else f", f_s {r['f_s']:.2f}") + ")"
            l_ = f"{lab}{hp}: band {r['band']:.3f}"
            ax[0, j].semilogx(kc, r["Perr_over_Pshot"], ls, marker="o", ms=3, lw=1.8, color=col, label=l_)
            ax[1, j].semilogx(kc, r["r"], ls, marker="o", ms=3, lw=1.8, color=col)
            ax[2, j].semilogx(kc, r["P2err_over_Pshot"], ls, marker="o", ms=3, lw=1.8, color=col)
        ax[0, j].set_title(f"{t[2:]} target ({'satellite-rich, f_sat 0.29' if t == 'T_sat' else 'central-dominated'}), TEST boxes pooled")
        ax[0, j].set_ylim(0.3, 1.2); ax[1, j].set_ylim(0.6, 1.0); ax[2, j].set_ylim(-0.3, 0.6)
        ax[0, j].legend(fontsize=7, loc="upper left")
        ax[2, j].axhline(0, color="#c3c2b7", lw=1); ax[2, j].set_xlabel("k [h/Mpc]")
        for a in ax[:, j]:
            a.axvline(AV.K_FIT, color=FM.GRID, lw=1, ls="--"); a.grid(True, color=FM.GRID, lw=0.5); a.set_xlim(0.012, 0.8)
    ax[0, 0].set_ylabel("P_err / P_shot (out of sample)"); ax[1, 0].set_ylabel("r(k), model vs target"); ax[2, 0].set_ylabel("P2 of the residual / P_shot")
    p = res["pgd"]
    fig.suptitle(f"Galaxy level, out of sample (train {len(res['train'])} / test {len(res['test'])} Abacus boxes, 1x): PGD (k_l {p[0]:g}, k_s {p[1]:g}, "
                 f"alpha {p[2]:g}) + the virialised width from the same potential, for HEFT and the S3 ladder", fontsize=10.5)
    fig.tight_layout()
    out = FM.FIG / f"abacus_pgd_oos{RTAG}.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "oos_figs":
    oos_figs()


# ----------------------------------------------------------------------------------------------------------------------------------
# Field level: DM and galaxy density slabs, real and redshift space, with and without PGD + the virialised width (one draw), against
# Abacus's particles and its HOD galaxies on a TEST box.
#     AV_RES=256 python abacus_pgd_test.py fields PH   -> $OUT3/ph{PH}_fields_pgd.npz (full 3D fields, float32)
#     python abacus_pgd_test.py fields_figs PH         -> figures/abacus_pgd_fields_ph{PH}.png
def hod_galaxies_both(kind, M, x, v, ps, pn, sp, sv, seed):
    """abacus_tracer_validation.hod_galaxies verbatim, returning the REAL-space positions too (same seed, same draws)."""
    from scipy.special import erf
    from scipy.optimize import brentq
    sig, dl1, alpha = AV.HODS[kind]
    lM = onp.log10(onp.maximum(M, 1.0))

    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / sig))
        ns = nc * onp.clip((M - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** alpha
        return nc, ns
    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - AV.NBAR, 11.0, 14.5)
    nc, ns = mean_n(lmin)
    rng = onp.random.default_rng(seed)
    cen = rng.random(len(M)) < nc
    nsat = rng.poisson(ns)
    nsat[pn == 0] = 0
    hs_idx = onp.repeat(onp.arange(len(M)), nsat)
    pick = ps[hs_idx] + (rng.random(len(hs_idx)) * pn[hs_idx]).astype(onp.int64)
    pos = onp.concatenate([x[cen], sp[pick]])
    vel = onp.concatenate([v[cen], sv[pick]])
    s_ = pos.copy()
    s_[:, 2] = (s_[:, 2] + vel[:, 2] * AV.RSD_FAC) % BOX
    return pos % BOX, s_


def fields(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    KL, KS, AL = [float(v) for v in os.environ.get("PG_SET", "0.35,1.6,0.1").split(",")]
    res = json.loads((ROOT / "results" / f"abacus_pgd_oos{RTAG}.json").read_text())["targets"]
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    z, cached = FO.targets(ph)
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    Wf = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    Od = FO.heft_ops_gpu(jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,)), Wf, kv, k2, jnp)
    sF = jnp.asarray(st["s"], jnp.float64)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX; del q
    N = int(sF.shape[0])
    dep = lambda p, w=None: onp.asarray(deposit_plain(p, jnp.ones((p.shape[0], 1)) if w is None else w[:, None], RES, BOX, worder=AV.WORDER))
    m = jnp.asarray(dep(xF))
    dk = jnp.fft.rfftn(m / m.mean() - 1.0); del m
    phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0); del dk
    psi_k = phi_k * jnp.where(k2 > 0, jnp.exp(-KL ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / KS ** 4)
    G = jnp.stack([FO.gather_gpu(jnp.fft.irfftn(1j * kj * psi_k, s=(RES,) * 3), xF, jnp) for kj in kv], 1)
    S = -AL * G; del G
    xP = (xF + S) % BOX; sP = (sF + S) % BOX; del S
    depth_psi = onp.maximum(-onp.asarray(FO.gather_gpu(jnp.fft.irfftn(psi_k, s=(RES,) * 3), xP, jnp)), 0.0); del psi_k
    phiR_minus_phi = jnp.fft.irfftn(phi_k * jnp.exp(-0.5 * k2 * 8.0 ** 2), s=(RES,) * 3) - jnp.fft.irfftn(phi_k, s=(RES,) * 3)
    depth_P8 = onp.maximum(onp.asarray(FO.gather_gpu(phiR_minus_phi, xF, jnp)), 0.0); del phiR_minus_phi, phi_k
    rng = onp.random.default_rng(int(ph) * 11 + 3)
    zdraw = rng.standard_normal(N); udraw = rng.random(N)                        # one draw shared by every kicked model
    kick = lambda pos, sig, fs: pos.at[:, 2].set((pos[:, 2] + jnp.asarray(onp.where(udraw < fs, sig * zdraw, 0.0))) % BOX)
    log(f"[ph{ph}] state, PGD ({KL:g}, {KS:g}, {AL:g}) and well depths ready  ({time.time() - t0:.0f}s)")
    out = {}
    # ---- dark matter
    pos, vel, _ = MT.subsample(ph)
    xA = jnp.asarray(pos, jnp.float64); n_sub = len(pos)
    out["dm_real_truth"] = dep(xA) * (N / n_sub)
    sA = xA.at[:, 2].set((xA[:, 2] + jnp.asarray(vel[:, 2], jnp.float64) * AV.RSD_FAC) % BOX); del xA, pos, vel
    out["dm_rsd_truth"] = dep(sA) * (N / n_sub); del sA
    out["dm_real_base"] = dep(xF); out["dm_real_pgd"] = dep(xP)
    out["dm_rsd_base"] = dep(sF)
    out["dm_rsd_pgd"] = dep(kick(sP, onp.sqrt(depth_psi / 3.0), 1.0))               # PGD + virialised, alpha_v 1, one draw
    log(f"[ph{ph}] dark matter fields  ({time.time() - t0:.0f}s)")
    # ---- galaxies: truth in both spaces (the HOD draw of the 7.5 cache, real-space positions kept), the HEFT models
    M_, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    OdT = Od.T
    opsdep = lambda p: onp.stack([dep(p, OdT[n]) for n in range(5)])
    Ck_xF, Ck_xP = opsdep(xF), opsdep(xP)
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2); fitsel = (kmag > 0) & (kmag <= AV.K_FIT)
    for kind in ("sat", "bgs"):
        gx, gs = hod_galaxies_both(kind, M_, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len(kind))
        Tr, Ts = dep(jnp.asarray(gx, jnp.float64)), dep(jnp.asarray(gs, jnp.float64))
        if cached:
            log(f"[ph{ph}] {kind}: rebuilt RSD target vs the 7.5 cache: max |diff| {onp.abs(Ts - z['T_' + kind]).max():.2e}")
        out[f"gal_{kind}_real_truth"], out[f"gal_{kind}_rsd_truth"] = Tr, Ts
        # real space: coefficients fit in-sample on this box at k <= K_FIT (no FoG), operators at x and at x + S
        Tk = onp.fft.rfftn(Tr)[fitsel]
        for tag, Ck in (("base", Ck_xF), ("pgd", Ck_xP)):
            Fk = onp.stack([onp.fft.rfftn(Ck[n])[fitsel] for n in range(5)])
            A_ = onp.real(Fk @ Fk.conj().T); b_ = onp.real(Fk @ Tk.conj())
            c = onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / 5 * onp.eye(5), b_)
            out[f"gal_{kind}_real_{tag}"] = onp.einsum("n,nxyz->xyz", c, Ck)
            out[f"coef_{kind}_real_{tag}"] = c
        # redshift space: the out-of-sample models with their train-box coefficients and hyperparameters, as one draw
        rA = res["T_" + kind]["HEFT + sigma(P8), vir 1"]; rB = res["T_" + kind]["HEFT + PGD + virialised"]
        pA = kick(sF, rA["hyper"] * onp.sqrt(depth_P8 / 3.0), rA["f_s"])
        pB = kick(sP, rB["hyper"] * onp.sqrt(depth_psi / 3.0), rB["f_s"])
        out[f"gal_{kind}_rsd_base"] = onp.einsum("n,nxyz->xyz", onp.array(rA["coef"]), opsdep(pA))
        out[f"gal_{kind}_rsd_pgd"] = onp.einsum("n,nxyz->xyz", onp.array(rB["coef"]), opsdep(pB))
        out[f"hyper_{kind}"] = onp.array([rA["hyper"], rA["f_s"], rB["hyper"], rB["f_s"]])
        log(f"[ph{ph}] {kind}: galaxy fields (A: alpha {rA['hyper']:g}, f_s {rA['f_s']:.2f}; B: alpha_v {rB['hyper']:g}, f_s {rB['f_s']:.2f})  ({time.time() - t0:.0f}s)")
    fo = FM.OUT3 / f"ph{ph}_fields_pgd{RTAG}.npz"
    onp.savez(fo, meta=json.dumps(dict(ph=ph, res=RES, pgd=[KL, KS, AL])), **{k: (v.astype(onp.float32) if v.ndim == 3 else v) for k, v in out.items()})
    log(f"[ph{ph}] saved {fo}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "fields":
    fields(sys.argv[2])


def fields_figs(ph, zoom=160.0, slab=6.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from scipy.ndimage import gaussian_filter
    FM._style(plt)
    from hyppm.balance_cmaps import balance_blue, balance_red
    tom = lambda c: c.to_mpl() if hasattr(c, "to_mpl") else c
    cm_g, cm_d = tom(balance_blue()), tom(balance_red())
    try:
        import cmocean
        cm_r = cmocean.cm.balance
    except Exception:
        cm_r = "RdBu_r"
    f = dict(onp.load(FM.OUT3 / f"ph{ph}_fields_pgd{RTAG}.npz"))
    meta = json.loads(str(f.pop("meta")))
    n_sl = max(1, int(round(slab / DX))); nz = int(zoom / DX)
    kx, ky, kz = AV.kgrid()
    T = f["gal_sat_rsd_truth"].astype(onp.float64)
    Tsm = onp.fft.irfftn(onp.fft.rfftn(T) * onp.exp(-0.5 * (kx ** 2 + ky ** 2 + kz ** 2) * 4.0 ** 2), s=T.shape)
    ix, iy, iz = onp.unravel_index(onp.argmax(Tsm), T.shape)
    i0 = int(onp.clip(ix - n_sl // 2, 0, RES - n_sl)); y0, z0 = (int(onp.clip(c - nz // 2, 0, RES - nz)) for c in (iy, iz))
    zs = onp.s_[y0:y0 + nz, z0:z0 + nz]
    slabof = lambda key: f[key].astype(onp.float64)[i0:i0 + n_sl].mean(0)
    sm = lambda v: gaussian_filter(v, 2.0 / DX, mode="wrap")
    rows = [("dm_real", "dark matter, REAL space", cm_d, "forward", "forward + PGD"),
            ("dm_rsd", "dark matter, REDSHIFT space", cm_d, "forward", "forward + PGD + virialised (one draw)"),
            ("gal_sat_real", "HOD galaxies 'sat', REAL space", cm_g, "HEFT at x", "HEFT at x + S"),
            ("gal_sat_rsd", "HOD galaxies 'sat', REDSHIFT space", cm_g, "HEFT + 7.56 kick", "HEFT + PGD + virialised"),
            ("gal_bgs_real", "HOD galaxies 'bgs', REAL space", cm_g, "HEFT at x", "HEFT at x + S"),
            ("gal_bgs_rsd", "HOD galaxies 'bgs', REDSHIFT space", cm_g, "HEFT + 7.56 kick", "HEFT + PGD + virialised")]
    fig, ax = plt.subplots(len(rows), 4, figsize=(13.2, 3.3 * len(rows)))
    ext = [y0 * DX, (y0 + nz) * DX, z0 * DX, (z0 + nz) * DX]
    for i, (key, lab, cm, nb, np_) in enumerate(rows):
        # every panel in overdensity units: DM counts have mean 1; galaxy truth = T / <T> - 1; the OOS (RSD) HEFT coefficients map
        # the operator deposits to delta_g already (mean removed); the in-box real-space fit was to counts -> divide by <T>
        F3 = {k: f[f"{key}_{k}"].astype(onp.float64) for k in ("truth", "base", "pgd")}
        if key.startswith("dm"):
            D = {k: v - 1.0 for k, v in F3.items()}
        else:
            Tm = F3["truth"].mean()
            D = {"truth": F3["truth"] / Tm - 1.0}
            for k in ("base", "pgd"):
                D[k] = (F3[k] - F3[k].mean()) / (Tm if key.endswith("real") else 1.0)
        tru, base, pgd = (D[k][i0:i0 + n_sl].mean(0) for k in ("truth", "base", "pgd"))
        vmax = float(onp.percentile(tru, 99.9))
        norm = SymLogNorm(linthresh=1.0, vmin=-1.0, vmax=vmax)
        for j, (v, ttl) in enumerate(((tru, "Abacus truth"), (base, nb), (pgd, np_))):
            ax[i, j].imshow(v[zs].T, origin="lower", extent=ext, cmap=cm, norm=norm, interpolation="nearest")
            ax[i, j].set_title(f"{lab}: {ttl}" if j == 0 else ttl, fontsize=8.5)
        d = sm(pgd - base)[zs]; dmax = float(onp.percentile(onp.abs(d), 99.5))
        ax[i, 3].imshow(d.T, origin="lower", extent=ext, cmap=cm_r, vmin=-dmax, vmax=dmax, interpolation="nearest")
        ax[i, 3].set_title(f"with - without, smoothed 2 Mpc/h (+-{dmax:.2g})", fontsize=8.5)
        for j in range(4):
            ax[i, j].set_xticks([]) if i < len(rows) - 1 else ax[i, j].set_xlabel("y [Mpc/h]")
            if j:
                ax[i, j].set_yticks([])
        ax[i, 0].set_ylabel("z [Mpc/h] (line of sight)" if "rsd" in key else "z [Mpc/h]")
    hs, hb = f["hyper_sat"], f["hyper_bgs"]
    p = meta["pgd"]
    fig.suptitle(f"ph{ph} (a TEST box), z = 0.2, dx {DX:.2f}: {zoom:.0f} Mpc/h zoom on the richest cluster, {n_sl * DX:.0f} Mpc/h slab, LOS vertical, "
                 f"overdensity (symlog). PGD: k_l {p[0]:g}, k_s {p[1]:g}, alpha {p[2]:g}; matter width alpha_v 1\n"
                 f"galaxies in redshift space: 7.56 kick (alpha {hs[0]:g} / {hb[0]:g}, f_s {hs[1]:.2f} / {hb[1]:.2f}) vs PGD + virialised "
                 f"(alpha_v {hs[2]:g} / {hb[2]:g}, f_s {hs[3]:.2f} / {hb[3]:.2f}) with train-box coefficients, one draw; real space: coefficients fit in-box",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = FM.FIG / f"abacus_pgd_fields_ph{ph}{RTAG}.png"
    fig.savefig(out, dpi=120)
    log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "fields_figs":
    fields_figs(sys.argv[2])


# ----------------------------------------------------------------------------------------------------------------------------------
# Real-space galaxy statistics of a forward: the HEFT model (coefficients fit in-box at k <= K_FIT, no FoG) against the HOD truth at
# its REAL-space positions, per shell: P_model / (P_truth - P_shot) and r(k). AV_RES=256 gives the 1x forward and 1x + PGD; AV_RES=512
# the 2x forward.   AV_RES=256|512 python abacus_pgd_test.py real_gal PH   -> results/abacus_pgd_real_gal_ph{PH}{RTAG}.json
def real_gal(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    KL, KS, AL = [float(v) for v in os.environ.get("PG_SET", "0.35,1.6,0.1").split(",")]
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    M_, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    dep = lambda p, w=None: onp.asarray(deposit_plain(p, jnp.ones((p.shape[0], 1)) if w is None else w[:, None], RES, BOX, worder=AV.WORDER))
    z = {}
    for kind in ("sat", "bgs"):
        gx, _ = hod_galaxies_both(kind, M_, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len(kind))
        z["T_" + kind] = dep(jnp.asarray(gx, jnp.float64))
    md = FM.Modes(z)                                                          # real-space targets in overdensity, k <= 0.8 modes
    log(f"[ph{ph}] RES {RES}: real-space HOD targets ({', '.join(f'{k} {int(md.N[k])}' for k in md.N)}), {md.sel.sum()} modes  ({time.time() - t0:.0f}s)")
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    Wf = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    Od = FO.heft_ops_gpu(jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,)), Wf, kv, k2, jnp)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX; del q
    N = int(xF.shape[0])
    variants = {"forward": xF}
    if RES == 256:
        m = jnp.asarray(dep(xF)); dk = jnp.fft.rfftn(m / m.mean() - 1.0); del m
        phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0); del dk
        psi_k = phi_k * jnp.where(k2 > 0, jnp.exp(-KL ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / KS ** 4); del phi_k
        G = jnp.stack([FO.gather_gpu(jnp.fft.irfftn(1j * kj * psi_k, s=(RES,) * 3), xF, jnp) for kj in kv], 1); del psi_k
        variants["forward + PGD"] = (xF - AL * G) % BOX; del G
    del Wf, kv, k2
    log(f"[ph{ph}] operators and positions ready  ({time.time() - t0:.0f}s)")
    OdT = Od.T
    e = AV.EDGES; nb = len(e) - 1
    bc = lambda v: onp.bincount(md.ib[md.ok], (md.w * v)[md.ok], nb)
    out = dict(ph=ph, res=RES, dx=DX, edges=e.tolist(), K_FIT=AV.K_FIT, pgd=[KL, KS, AL], results={})
    for name, pos in variants.items():
        Gk = onp.stack([md.fk(dep(pos, OdT[n])) for n in range(5)])        # (5, n_sel), the deposits' modes (counts / RES^3)
        out["results"][name] = {}
        for t in FM.TARGETS:
            T = md.T[t]
            A_ = onp.array([[(md.fw * (Gk[i] * Gk[j].conj()).real).sum() for j in range(5)] for i in range(5)])
            b_ = onp.array([(md.fw * (Gk[i] * T.conj()).real).sum() for i in range(5)])
            c = onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / 5 * onp.eye(5), b_)
            mdl = onp.einsum("n,nk->k", c, Gk)
            dat, mp_, x_, shot = bc(abs(T) ** 2), bc(abs(mdl) ** 2), bc((mdl * T.conj()).real), bc(md.ctsc / md.N[t])
            err = bc(abs(T - mdl) ** 2)
            r_ = dict(coef=c.tolist(), P_ratio=(mp_ / (dat - shot)).tolist(), r=(x_ / onp.sqrt(dat * mp_)).tolist(),
                      Perr_over_Pshot=(err / shot).tolist(), band=float(err[4:9].sum() / shot[4:9].sum()))
            out["results"][name][t] = r_
            log(f"   {name:14s} {t}: band {r_['band']:.3f} | P_mdl/P_dat " + " ".join(f"{v:.3f}" for v in r_["P_ratio"])
                + " | r " + " ".join(f"{v:.3f}" for v in r_["r"]))
    fo = ROOT / "results" / f"abacus_pgd_real_gal_ph{ph}{RTAG}.json"
    fo.write_text(json.dumps(out, indent=1))
    log(f"-> {fo}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "real_gal":
    real_gal(sys.argv[2])


def prd_fig(ph="3001"):
    """figures/abacus_pgd_prd_real.{png,pdf}: PRD-style 2 x 2 -- real-space matter P ratio and 1 - r(k), galaxy residual power
    P_err / P_shot (the Poisson-subtracted model / truth ratio is confounded by the centrals' sub-Poisson noise; it is in the JSON) and 1 - r(k) against Abacus
    for the 1x forward, the 2x forward and 1x + PGD (matter: abacus_pgd_matter_ph*.json; galaxies: abacus_pgd_real_gal_ph*.json,
    HEFT coefficients fit in-box at k <= K_FIT, 'sat' solid / 'bgs' dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hyppm.plotting import style as ST
    ST.use_prd_style()
    m1 = json.loads((ROOT / "results" / f"abacus_pgd_matter_ph{ph}.json").read_text())
    m2 = json.loads((ROOT / "results" / f"abacus_pgd_matter_ph{ph}_r512.json").read_text())
    g1 = json.loads((ROOT / "results" / f"abacus_pgd_real_gal_ph{ph}.json").read_text())
    g2 = json.loads((ROOT / "results" / f"abacus_pgd_real_gal_ph{ph}_r512.json").read_text())
    p = m1["pgd"] if "pgd" in m1 else None
    key_pgd = "kl0.35_ks1.6_a0.1"
    kc = lambda e: onp.sqrt(onp.array(e)[:-1] * onp.array(e)[1:])
    C1, C2, CP = ST.SERIES[0], ST.SERIES[1], ST.SERIES[2]
    fwd = [("1x forward ($\\Delta x = 1.95\\,h^{-1}$Mpc)", C1, m1["results"]["alpha 0"], g1["results"]["forward"]),
           ("2x force mesh ($\\Delta x = 0.98$)", C2, m2["results"]["alpha 0"], g2["results"]["forward"]),
           ("1x forward + PGD", CP, m1["results"][key_pgd], g1["results"]["forward + PGD"])]
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.9), sharex=True)
    km = kc(m1["edges"]); kg = kc(g1["edges"])
    for lab, col, dm, gal in fwd:
        ax[0, 0].semilogx(km, dm["P_ratio"], "-", color=col, lw=1.6, label=lab)
        ax[0, 1].loglog(km, 1 - onp.array(dm["r"]), "-", color=col, lw=1.6)
        for t, ls in (("T_sat", "-"), ("T_bgs", "--")):
            ax[1, 0].semilogx(kg, gal[t]["P_ratio"], ls, color=col, lw=1.6)
            ax[1, 1].loglog(kg, 1 - onp.array(gal[t]["r"]), ls, color=col, lw=1.6)
    for a in ax.ravel():
        a.set_xlim(0.09, 1.6)
    ax[0, 0].axhline(1, color=ST.MUTED, lw=0.8, ls=":"); ax[1, 0].axhline(1, color=ST.MUTED, lw=0.8, ls=":")
    for a in ax[1]:
        a.axvline(AV.K_FIT, color=ST.MUTED, lw=0.8, ls=":")
        a.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax[0, 0].set_ylim(0.5, 1.12); ax[0, 0].set_ylabel(r"$P_{\rm m}^{\rm model} / P_{\rm m}^{\rm Abacus}$")
    ax[0, 1].set_ylim(2e-4, 0.4); ax[0, 1].set_ylabel(r"$1 - r_{\rm m}(k)$")
    ax[1, 0].set_ylim(0.7, 1.7); ax[1, 0].set_ylabel(r"$P_{\rm g}^{\rm HEFT} / (P_{\rm g}^{\rm HOD} - 1/\bar n)$")
    ax[1, 1].set_ylim(8e-3, 0.5); ax[1, 1].set_ylabel(r"$1 - r_{\rm g}(k)$")
    ax[0, 0].legend(loc="lower left", fontsize=9.5, handlelength=1.8)
    from matplotlib.lines import Line2D
    ax[1, 0].legend([Line2D([], [], color=ST.INK, lw=1.4, ls="-"), Line2D([], [], color=ST.INK, lw=1.4, ls="--")],
                    ["satellite-rich HOD", "central-dominated HOD"], loc="lower left", fontsize=9.5, handlelength=1.8)
    for a, lab in zip(ax.ravel(), ("(a) matter, real space", "(b)", "(c) galaxies, real space", "(d)")):
        a.text(0.03, 0.95, lab, transform=a.transAxes, ha="left", va="top", fontsize=11, color=ST.INK)
    fig.align_ylabels(ax[:, 0]); fig.align_ylabels(ax[:, 1])
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.095, top=0.985, wspace=0.3, hspace=0.08)
    for ext in ("png", "pdf"):
        out = FM.FIG / f"abacus_pgd_prd_real.{ext}"
        fig.savefig(out, dpi=200 if ext == "png" else None)
        log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "prd_fig":
    prd_fig()
