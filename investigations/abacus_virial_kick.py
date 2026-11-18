"""REALISTIC_HALO_MODEL 7.56, proposal 1 tested: the virial kick from the PM's own potential well.

Every particle of our forward gets a line-of-sight Gaussian width
    sigma_i = alpha sqrt(max(Phi_R(x_i) - Phi(x_i), 0) / 3),
Phi the potential of OUR evolved density (grad^2 Phi = delta), Phi_R its R Mpc/h Gaussian smoothing: the depth of the well the
particle sits in, the virial estimate of the 1D orbital dispersion it should have but does not. The kick is applied as the
expectation (per-particle LOS Gaussian, binned in sigma, one deposit per bin, kernel per bin in Fourier space -- the
abacus_fog_oos machinery), on top of the PM's own redshift-space displacement, and the result is compared with Abacus's
redshift-space matter (the 3% subsample) per shell to k = 1.5: r(k), the power ratio, the quadrupole ratio.

    AV_RES=256|512 python abacus_virial_kick.py matter PH     -> results/abacus_virial_kick_matter_ph{PH}{RTAG}.json
Env: VK_R ("4,8,16" Mpc/h), VK_ALPHA ("0,0.4,0.5,0.6,0.7,0.8,0.9,1,1.2"), FM_NB (100 bins).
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
RS = [float(v) for v in os.environ.get("VK_R", "4,8,16").split(",") if v]
ALPHAS = [float(v) for v in os.environ.get("VK_ALPHA", "0,0.4,0.5,0.6,0.7,0.8,0.9,1,1.2").split(",") if v]
NB = FM.NB
log = AV.log


def matter(ph):
    import jax
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    pos, vel, _ = MT.subsample(ph)
    n_sub = len(pos)
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    N = st["s"].shape[0]
    m2 = MT.Modes2()
    sel_idx = jnp.asarray(onp.nonzero(m2.sel.reshape(-1))[0])
    kzs = jnp.asarray(m2.kz)
    al = jnp.asarray(onp.array(ALPHAS))
    dep = lambda p: deposit_plain(p, jnp.ones((p.shape[0], 1)), RES, BOX, worder=AV.WORDER)
    fk = lambda d: jnp.fft.rfftn(d).reshape(-1)[sel_idx] / RES ** 3
    # Abacus, redshift space (the target)
    xA = jnp.asarray(pos, jnp.float64)
    sA = xA.at[:, 2].set((xA[:, 2] + jnp.asarray(vel[:, 2], jnp.float64) * AV.RSD_FAC) % BOX)
    del xA
    dA = dep(sA)
    fA = onp.asarray(fk(dA / dA.mean() - 1.0))
    del dA, sA
    # our potential well depth at each of our particles
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX
    del q
    sF = jnp.asarray(st["s"], jnp.float64)
    dF = dep(xF)
    kx, ky, kz = AV.kgrid()
    k2 = jnp.asarray(kx ** 2 + ky ** 2 + kz ** 2)
    dk = jnp.fft.rfftn(dF / dF.mean() - 1.0)
    phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0)
    phi = jnp.fft.irfftn(phi_k, s=(RES,) * 3)
    del dF, dk
    log(f"[ph{ph}] RES {RES}: {N} particles, Abacus subsample {n_sub}; potential ready  ({time.time() - t0:.0f}s)")
    out = dict(ph=ph, res=RES, edges=MT.EDGES2.tolist(), alphas=ALPHAS, R=RS, results={})
    e = MT.EDGES2
    for R in RS:
        phi_R = jnp.fft.irfftn(phi_k * jnp.exp(-0.5 * k2 * R ** 2), s=(RES,) * 3)
        depth = onp.asarray(FO.gather_gpu(phi_R - phi, xF, jnp))
        del phi_R
        s_i = onp.sqrt(onp.maximum(depth, 0.0) / 3.0)                      # the virial 1D width at alpha = 1
        pos_frac = float((s_i > 0.02).mean())
        lo, hi = 0.02, float(s_i.max())
        edges = onp.geomspace(lo, hi * 1.0001, NB + 1)
        b = onp.where(s_i > lo, onp.clip(onp.searchsorted(edges, s_i, side="right") - 1, 0, NB - 1), -1)   # -1: no kick
        order = onp.argsort(b, kind="stable")
        counts = onp.bincount(b + 1, minlength=NB + 1)
        starts = onp.concatenate([[0], onp.cumsum(counts)])
        gb = onp.zeros(NB + 1)
        gb[1:] = onp.sqrt(onp.bincount(onp.maximum(b, 0), s_i ** 2, NB) / onp.maximum(onp.bincount(onp.maximum(b, 0), minlength=NB), 1))
        S = jnp.zeros((len(ALPHAS), int(m2.sel.sum())), jnp.complex128)
        for i in range(NB + 1):
            idx = order[starts[i]:starts[i + 1]]
            if len(idx) == 0:
                continue
            m_ = -(-len(idx) // FO.PAD) * FO.PAD
            idd = jnp.asarray(onp.pad(idx, (0, m_ - len(idx))))
            wm = jnp.asarray(onp.pad(onp.ones(len(idx)), (0, m_ - len(idx))))
            Z = fk(deposit_plain(sF[idd], wm[:, None], RES, BOX, worder=AV.WORDER))
            K = jnp.exp(-0.5 * (kzs[None, :] * al[:, None] * float(gb[i])) ** 2)
            S = S + K * Z[None]
        S = onp.asarray(S) * (RES ** 3 / N)                                      # counts -> 1 + delta; the mean drops out at k > 0
        res_R = dict(frac_kicked=pos_frac, sigma_median_kicked=float(onp.median(s_i[s_i > lo])),
                     sigma_p90=float(onp.percentile(s_i, 90)), alphas={})
        log(f"[ph{ph}] R = {R:g}: {pos_frac:.2f} of particles in a well, median width {res_R['sigma_median_kicked']:.2f}, "
            f"90% {res_R['sigma_p90']:.2f} Mpc/h (alpha = 1)  ({time.time() - t0:.0f}s)")
        log("   shells      " + " ".join(f"{a:g}-{b_:g}" for a, b_ in zip(e[:-1], e[1:])))
        for j, a_ in enumerate(ALPHAS):
            sh = MT.shells_of(fA, S[j], m2, m2.L2)
            shot_a = sh["ctsc"] / n_sub
            shot_b = sh["ctsc"] / N
            r = sh["X"] / onp.sqrt(sh["Pa"] * sh["Pb"])
            ratio = (sh["Pb"] - shot_b) / (sh["Pa"] - shot_a)
            q2 = 5 * sh["Pb2"] / (sh["Pb"] - shot_b) - 5 * sh["Pa2"] / (sh["Pa"] - shot_a)
            res_R["alphas"][f"{a_:g}"] = dict(r=r.tolist(), P_ratio=ratio.tolist(), dP2_over_P0=q2.tolist())
            log(f"   alpha {a_:3g}: r   " + " ".join(f"{v:.3f}" for v in r))
            log(f"              P/PA " + " ".join(f"{v:.3f}" for v in ratio))
            log(f"              dP2  " + " ".join(f"{v:+.3f}" for v in q2))
        out["results"][f"{R:g}"] = res_R
        (ROOT / "results" / f"abacus_virial_kick_matter_ph{ph}{RTAG}.json").write_text(json.dumps(out, indent=1))
    log(f"-> results/abacus_virial_kick_matter_ph{ph}{RTAG}.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__" and sys.argv[1] == "matter":
    matter(sys.argv[2])


def figs():
    """figures/abacus_virial_kick.png: r, the redshift-space power ratio and the quadrupole difference vs k, 1x and 2x, no kick vs
    the calibrated kick (R = 4 dx, alpha 0.6), with the real-space power ratio of abacus_matter_trust for reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FM._style(plt)
    mt = json.loads((ROOT / "results" / "abacus_matter_trust.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9))
    for res_, rtag, R, col in ((256, "", "8", FM.C_HEFT), (512, "_r512", "4", FM.C_L)):
        f = ROOT / "results" / f"abacus_virial_kick_matter_ph3001{rtag}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        e = onp.array(d["edges"])
        kc = onp.sqrt(e[:-1] * e[1:])
        none, kick = d["results"][R]["alphas"]["0"], d["results"][R]["alphas"]["0.6"]
        lab = f"{res_}^3 (dx {BOX / res_:.2f})"
        for a, key, name in zip(ax, ("r", "P_ratio", "dP2_over_P0"), ("r(k)", "P_ours / P_Abacus", "(P2/P0)_ours - (P2/P0)_Abacus")):
            a.semilogx(kc, none[key], ":", marker="o", ms=3.5, lw=1.8, color=col, label=f"{lab}: no kick")
            a.semilogx(kc, kick[key], "-", marker="o", ms=3.5, lw=2.2, color=col, label=f"{lab}: virial kick, R = {R} Mpc/h, alpha 0.6")
            a.set_ylabel(name)
        rs = mt[str(res_)]["real"]
        ax[1].semilogx(onp.sqrt(onp.array(mt[str(res_)]["edges"])[:-1] * onp.array(mt[str(res_)]["edges"])[1:]), rs["P_ratio"], "--",
                       lw=1.4, color=col, label=f"{lab}: real-space ratio (9 boxes)")
    for a in ax:
        a.axvline(0.5, color=FM.GRID, lw=1, ls="--")
        a.grid(True, color=FM.GRID, lw=0.5)
        a.set_xlabel("k [h/Mpc]")
    ax[1].axhline(1, color="#c3c2b7", lw=1)
    ax[2].axhline(0, color="#c3c2b7", lw=1)
    ax[0].set_ylim(0.82, 1.005)
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Our redshift-space matter vs Abacus's own particles (ph3001, z = 0.2): each particle smeared along the LOS by "
                 "alpha sqrt(depth of its PM potential well / 3)", fontsize=10)
    fig.tight_layout()
    out = FM.FIG / "abacus_virial_kick.png"
    fig.savefig(out, dpi=140)
    log(f"-> {out}")


if __name__ == "__main__" and sys.argv[1] == "figs":
    figs()
