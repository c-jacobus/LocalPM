"""Where does OUR forward stop matching Abacus, and how much of the galaxy residual is the forward's? (REALISTIC_HALO_MODEL 7.56)

Abacus's own particles: the 3% subsample A (halo + field files; positions, velocities, and the Lagrangian position unpacked
from the PID), ~155M particles per small box, shot noise 1/n = 0.8 (Mpc/h)^3 -- negligible against P_m to k = 1.5.

    python abacus_matter_trust.py box PH     (AV_RES=256|512)
        -> $OUT3/ph{PH}_matter{RTAG}.npz   our matter (x = q + psi_ev; s = redshift space) vs Abacus's, per shell to k = 1.5:
                                           P, cross, quadrupoles, shot noise -- r_mm(k), the power ratio, the P2/P0 difference
        -> $OUT3/ph{PH}_oracle{RTAG}.npz   the channels of abacus_fog_oos.box built on ABACUS'S particles: the same HEFT
                                           operators of delta_L (gathered at each particle's exact Lagrangian position),
                                           deposited at Abacus's redshift-space positions, with the same width models.
                                           `FO_SRC=oracle python abacus_fog_oos.py fit ...` scores them like ours.
    python abacus_matter_trust.py table      -> results/abacus_matter_trust.json, pooled over boxes, both resolutions present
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

RES, BOX, DX, RTAG = AV.RES, AV.BOX, AV.DX, AV.RTAG
ROOT, OUT3 = FM.ROOT, FM.OUT3
EDGES2 = onp.array([0.0126, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5])
log = AV.log


def subsample(ph):
    """Abacus subsample A of box ph: positions, velocities (km/s), Lagrangian positions, all shifted into [0, BOX)."""
    from abacusnbody.data.read_abacus import read_asdf
    base = f"{AV.ABA}/small/AbacusSummit_small_c000_ph{ph}/halos/z{AV.Z:.3f}"
    pos, vel, lq = [], [], []
    for kind in ("halo", "field"):
        t = read_asdf(f"{base}/{kind}_rv_A/{kind}_rv_A_000.asdf", load=["pos", "vel"], verbose=False)
        pos.append(onp.asarray(t["pos"], onp.float32))
        vel.append(onp.asarray(t["vel"], onp.float32))
        t = read_asdf(f"{base}/{kind}_pid_A/{kind}_pid_A_000.asdf", load=["lagr_pos"], verbose=False)
        lq.append(onp.asarray(t["lagr_pos"], onp.float32))
    pos = (onp.concatenate(pos) + 0.5 * BOX) % BOX
    lq = (onp.concatenate(lq) + 0.5 * BOX) % BOX
    return pos, onp.concatenate(vel), lq


def shells_of(fk_a, fk_b, md, L2):
    """Per-shell sums over EDGES2 for two fields' selected modes: P_a, P_b, cross, P2_a, P2_b (Legendre-weighted)."""
    nb = len(EDGES2) - 1
    ib = onp.digitize(md.k, EDGES2) - 1
    ok = (ib >= 0) & (ib < nb)
    bc = lambda v: onp.bincount(ib[ok], (md.w * v)[ok], nb)
    return dict(Pa=bc(abs(fk_a) ** 2), Pb=bc(abs(fk_b) ** 2), X=bc((fk_a * fk_b.conj()).real),
                Pa2=bc(abs(fk_a) ** 2 * L2), Pb2=bc(abs(fk_b) ** 2 * L2), ctsc=bc(md.ctsc), n=bc(onp.ones_like(md.k)))


class Modes2:
    """abacus_fog_mass.Modes' bookkeeping with the wider k range of this test (to k = 1.5)."""

    def __init__(self):
        kx, ky, kz = AV.kgrid()
        kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
        wH = onp.full(kz.shape[-1], 2.0)
        wH[0] = 1.0
        wH[-1] = 1.0
        wH = onp.broadcast_to(wH[None, None, :], kmag.shape)
        self.sel = (kmag > 0) & (kmag <= EDGES2[-1])
        self.k = kmag[self.sel]
        self.w = wH[self.sel]
        s2 = lambda k: onp.sin(0.5 * k * DX) ** 2
        cic = lambda k: 1 - 2.0 / 3.0 * s2(k)
        self.ctsc = (cic(kx) * cic(ky) * cic(kz))[self.sel]
        self.kz = onp.broadcast_to(kz, kmag.shape)[self.sel]
        self.L2 = 0.5 * (3 * (self.kz / self.k) ** 2 - 1)


def box(ph):
    import jax
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    OUT3.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pos, vel, lq = subsample(ph)
    n_sub = len(pos)
    log(f"[ph{ph}] RES {RES}: Abacus subsample {n_sub} particles  ({time.time() - t0:.0f}s)")
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    N = st["s"].shape[0]
    m2 = Modes2()
    sel_idx = jnp.asarray(onp.nonzero(m2.sel.reshape(-1))[0])
    dep = lambda p: deposit_plain(p, jnp.ones((p.shape[0], 1)), RES, BOX, worder=AV.WORDER)
    fk = lambda d: onp.asarray(jnp.fft.rfftn(d / d.mean() - 1.0).reshape(-1)[sel_idx]) / RES ** 3
    xA = jnp.asarray(pos, jnp.float64)
    sA = xA.at[:, 2].set((xA[:, 2] + jnp.asarray(vel[:, 2], jnp.float64) * AV.RSD_FAC) % BOX)
    q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
    xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX
    del q
    sF = jnp.asarray(st["s"], jnp.float64)
    dA_x = dep(xA)
    out = dict(edges=EDGES2, n_sub=n_sub, N_F=N, k=m2.k)
    for space, (a, b) in (("real", (dA_x, dep(xF))), ("rsd", (dep(sA), dep(sF)))):
        fa, fb = fk(a), fk(b)
        for key, v in shells_of(fa, fb, m2, m2.L2).items():
            out[f"{space}_{key}"] = v
        sh = out[f"{space}_Pa"], out[f"{space}_Pb"], out[f"{space}_X"]
        r = sh[2] / onp.sqrt(sh[0] * sh[1])
        log(f"  {space}: r_mm " + " ".join(f"{v:.3f}" for v in r) + " | P_ours/P_abacus " + " ".join(f"{v:.3f}" for v in sh[1] / sh[0]))
    del sF, xF
    onp.savez(OUT3 / f"ph{ph}_matter{RTAG}.npz", meta=json.dumps(dict(ph=ph, res=RES)), **out)
    log(f"[ph{ph}] matter statistics saved  ({time.time() - t0:.0f}s)")
    if os.environ.get("FM_ORACLE", "1") == "0":
        return
    # ---- the oracle: our galaxy layer on Abacus's own particles
    z, cached = FO.targets(ph)
    md = FM.Modes(z)
    kx, ky, kz = AV.kgrid()
    kv = [jnp.asarray(k) for k in (kx, ky, kz)]
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    W = jnp.asarray(AEO._filter(onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2), "lam"))
    psi_za = jnp.asarray(st["psi_za"], jnp.float64).reshape((RES,) * 3 + (3,))
    Og = FO.heft_ops_gpu(psi_za, W, kv, k2, jnp).reshape((RES,) * 3 + (5,))
    del psi_za
    lqd = jnp.asarray(lq, jnp.float64)
    Od = jnp.stack([FO.gather_gpu(Og[..., n], lqd, jnp) for n in range(5)], 1)       # (n_sub, 5) at the exact q
    del Og
    gs = lambda f, R: jnp.fft.irfftn(jnp.fft.rfftn(f) * jnp.exp(-0.5 * k2 * R ** 2), s=(RES,) * 3)
    dLz = jnp.asarray(st["dL"], jnp.float64) * meta["D_z"]
    prox = {f"L{FM.R_L:g}": onp.asarray(FO.gather_gpu(gs(dLz, FM.R_L), lqd, jnp))}
    del dLz, lqd
    dE = gs(dA_x / dA_x.mean() - 1.0, FM.R_E)
    prox[f"E{FM.R_E:g}"] = onp.asarray(jnp.log1p(jnp.maximum(FO.gather_gpu(dE, xA, jnp), -0.999)))
    del dE, dA_x, xA
    log(f"[ph{ph}] oracle operators and proxies at Abacus's particles  ({time.time() - t0:.0f}s)")
    sd = sA
    sel_g = jnp.asarray(onp.nonzero(md.sel.reshape(-1))[0])
    kzs = jnp.asarray(md.kz)
    sig = jnp.asarray(onp.array(FO.SIG))
    to_sel = lambda D: jnp.stack([jnp.fft.rfftn(D[n]).reshape(-1)[sel_g] for n in range(5)]) / RES ** 3

    def dep5(idx):
        n = len(idx)
        m_ = -(-n // FO.PAD) * FO.PAD
        idd = jnp.asarray(onp.pad(idx, (0, m_ - n)))
        wm = jnp.asarray(onp.pad(onp.ones(n), (0, m_ - n)))
        p, w = sd[idd], Od[idd] * wm[:, None]
        return jnp.stack([deposit_plain(p, w[:, n_][:, None], RES, BOX, worder=AV.WORDER) for n_ in range(5)])

    C = onp.asarray(to_sel(dep5(onp.arange(n_sub))))
    fo = OUT3 / f"ph{ph}_oracle{RTAG}.npz"
    oo = {k: v for k, v in onp.load(fo).items() if k.startswith("S_")} if fo.exists() else {}
    oo.update(k=md.k, kz=md.kz, w=md.w, ctsc=md.ctsc, C=C, edges=AV.EDGES, sig=onp.array(FO.SIG))
    for t in FO.TARGETS:
        oo[t] = md.T[t]
        oo["N_" + t] = md.N[t]
    for pk, p in prox.items():
        for form, v in [("exp", bt) for bt in FO.BETAS[pk[0]]] + [("cap", cv) for cv in FO.CAPS[pk[0]]]:
            name = FM.model_name(pk, form, v)
            if "S_" + name in oo:
                continue
            g = FM.g_of(p, v, form)
            lo, hi = max(float(g.min()), 0.02), float(g.max())
            edges = onp.geomspace(lo, hi * 1.0001, FO.NB + 1)
            b = onp.clip(onp.searchsorted(edges, g, side="right") - 1, 0, FO.NB - 1)
            gb = onp.sqrt(onp.bincount(b, g ** 2, FO.NB) / onp.maximum(onp.bincount(b, minlength=FO.NB), 1))
            order = onp.argsort(b, kind="stable")
            starts = onp.concatenate([[0], onp.cumsum(onp.bincount(b, minlength=FO.NB))])
            S = jnp.zeros((len(FO.SIG), 5, int(md.sel.sum())), jnp.complex128)
            for i in range(FO.NB):
                idx = order[starts[i]:starts[i + 1]]
                if len(idx) == 0:
                    continue
                Zs = to_sel(dep5(idx))
                K = jnp.exp(-0.5 * (kzs[None, :] * sig[:, None] * float(gb[i])) ** 2)
                S = S + K[:, None, :] * Zs[None]
            oo["S_" + name] = onp.asarray(S).astype(onp.complex64)
            del S
            log(f"[ph{ph}] oracle {name}: g range {lo:.3f}..{hi:.2f}  ({time.time() - t0:.0f}s)")
    onp.savez(fo, meta=json.dumps(dict(ph=ph, res=RES, source="abacus subsample A", n_sub=n_sub)), **oo)
    log(f"[ph{ph}] saved {fo} ({sum(k.startswith('S_') for k in oo)} width models)  ({time.time() - t0:.0f}s)")


def table():
    res = {}
    for rtag, res_ in (("", 256), ("_r512", 512)):
        files = sorted(OUT3.glob(f"ph*_matter{rtag}.npz"))
        if not files:
            continue
        zs = [onp.load(f) for f in files]
        e = zs[0]["edges"]
        out = dict(boxes=[json.loads(str(z["meta"]))["ph"] for z in zs], edges=e.tolist())
        for space in ("real", "rsd"):
            pooled = {key: sum(z[f"{space}_{key}"] for z in zs) for key in ("Pa", "Pb", "X", "Pa2", "Pb2", "ctsc", "n")}
            shot_a = pooled["ctsc"] * onp.mean([1.0 / float(z["n_sub"]) for z in zs])
            shot_b = pooled["ctsc"] * onp.mean([1.0 / float(z["N_F"]) for z in zs])
            r = pooled["X"] / onp.sqrt(pooled["Pa"] * pooled["Pb"])
            ratio = (pooled["Pb"] - shot_b) / (pooled["Pa"] - shot_a)
            q2 = 5 * pooled["Pb2"] / (pooled["Pb"] - shot_b) - 5 * pooled["Pa2"] / (pooled["Pa"] - shot_a)
            per = onp.array([z[f"{space}_X"] / onp.sqrt(z[f"{space}_Pa"] * z[f"{space}_Pb"]) for z in zs])
            out[space] = dict(r=r.tolist(), r_scatter=(per.std(0) / onp.sqrt(len(zs))).tolist(), P_ratio=ratio.tolist(),
                              dP2_over_P0=q2.tolist())
            log(f"RES {res_} {space:4s}: shells " + " ".join(f"{a:g}-{b:g}" for a, b in zip(e[:-1], e[1:])))
            log(f"   r_mm        " + " ".join(f"{v:.3f}" for v in r))
            log(f"   P_ours/P_ab " + " ".join(f"{v:.3f}" for v in ratio))
            log(f"   dP2/P0      " + " ".join(f"{v:+.3f}" for v in q2))
        res[str(res_)] = out
    (ROOT / "results" / "abacus_matter_trust.json").write_text(json.dumps(res, indent=1))
    log("-> results/abacus_matter_trust.json")


if __name__ == "__main__":
    if sys.argv[1] == "box":
        box(sys.argv[2])
    elif sys.argv[1] == "table":
        table()
    else:
        raise SystemExit(__doc__)
