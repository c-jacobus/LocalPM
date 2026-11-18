"""The S3 ladder's counterpart of abacus_pgd_test.real_gal (REALISTIC_HALO_MODEL 7.57 e), 2026-11-03: real-space galaxy statistics of
the 1x forward, 1x + PGD and the 2x forward against the HOD galaxies at their REAL-space positions, with the S3 ladder as the galaxy
model in place of HEFT. Channels: the ladder's three hat-combined collapse weights (abacus_pgd_test.ladder_weights, the production
path; AV.hats(3)) and O_1, deposited at the forward's real-space positions, coefficients fit in-box at k <= K_FIT (no FoG: real
space), exactly as real_gal fits HEFT. Same targets, modes, shells and statistics, so the two JSONs are read on the same axes.

The ladder is calibrated at dx = 1.95 only (7.55: "drops out" at 2x). For the 2x states its weights are computed on the 1x lattice
from the 1x state's delta_L (the same Abacus IC, Fourier-truncated) and each 2x particle takes 1/8 of its parent cell's weight (the
ladder's own prolongation rule, hs.prolong / 8^n); the 1x run saves them, the 2x run checks the lattices are ordered alike (the 2x
psi_ZA averaged over parent cells against the 1x psi_ZA) and reads them.

    AV_RES=256 python abacus_s3_real_gal.py 3001   -> results/abacus_pgd_real_gal_s3_ph3001.json  (+ the 1x hat weights in OUT3)
    AV_RES=512 python abacus_s3_real_gal.py 3001   -> results/abacus_pgd_real_gal_s3_ph3001_r512.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_pgd_test as PT                   # noqa: E402

AV, FM, FO, AEO = PT.AV, PT.FM, PT.FO, PT.AEO
RES, BOX, DX, RTAG, ROOT, log = PT.RES, PT.BOX, PT.DX, PT.RTAG, PT.ROOT, PT.log


def main(ph):
    import jax.numpy as jnp
    from hyppm.paint import deposit_plain
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    KL, KS, AL = [float(v) for v in os.environ.get("PG_SET", "0.35,1.6,0.1").split(",")]
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    M_, hx, hv, ps, pn, sp, sv, mp = AV.halo_catalog(ph)
    NBATCH = 1 if RES == 256 else 16                           # 2x: deposit in particle batches (the jupyter job's 57 GB host limit)

    def dep(p, w=None):
        p = onp.asarray(p); n = p.shape[0]; acc = None
        for lo in range(0, n, -(-n // NBATCH)):
            hi = min(n, lo + -(-n // NBATCH))
            pj = jnp.asarray(p[lo:hi], jnp.float64)
            wj = jnp.ones((hi - lo, 1)) if w is None else jnp.asarray(onp.asarray(w)[lo:hi], jnp.float64)[:, None]
            d = onp.asarray(deposit_plain(pj, wj, RES, BOX, worder=AV.WORDER))
            acc = d if acc is None else acc + d
            del pj, wj
        return acc
    z = {}
    for kind in ("sat", "bgs"):
        gx, _ = PT.hod_galaxies_both(kind, M_, hx, hv, ps, pn, sp, sv, seed=int(ph) * 7 + len(kind))
        z["T_" + kind] = dep(jnp.asarray(gx, jnp.float64))
    md = FM.Modes(z)
    log(f"[ph{ph}] RES {RES}: real-space HOD targets, {md.sel.sum()} modes  ({time.time() - t0:.0f}s)")
    wfile = FM.OUT3 / f"ph{ph}_s3_hatweights_r256.npy"
    if RES == 256:
        meta = json.loads(str(st["meta"]))
        Wl, _ = PT.ladder_weights(st, meta)
        Wh = (AV.hats(3) @ Wl).astype(onp.float32)                                # (3, N)
        onp.save(wfile, Wh); del Wl
    else:
        Wh1 = onp.load(wfile)
        n1 = round(Wh1.shape[1] ** (1 / 3)); f = RES // n1
        # lattice-order check: the 2x psi_ZA averaged over each parent cell against the 1x psi_ZA
        st1 = onp.load(AEO.OUT2 / f"ph{ph}_state.npz")
        a = st["psi_za"][:, 0].reshape(n1, f, n1, f, n1, f).mean(axis=(1, 3, 5)).reshape(-1)
        b = st1["psi_za"][:, 0]
        corr = float(onp.corrcoef(a, b)[0, 1])
        log(f"[ph{ph}] lattice-order check: corr(<psi_ZA,x 2x>_parent, psi_ZA,x 1x) = {corr:.5f}")
        assert corr > 0.99, "the 1x and 2x lattices are not ordered alike"
        del st1, a, b
        Wh = onp.stack([onp.repeat(onp.repeat(onp.repeat(w.reshape((n1,) * 3), f, 0), f, 1), f, 2).reshape(-1) / f ** 3 for w in Wh1]).astype(onp.float32)
        del Wh1
    log(f"[ph{ph}] ladder hat weights ready: totals " + " ".join(f"{v:.3e}" for v in Wh.sum(1)) + f"  ({time.time() - t0:.0f}s)")
    if RES == 256:
        q = jnp.asarray(build_q_grid(RES, BOX), jnp.float64).reshape(-1, 3)
        xF = (q + jnp.asarray(st["psi_ev"], jnp.float64)) % BOX; del q
    else:                                                       # float32 on the host: the deposit takes batches in float64
        q = onp.asarray(build_q_grid(RES, BOX), onp.float32).reshape(-1, 3)
        xF = onp.mod(q + st["psi_ev"].astype(onp.float32), onp.float32(BOX)); del q
    variants = {"forward": xF}
    if RES == 256:
        kx, ky, kz = AV.kgrid()
        kv = [jnp.asarray(k) for k in (kx, ky, kz)]
        k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
        m = jnp.asarray(dep(xF)); dk = jnp.fft.rfftn(m / m.mean() - 1.0); del m
        phi_k = jnp.where(k2 > 0, -dk / jnp.where(k2 > 0, k2, 1.0), 0.0); del dk
        psi_k = phi_k * jnp.where(k2 > 0, jnp.exp(-KL ** 2 / jnp.where(k2 > 0, k2, 1.0)), 0.0) * jnp.exp(-(k2 ** 2) / KS ** 4); del phi_k
        G = jnp.stack([FO.gather_gpu(jnp.fft.irfftn(1j * kj * psi_k, s=(RES,) * 3), xF, jnp) for kj in kv], 1); del psi_k
        variants["forward + PGD"] = (xF - AL * G) % BOX; del G
    e = AV.EDGES; nb = len(e) - 1
    bc = lambda v: onp.bincount(md.ib[md.ok], (md.w * v)[md.ok], nb)
    out = dict(ph=ph, res=RES, dx=DX, edges=e.tolist(), K_FIT=AV.K_FIT, pgd=[KL, KS, AL], model="S3 ladder (3 hats + O_1), real space",
               weights="1x lattice" + (" prolonged to 2x (1/8 per child)" if RES != 256 else ""), results={})
    for name, pos in variants.items():
        Gk = onp.stack([md.fk(dep(pos, Wh[n])) for n in range(3)] + [md.fk(dep(pos))])     # (4, n_sel)
        nch = Gk.shape[0]
        out["results"][name] = {}
        for t in FM.TARGETS:
            T = md.T[t]
            A_ = onp.array([[(md.fw * (Gk[i] * Gk[j].conj()).real).sum() for j in range(nch)] for i in range(nch)])
            b_ = onp.array([(md.fw * (Gk[i] * T.conj()).real).sum() for i in range(nch)])
            c = onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / nch * onp.eye(nch), b_)
            mdl = onp.einsum("n,nk->k", c, Gk)
            dat, mp_, x_, shot = bc(abs(T) ** 2), bc(abs(mdl) ** 2), bc((mdl * T.conj()).real), bc(md.ctsc / md.N[t])
            err = bc(abs(T - mdl) ** 2)
            r_ = dict(coef=c.tolist(), P_ratio=(mp_ / (dat - shot)).tolist(), r=(x_ / onp.sqrt(dat * mp_)).tolist(),
                      Perr_over_Pshot=(err / shot).tolist(), band=float(err[4:9].sum() / shot[4:9].sum()))
            out["results"][name][t] = r_
            log(f"   {name:14s} {t}: band {r_['band']:.3f} | P_mdl/P_dat " + " ".join(f"{v:.3f}" for v in r_["P_ratio"])
                + " | r " + " ".join(f"{v:.3f}" for v in r_["r"]))
    fo = ROOT / "results" / f"abacus_pgd_real_gal_s3_ph{ph}{RTAG}.json"
    fo.write_text(json.dumps(out, indent=1))
    log(f"-> {fo}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1])
