"""Which line-of-sight velocity is our forward missing, and where? (REALISTIC_HALO_MODEL 7.56)

For every particle of Abacus's 3% subsample we know the exact Lagrangian point q (unpacked PID) and the true LOS displacement
D_A = v_z / (aH). Our forward gives D_F(q) = s_z - x_z on its own Lagrangian lattice; gathered at q, the residual
D_A - D_F is the velocity the PM does not have. Its mean and RMS, binned by proxies of the local state, say what a
per-particle dispersion model must supply and which proxy predicts it:
  * p_L = delta_L^R(q), R = 3 Mpc/h (LPT level; what the 7.53-7.55 width uses),
  * p_E = ln(1 + delta) of the evolved density at the particle (R = 2),
  * s_PM = the PM's OWN local LOS velocity dispersion: the spread of D_F among our particles in a 2 Mpc/h neighbourhood
    (the second moment of the PM's momentum deposit -- the forward's own estimate of its missing dispersion),
  * phi = the depth of the PM potential well: Phi smoothed at 8 Mpc/h minus Phi at the particle (virial: sigma_1D^2 ~ depth/3).

    AV_RES=256|512 python abacus_missing_velocity.py PH    -> results/abacus_missing_velocity_ph{PH}{RTAG}.json (+ a table)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as onp
import scipy.fft as sfft
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abacus_tracer_validation as AV          # noqa: E402
import abacus_evolved_ops as AEO               # noqa: E402
import abacus_fog_mass as FM                   # noqa: E402
import abacus_matter_trust as MT               # noqa: E402

RES, BOX, DX, RTAG = AV.RES, AV.BOX, AV.DX, AV.RTAG
ROOT = FM.ROOT
log = AV.log
NBIN = 14


def smooth(f, R):
    kx, ky, kz = AV.kgrid()
    return sfft.irfftn(sfft.rfftn(f, workers=16) * onp.exp(-0.5 * (kx ** 2 + ky ** 2 + kz ** 2) * R ** 2), s=f.shape, workers=16)


def gather(grid, pos):
    return map_coordinates(grid, (pos / DX).T, order=1, mode="grid-wrap")


def main(ph):
    from hyppm.inference.heft_rsd_forward import build_q_grid
    t0 = time.time()
    pos, vel, lq = MT.subsample(ph)
    stride = int(os.environ.get("MV_STRIDE", 1))                   # every stride-th subsample particle (memory at 512^3)
    pos, vel, lq = pos[::stride], vel[::stride], lq[::stride]
    dA = vel[:, 2].astype(onp.float64) * AV.RSD_FAC
    del vel
    st = onp.load(AEO.OUT2 / f"ph{ph}_state{RTAG}.npz")
    meta = json.loads(str(st["meta"]))
    q = onp.asarray(build_q_grid(RES, BOX)).reshape(-1, 3)
    x = (q + st["psi_ev"].astype(onp.float64)) % BOX
    dF = (st["s"][:, 2].astype(onp.float64) - x[:, 2] + 0.5 * BOX) % BOX - 0.5 * BOX          # our LOS displacement per lattice point
    log(f"[ph{ph}] RES {RES}: {len(dA)} Abacus particles; D_A rms {dA.std():.3f}, D_F rms {dF.std():.3f} Mpc/h  ({time.time() - t0:.0f}s)")
    dF_at = gather(dF.reshape((RES,) * 3), lq)
    r = dA - dF_at
    log(f"  residual D_A - D_F(q): mean {r.mean():+.4f}, rms {r.std():.3f}; corr(D_A, D_F) {onp.corrcoef(dA, dF_at)[0, 1]:.4f}  "
        f"({time.time() - t0:.0f}s)")
    # proxies
    dLz = st["dL"].astype(onp.float64) * meta["D_z"]
    pL = gather(smooth(dLz, FM.R_L), lq)
    cnt = FM.cic_np(pos, onp.ones((len(pos), 1)), 0.0)[0].reshape((RES,) * 3)
    pE = onp.log1p(onp.maximum(gather(smooth(cnt / cnt.mean() - 1.0, FM.R_E), pos), -0.999))
    del cnt
    # the PM's own local dispersion of D_F (second moment of its momentum deposit), 2 Mpc/h
    W = FM.cic_np(x, onp.stack([onp.ones(len(x)), dF, dF ** 2], 1), 0.0)
    n = smooth(W[0].reshape((RES,) * 3), 2.0)
    m1 = smooth(W[1].reshape((RES,) * 3), 2.0) / onp.maximum(n, 1e-3)
    m2 = smooth(W[2].reshape((RES,) * 3), 2.0) / onp.maximum(n, 1e-3)
    sPM = gather(onp.sqrt(onp.maximum(m2 - m1 ** 2, 0.0)), pos)
    del W, n, m1, m2
    # the PM potential depth: grad^2 phi = delta (DISCO-DJ normalisation, comoving), from our evolved density at x
    kx, ky, kz = AV.kgrid()
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    dens = FM.cic_np(x, onp.ones((len(x), 1)), 0.0)[0].reshape((RES,) * 3)
    dk = sfft.rfftn(dens / dens.mean() - 1.0, workers=16)
    phi = sfft.irfftn(onp.where(k2 > 0, -dk / onp.where(k2 > 0, k2, 1.0), 0.0), s=dens.shape, workers=16)
    depth = gather(smooth(phi, 8.0) - phi, pos)
    del dens, dk, phi, x
    log(f"[ph{ph}] proxies ready  ({time.time() - t0:.0f}s)")
    out = dict(ph=ph, res=RES, n=int(len(dA)), rms_A=float(dA.std()), rms_F=float(dF_at.std()), rms_resid=float(r.std()),
               mean_resid=float(r.mean()), corr=float(onp.corrcoef(dA, dF_at)[0, 1]), bins={})
    fit = dict(L3=(0.15 if RES == 512 else 0.2, 1.5))
    for name, p in (("L3", pL), ("E2", pE), ("sPM", sPM), ("phi_depth", depth)):
        qs = onp.quantile(p, onp.linspace(0, 1, NBIN + 1))
        qs[-1] += 1e-9
        ib = onp.clip(onp.searchsorted(qs, p, side="right") - 1, 0, NBIN - 1)
        cnt_ = onp.bincount(ib, minlength=NBIN).astype(float)
        pm = onp.bincount(ib, p, NBIN) / cnt_
        rm = onp.bincount(ib, r, NBIN) / cnt_
        rr = onp.sqrt(onp.bincount(ib, r ** 2, NBIN) / cnt_ - rm ** 2)
        aA = onp.sqrt(onp.bincount(ib, dA ** 2, NBIN) / cnt_)
        aF = onp.sqrt(onp.bincount(ib, dF_at ** 2, NBIN) / cnt_)
        cc = (onp.bincount(ib, dA * dF_at, NBIN) / cnt_) / (aA * aF)                 # per-bin correlation (means ~0)
        slope = cc * aA / aF                                                           # regression of D_A on D_F
        noise = onp.sqrt(onp.maximum(aA ** 2 - (slope * aF) ** 2, 0.0))               # the part uncorrelated with ours
        row = dict(p=pm.tolist(), frac=(cnt_ / cnt_.sum()).tolist(), resid_mean=rm.tolist(), resid_rms=rr.tolist(),
                   rms_A=aA.tolist(), rms_F=aF.tolist(), corr=cc.tolist(), slope=slope.tolist(), noise_rms=noise.tolist())
        if name == "L3":
            s1, b = fit["L3"]
            row["sigma_fit_7p55"] = (s1 * onp.exp(b * pm)).tolist()
        if name == "phi_depth":
            row["virial_sqrt_depth_over_3"] = onp.sqrt(onp.maximum(pm, 0) / 3.0).tolist()
        out["bins"][name] = row
        log(f"  by {name:9s}: p      " + " ".join(f"{v:7.2f}" for v in pm))
        log(f"  {'':12s} resid rms  " + " ".join(f"{v:7.3f}" for v in rr) + "   (mean " + " ".join(f"{v:+.2f}" for v in rm) + ")")
        log(f"  {'':12s} rms D_A    " + " ".join(f"{v:7.3f}" for v in aA))
        log(f"  {'':12s} rms D_F    " + " ".join(f"{v:7.3f}" for v in aF))
        log(f"  {'':12s} corr/slope " + " ".join(f"{c:.2f}/{sl:.2f}" for c, sl in zip(cc, slope)))
        log(f"  {'':12s} noise rms  " + " ".join(f"{v:7.3f}" for v in noise))
        if name == "L3":
            log(f"  {'':12s} 7.55 width " + " ".join(f"{v:7.3f}" for v in row["sigma_fit_7p55"]))
        if name == "phi_depth":
            log(f"  {'':12s} sqrt(d/3)  " + " ".join(f"{v:7.3f}" for v in row["virial_sqrt_depth_over_3"]))
    (ROOT / "results" / f"abacus_missing_velocity_ph{ph}{RTAG}.json").write_text(json.dumps(out, indent=1))
    log(f"-> results/abacus_missing_velocity_ph{ph}{RTAG}.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "3001")
