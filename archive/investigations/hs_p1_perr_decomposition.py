"""Push 1 -- how much of P_err is the TARGET's own sampling noise, and how much is model error?

Section 37.1 measured `P_err = 1725 (Mpc/h)^3` against `1/n_bar = 3335`, i.e. 38-52% of the noise
budget -- which corrects a premise the phase programme has carried for several sessions (that the
forward model contributes under 1%). But the H2 target was built with centrals drawn Bernoulli and
satellites drawn Poisson, so it is ONE sampled realisation and its own discreteness is inside
`P_err` by construction. No deterministic model can predict a Poisson draw.

So the target is built a second time as its EXPECTED field -- `N_cen(M)` deposited at each halo
centre as a fractional weight, and the satellites as a smooth NFW weight over a quadrature of
radii and directions rather than discrete draws -- and both are fitted with the same basis and
conventions. Then

    P_err(sampled) - P_err(expected)  =  the target's own sampling noise   (irreducible)
    P_err(expected)                   =  the forward model's actual error

This is blocking for S7: the likelihood cannot be written without knowing which part is
irreducible, and a single lumped `P_err` would double-count the shot noise.

It also settles an arithmetic oddity section 37.1 left open: `P_err = 1725` sits BELOW
`W^2/n_bar ~ 2870`, which should be impossible for a Poisson target against a deterministic model.
Either the target is sub-Poissonian (halo exclusion -- centrals are one per halo, and this sample
is 70% centrals) or a window convention differs between the two sides. The decomposition measures
the target's noise directly instead of inferring it, and `<W^2>` is computed per k-bin on the same
grid so the comparison is window-consistent.

Env: HS_REAL (default 2), HS_BARRIER (default sc), HS_NDIR (16), HS_NRAD (4).
"""
import json, os, sys, time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)

from hyppm.inference import heft_common as hc
import heft_operators as hops
import hs_seed
import hs_h2_hod_target as H2
from hs_s2_headtohead import (deposit, rfft_c, kgrid, hermitian_weight, band_balanced_weight,
                              RES, BOX, DX, CORE_LEVELS, LAM_FRAC, K_FIT, MOMENT)
from hs_c1_s1 import halo_table, periodic_mean

REAL = int(os.environ.get("HS_REAL", 2))
BAR = os.environ.get("HS_BARRIER", "sc").lower()
N_DIR = int(os.environ.get("HS_NDIR", 16))
N_RAD = int(os.environ.get("HS_NRAD", 4))
OUT = Path(__file__).resolve().parent.parent / "results"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
V = BOX ** 3
LAM_SMOOTH = 1e-3


def log(m):
    print(m, flush=True)


def fib_sphere(n):
    i = onp.arange(n) + 0.5
    phi = onp.arccos(1 - 2*i/n)
    th = onp.pi * (1 + 5 ** 0.5) * i
    return onp.stack([onp.cos(th)*onp.sin(phi), onp.sin(th)*onp.sin(phi), onp.cos(phi)], -1)


def rand_rot(n, rng):
    q = rng.normal(size=(n, 4)); q /= onp.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return onp.stack([
        onp.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
        onp.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
        onp.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], 1)


def nfw_quantile_radii(c, u):
    """r/R_vir at fixed quantiles u, per halo concentration c."""
    x = onp.logspace(-3, 0, 256)
    mu = lambda y: onp.log(1.0+y) - y/(1.0+y)
    out = onp.empty((c.size, u.size))
    key = onp.round(onp.log10(c), 2)
    for e in onp.unique(key):
        sel = key == e
        cc = 10.0 ** e
        f = mu(cc*x)/mu(cc)
        out[sel] = onp.interp(u, f, x)[None, :]
    return out


def main():
    t0 = time.time()
    log(f"=== Push 1: P_err decomposition, sampled vs expected target (seed {REAL}) ===\n")
    sealed = json.load(open(OUT / f"HS_H2_SEALED_TRUTH_real{REAL}.json"))
    h2 = json.load(open(OUT / f"HS_H2_HOD_TARGET_real{REAL}.json"))
    nbar = h2["n_bar"]; Pn = 1.0/nbar
    tbl = halo_table(hs_seed.load_fof(REAL), 30)
    M = tbl["mass"]
    nc, ns = H2.occupation(M, sealed["log_M_min"], sealed["sigma_logM"], sealed["log_M1"],
                           sealed["alpha"], sealed["kappa"])
    mem, off = tbl["members"], tbl["offsets"]
    qm = onp.stack(onp.unravel_index(mem, (RES, RES, RES)), axis=-1) * DX
    disp = onp.load(Path(f"/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/{REAL}")
                    / "disp_z0.0.npy").astype(onp.float64).reshape(-1, 3)
    x_com = periodic_mean((qm + disp[mem]) % BOX, onp.ones(mem.size), off, BOX)
    del qm, disp
    log(f"[halos] {M.size}; expected n_bar = {(nc.sum()+ns.sum())/V:.4e} "
        f"(sampled realisation had {nbar:.4e})")

    # ---- EXPECTED field: fractional centrals + smooth NFW satellites ----
    rng = onp.random.default_rng(99)
    dirs = fib_sphere(N_DIR)
    R = rand_rot(M.size, rng)                       # one random orientation per halo
    u = (onp.arange(N_RAD) + 0.5) / N_RAD
    rr = nfw_quantile_radii(H2.duffy_c(M), u) * H2.virial_radius(M)[:, None]
    pos = [x_com]; wts = [nc]
    for a in range(N_DIR):
        d = onp.einsum("hij,j->hi", R, dirs[a])     # rotated direction, per halo
        for b in range(N_RAD):
            pos.append((x_com + d * rr[:, b][:, None]) % BOX)
            wts.append(ns / (N_DIR * N_RAD))
    pos = onp.concatenate(pos); wts = onp.concatenate(wts)
    log(f"[expected] {pos.shape[0]:,} weighted points "
        f"({N_DIR} directions x {N_RAD} radial quantiles + centres)")
    raw = deposit(pos, wts)
    tot = float(wts.sum())
    t_exp = onp.asarray(raw)/(tot/RES**3) - 1.0
    del pos, wts, raw, x_com
    onp.save(CACHE / f"hod_expected_real{REAL}.npy", t_exp.astype(onp.float32))
    log(f"[expected] delta_g: mean {t_exp.mean():+.2e}, std {t_exp.std():.4f}  (cached)")
    t_smp = onp.load(CACHE / f"hod_target_real{REAL}_nbar{nbar:.1e}.npy").astype(onp.float64)
    log(f"[sampled ] delta_g: mean {t_smp.mean():+.2e}, std {t_smp.std():.4f}")

    # ---- shared basis and conventions ----
    tag = f"_real{REAL}_raw_pwhessian" + ("" if BAR == "smt" else f"_{BAR}")
    z = onp.load(CACHE / f"s2_ops_res{RES}_lam{LAM_FRAC}_{MOMENT}{tag}.npz")
    heft = list(hops.OPERATOR_NAMES); coll = [f"C{l}" for l in CORE_LEVELS]
    names = heft + coll
    ops = {n: rfft_c(z[f"H_{n}"]) for n in heft}
    ops.update({f"C{l}": rfft_c(z[f"C_{l}"]) for l in CORE_LEVELS})
    kmag = kgrid(); wH = hermitian_weight(kmag.shape)
    edges = onp.geomspace(2*onp.pi/BOX*0.999, onp.pi*RES/BOX*1.001, 25)
    wfit = band_balanced_weight(kmag, wH, edges)
    sel = (kmag > 0) & (kmag < K_FIT)
    kc = onp.sqrt(edges[:-1]*edges[1:]); nb = len(edges)-1
    idxb = onp.digitize(kmag.ravel(), edges)-1
    okb = (idxb >= 0) & (idxb < nb); ib = idxb[okb]; wb = wH.ravel()[okb]
    cnt = onp.bincount(ib, weights=wb, minlength=nb); norm = BOX**3/RES**6
    fm = sel.ravel()[okb]; wf = wfit.ravel()[okb][fm]
    F = [ops[n].ravel()[okb] for n in names]; N = len(names)
    A = onp.zeros((N, N))
    Gk = onp.zeros((nb, N, N))
    for i in range(N):
        for j in range(i, N):
            pr = onp.real(F[i]*onp.conj(F[j]))
            A[i, j] = A[j, i] = float(onp.sum(wf*pr[fm]))
            g = onp.bincount(ib, weights=wb*pr, minlength=nb)
            Gk[:, i, j] = g; Gk[:, j, i] = g
            del pr
    # TSC window per k-bin, for a window-consistent shot-noise comparison
    k1 = 2*onp.pi*onp.fft.fftfreq(RES, d=DX); kz = 2*onp.pi*onp.fft.rfftfreq(RES, d=DX)
    def sinc(x): return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x)/onp.where(x == 0, 1, x))
    W = (sinc(k1*DX/2)[:, None, None]*sinc(k1*DX/2)[None, :, None]
         * sinc(kz*DX/2)[None, None, :]) ** hc.WORDER
    W2 = onp.bincount(ib, weights=wb*(W.ravel()[okb]**2), minlength=nb)/onp.maximum(cnt, 1)
    del W

    res = {}
    for nm_, t in (("sampled", t_smp), ("expected", t_exp)):
        tk = rfft_c(t).ravel()[okb]
        Vv = onp.array([float(onp.sum(wf*onp.real(F[i]*onp.conj(tk))[fm])) for i in range(N)])
        Vk = onp.stack([onp.bincount(ib, weights=wb*onp.real(F[i]*onp.conj(tk)), minlength=nb)
                        for i in range(N)], axis=1)
        Sk = onp.bincount(ib, weights=wb*onp.abs(tk)**2, minlength=nb)
        Sf = float(onp.sum(wf*onp.abs(tk[fm])**2))
        ci = [names.index(c) for c in coll]
        Af = A.copy()
        D = onp.zeros((len(ci)-2, N))
        for r in range(len(ci)-2):
            D[r, ci[r]] = 1.0; D[r, ci[r+1]] = -2.0; D[r, ci[r+2]] = 1.0
        Af = Af + LAM_SMOOTH*onp.trace(Af)/N*(D.T@D)
        io = names.index("O_1")
        fr = [i for i in range(N) if i != io]
        b = onp.zeros(N); b[io] = 1.0
        b[fr] = onp.linalg.solve(Af[onp.ix_(fr, fr)], Vv[fr] - Af[onp.ix_(fr, [io])][:, 0])
        e = (onp.einsum("i,kij,j->k", b, Gk, b) - 2.0*(Vk @ b) + Sk)/onp.maximum(cnt, 1)*norm
        P = Sk/onp.maximum(cnt, 1)*norm
        res[nm_] = dict(P_err=e, P_tgt=P)
        log(f"[fit {nm_:>8s}] done")
        del tk, Vk, Sk
    del F, ops

    log(f"\n  1/n_bar = {Pn:.1f} (Mpc/h)^3\n")
    log(f"  {'k':>7s} {'P_err smp':>10s} {'P_err exp':>10s} {'noise=diff':>11s} "
        f"{'W^2/nbar':>10s} {'diff/W2n':>9s} {'model/(1/n)':>12s}")
    rows = []
    for kk in (0.20, 0.40, 0.62, 0.80, 1.00):
        i = int(onp.argmin(abs(kc-kk)))
        es, ee = res["sampled"]["P_err"][i], res["expected"]["P_err"][i]
        wn = W2[i]*Pn
        rows.append(dict(k=float(kc[i]), P_err_sampled=float(es), P_err_expected=float(ee),
                         noise=float(es-ee), W2_over_nbar=float(wn),
                         frac_model=float(ee/(es if es > 0 else 1))))
        log(f"  {kc[i]:>7.3f} {es:>10.1f} {ee:>10.1f} {es-ee:>11.1f} {wn:>10.1f} "
            f"{(es-ee)/wn:>9.3f} {ee/Pn:>11.1%}")

    i4 = int(onp.argmin(abs(kc-0.4)))
    es, ee = res["sampled"]["P_err"][i4], res["expected"]["P_err"][i4]
    frac = ee/es
    log(f"\n  At k = 0.4: of P_err = {es:.0f}, the target's own sampling noise is {es-ee:.0f} "
        f"({1-frac:.0%}) and the MODEL's error is {ee:.0f} ({frac:.0%}).")
    if frac < 0.25:
        v = ("MOSTLY SAMPLING NOISE -- the model is excellent, the r_W loss is small, and the "
             "phase premise survives with a galaxy-target footnote. S7 must use P_err(expected) "
             "plus an explicit shot-noise term, never the lumped value.")
    elif frac < 0.6:
        v = ("ROUGHLY HALF AND HALF -- the r_W loss is real and closing it is a genuine goal.")
    else:
        v = ("MOSTLY MODEL ERROR -- the phase programme's central premise does not hold for "
             "galaxy targets and the priority order changes.")
    log(f"  VERDICT: {v}")
    log(f"\n  On the W^2/n_bar oddity: the target's measured noise is "
        f"{(es-ee)/(W2[i4]*Pn):.3f} of Poisson, i.e. "
        f"{'SUB-Poissonian (halo exclusion, 70% centrals)' if (es-ee) < W2[i4]*Pn else 'at or above Poisson'}.")

    json.dump(dict(rows=rows, k=kc.tolist(), W2=W2.tolist(), one_over_nbar=Pn,
                   P_err_sampled=res["sampled"]["P_err"].tolist(),
                   P_err_expected=res["expected"]["P_err"].tolist(),
                   P_tgt_sampled=res["sampled"]["P_tgt"].tolist(),
                   P_tgt_expected=res["expected"]["P_tgt"].tolist(),
                   frac_model_k040=float(frac), verdict=v,
                   meta=dict(seed=REAL, barrier=BAR, n_dir=N_DIR, n_rad=N_RAD,
                             wall_seconds=time.time()-t0)),
              open(OUT / f"HS_P1_PERR_DECOMP_real{REAL}.json", "w"), indent=2, default=float)
    log(f"\n=== done in {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
