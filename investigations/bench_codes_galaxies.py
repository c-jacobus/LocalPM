"""The code audit (documentation/CODE_AUDIT_2026-11-02.md) extended to GALAXIES with HEFT (user, 2026-11-03: "the comparison vs other
forwards in DM and Galaxies with HEFT"). Same box and IC as the audit: Quijote fiducial #0, 1 Gpc/h, 512^3, z = 0, every code from the
shared linear field.

* Galaxy truth: a Zheng+07 HOD on Quijote's OWN haloes -- periodic FoF b = 0.2 on the z = 0 Gadget particles (the HC2 cache,
  collapse_roc.build_fof_catalog, lattice-ordered), haloes with >= N_MIN particles (m_p 6.57e11 Msun/h), centrals at the member mean
  (periodic), satellites on member particles; the two HOD shapes of abacus_tracer_validation (sat-rich, central-dominated) with
  log M_min solved for NBAR (default 1e-4 (h/Mpc)^3: M_min ~ 2-3e13, >= 30 particles -- the resolved regime of this lattice).
  Real space (no velocities).
* Galaxy model: HEFT, the 5 operators of abacus_fog_oos.heft_ops_gpu (1, delta, delta^2, s^2, lap delta of the shared IC's Zel'dovich
  field, sharp-k at k_Nyq / 2) carried by each code's OWN final particles (lattice order), CIC-deposited, coefficients fit in-box at
  k <= K_FIT = 0.4 against the truth galaxy field -- the 7.57 e procedure, per code.
* Matter: each code's particles vs the Gadget particles, the same CIC deposit (no deconvolution: the window cancels in the ratios).
Per shell: matter P / P_Q, 1 - r; galaxies P_model / (P_HOD - P_shot), 1 - r, P_err / P_shot.
    python bench_codes_galaxies.py   (GPU)  -> results/bench_codes_galaxies.json
Env: BG_POS_DIR (the codes' lattice-ordered positions, bench_codes_matched_ic.py with BENCH_POS_DIR), BG_NBAR, BG_NMIN, BG_ONLY (tags).
"""
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import chunk_hmc_mosaic as M

REPO = Path(__file__).resolve().parents[1]
RES, BOX = 512, 1000.0
DX = BOX / RES
MP = 2.7754e11 * 0.3175 * DX ** 3
NBAR = float(os.environ.get("BG_NBAR", 1e-4))
N_MIN = int(os.environ.get("BG_NMIN", 20))
K_FIT = 0.4
HODS = {"sat": (0.25, 0.55, 1.05), "bgs": (0.25, 1.30, 1.00)}        # abacus_tracer_validation.HODS
EDGES = onp.array([0.0063, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5])
POS = Path(os.environ.get("BG_POS_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes_gal/pos"))
QD = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
FOF = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_collapse/fof_group_id_quijote_true_res512_blink0.2.npy")
PSI1 = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/gp_grid_512.npy")
FORWARDS = {  # tag -> file; "quijote_oracle" = Gadget's own z = 0 particles carrying the same operators (the ceiling of HEFT here)
    "quijote_oracle": QD / "disp_z0.0.npy",
    "ours_prod_convf_c512": Path("/pscratch/sd/c/cjacobus/hyppm_runs/pp_phase0/state_fid512_base.npy"),
    "pmwd_m1_n16_nojit": POS / "pos_pmwd_m1_n16_nojit.npy", "pmwd_m1_n63": POS / "pos_pmwd_m1_n63.npy",
    "jaxpm_n64": POS / "pos_jaxpm_n64.npy",
    "fastpm_b1_n16": POS / "pos_fastpm_b1_n16.npy", "fastpm_b2_n10": POS / "pos_fastpm_b2_n10.npy",
    "fastpm_cola_b1_n16_lcdm": POS / "pos_fastpm_cola_b1_n16_lcdm.npy", "fastpm_cola_b2_n10_lcdm": POS / "pos_fastpm_cola_b2_n10_lcdm.npy",
    "map2map_zdep": POS / "pos_map2map_zdep.npy",
    "lnca_apex_20260806": Path("/pscratch/sd/c/cjacobus/hyppm_runs/bench_codes/lnca/test_sim_0_z0_0.npy"),
}
log = lambda *a: print(*a, flush=True)
q_lat = lambda: onp.stack(onp.meshgrid(*[onp.arange(RES, dtype=onp.float32) * DX] * 3, indexing="ij"), -1).reshape(-1, 3)


def load_pos(f):
    if f.name == "disp_z0.0.npy":
        return onp.mod(q_lat() + onp.load(f).reshape(-1, 3), onp.float32(BOX)).astype(onp.float32)
    a = onp.load(f, mmap_mode="r")
    a = onp.asarray(a[..., :3] if a.shape[-1] != 3 else a, onp.float32).reshape(-1, 3)
    return onp.mod(a, onp.float32(BOX))


def lattice_check(x, q):
    d = x[::997] - q[::997]; d -= BOX * onp.round(d / BOX)
    return float(onp.sqrt((d ** 2).sum(-1).mean()))


# ---------------------------------------------------------------- truth: particles, FoF haloes, HOD galaxies
t0 = time.time()
q = q_lat()
xT = onp.mod(q + onp.load(QD / "disp_z0.0.npy").reshape(-1, 3), onp.float32(BOX)).astype(onp.float32)
gid = onp.load(FOF)
size = onp.bincount(gid)
inh = size[gid] >= N_MIN
idx = onp.nonzero(inh)[0]
idx = idx[onp.argsort(gid[idx], kind="stable")]
hid, ps, pn = onp.unique(gid[idx], return_index=True, return_counts=True)
sp = xT[idx]
ref = sp[ps]                                                       # periodic member mean about the first member
dd = sp - onp.repeat(ref, pn, 0); dd -= BOX * onp.round(dd / BOX)
cen = onp.mod(ref + onp.add.reduceat(dd, ps, 0) / pn[:, None], BOX)
Mh = pn * MP
del dd, gid, inh, idx
log(f"truth: {len(Mh)} FoF haloes with >= {N_MIN} particles (M >= {N_MIN * MP:.2e}); n(>=) = {len(Mh) / BOX ** 3:.2e}  ({time.time() - t0:.0f}s)")


def hod(kind, seed):
    from scipy.special import erf
    from scipy.optimize import brentq
    sig, dl1, alpha = HODS[kind]
    lM = onp.log10(Mh)

    def mean_n(lmin):
        nc = 0.5 * (1 + erf((lM - lmin) / sig))
        ns = nc * onp.clip((Mh - 10 ** lmin) / 10 ** (lmin + dl1), 0, None) ** alpha
        return nc, ns
    lmin = brentq(lambda l: sum(a.sum() for a in mean_n(l)) / BOX ** 3 - NBAR, 12.0, 15.0)
    nc, ns = mean_n(lmin)
    rng = onp.random.default_rng(seed)
    c = rng.random(len(Mh)) < nc
    nsat = rng.poisson(ns)
    hs = onp.repeat(onp.arange(len(Mh)), nsat)
    pick = ps[hs] + (rng.random(len(hs)) * pn[hs]).astype(onp.int64)
    g = onp.concatenate([cen[c], sp[pick]])
    return g % BOX, dict(log_Mmin=float(lmin), n_gal=int(len(g)), f_sat=float(len(pick) / len(g)), n_cen=int(c.sum()))


GAL = {k: hod(k, 7 + i) for i, k in enumerate(HODS)}
for k, (_, info) in GAL.items():
    log(f"HOD {k}: {info}")

# ---------------------------------------------------------------- k grid, shells, deposits
k1 = (2 * onp.pi * onp.fft.fftfreq(RES, DX)).astype(onp.float32); kz = (2 * onp.pi * onp.fft.rfftfreq(RES, DX)).astype(onp.float32)
KX, KY, KZ = jnp.asarray(k1)[:, None, None], jnp.asarray(k1)[None, :, None], jnp.asarray(kz)[None, None, :]
K = jnp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
wH = jnp.where((jnp.arange(RES // 2 + 1) == 0) | (jnp.arange(RES // 2 + 1) == RES // 2), 1.0, 2.0)[None, None, :] * jnp.ones_like(K)
SH = jnp.asarray(onp.digitize(onp.asarray(K), EDGES) - 1)            # shell index, -1 / len(EDGES)-1 = outside
NB = len(EDGES) - 1
ok = (SH >= 0) & (SH < NB)
s2 = lambda v: jnp.sin(v * DX / 2) ** 2
CSH = (1 - 2.0 / 3.0 * s2(KX)) * (1 - 2.0 / 3.0 * s2(KY)) * (1 - 2.0 / 3.0 * s2(KZ))   # CIC shot-noise window


def shell_sum(v):
    return onp.asarray(jnp.zeros(NB, jnp.float64).at[jnp.where(ok, SH, 0)].add(jnp.where(ok, wH * v, 0.0).astype(jnp.float64)))


def deposit(x, w):
    """(C, RES, RES, RES) CIC of weights w (n, C) at x (n, 3), in particle batches."""
    out = None
    n = x.shape[0]; bs = -(-n // 8)
    dep = jax.jit(lambda p, ww: M.scatter_multi_scan(p, ww, RES, BOX, 2 ** 21, 2))
    for lo in range(0, n, bs):
        o = dep(jnp.asarray(x[lo:lo + bs]), jnp.asarray(w[lo:lo + bs]))
        out = o if out is None else out + o
    return out.reshape((-1,) + (RES,) * 3)


def overdensity_k(counts):
    return jnp.fft.rfftn(counts / jnp.mean(counts) - 1.0)


# truth fields
DM_T = overdensity_k(deposit(xT, onp.ones((len(xT), 1), onp.float32))[0])
PT_m = shell_sum(jnp.abs(DM_T) ** 2)
GT = {}
for kk, (g, info) in GAL.items():
    GT[kk] = overdensity_k(deposit(g.astype(onp.float32), onp.ones((len(g), 1), onp.float32))[0])
    info["shot_mode"] = float(RES ** 6 / info["n_gal"])
del xT
log(f"truth fields ready  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- HEFT operators of the shared IC (lattice order)
psi = jnp.asarray(onp.load(PSI1), jnp.float32)                      # (512, 512, 512, 3) Zel'dovich, unit growth
W = (K <= 0.5 * onp.pi / DX).astype(jnp.float32)
pk = [jnp.fft.rfftn(psi[..., i]) * W for i in range(3)]
del psi
kv = (KX, KY, KZ)
F = lambda i, j: jnp.fft.irfftn(1j * kv[j] * pk[i], s=(RES,) * 3)
D = {(i, j): -0.5 * (F(i, j) + F(j, i)) for i in range(3) for j in range(i, 3)}
del pk
I1 = D[(0, 0)] + D[(1, 1)] + D[(2, 2)]
I2 = (D[(0, 0)] * D[(1, 1)] - D[(0, 1)] ** 2 + D[(0, 0)] * D[(2, 2)] - D[(0, 2)] ** 2 + D[(1, 1)] * D[(2, 2)] - D[(1, 2)] ** 2)
del D
S2 = (2.0 / 3.0) * I1 ** 2 - 2.0 * I2
del I2
LAP = jnp.fft.irfftn(-(K ** 2) * jnp.fft.rfftn(I1), s=(RES,) * 3)
OPS = onp.asarray(jnp.stack([jnp.ones_like(I1), I1, I1 ** 2 - jnp.mean(I1 ** 2), S2 - jnp.mean(S2), LAP], -1).reshape(-1, 5), onp.float32)
del I1, S2, LAP
log(f"HEFT operators ready; std of delta_L {OPS[:, 1].std():.3f}  ({time.time() - t0:.0f}s)")

fit_sel = (K > 0) & (K <= K_FIT)
rec = dict(nbar=NBAR, n_min=N_MIN, m_p=MP, K_FIT=K_FIT, edges=EDGES.tolist(), n_halo=int(len(Mh)),
           hod={k: v[1] for k, v in GAL.items()}, runs={})
only = os.environ.get("BG_ONLY", "").split(",") if os.environ.get("BG_ONLY") else None
for tag, f in FORWARDS.items():
    if only and tag not in only:
        continue
    if not f.exists():
        log(f"[{tag}] MISSING {f}"); continue
    t1 = time.time()
    x = load_pos(f)
    lc = lattice_check(x, q)
    if lc > 25:
        log(f"[{tag}] lattice check FAILED (displacement rms {lc:.1f} Mpc/h): skipped"); continue
    Gd = deposit(x, OPS)                                            # (5, RES^3)
    del x
    Gk = [jnp.fft.rfftn(Gd[i] / jnp.mean(Gd[0]) - (1.0 if i == 0 else 0.0)) for i in range(5)]
    del Gd
    r_ = dict(lattice_disp_rms=lc)
    Pm, X = shell_sum(jnp.abs(Gk[0]) ** 2), shell_sum((Gk[0] * DM_T.conj()).real)
    r_["dm"] = dict(P_ratio=(Pm / PT_m).tolist(), one_minus_r=(1 - X / onp.sqrt(Pm * PT_m)).tolist())
    A_ = onp.array([[float(jnp.sum(jnp.where(fit_sel, wH * (Gk[i] * Gk[j].conj()).real, 0.0), dtype=jnp.float64)) for j in range(5)] for i in range(5)])
    for kk, (g, info) in GAL.items():
        T = GT[kk]
        b_ = onp.array([float(jnp.sum(jnp.where(fit_sel, wH * (Gk[i] * T.conj()).real, 0.0), dtype=jnp.float64)) for i in range(5)])
        c = onp.linalg.solve(A_ + 1e-10 * onp.trace(A_) / 5 * onp.eye(5), b_)
        mdl = sum(float(c[i]) * Gk[i] for i in range(5))
        Pd, Pmd, Xg = shell_sum(jnp.abs(T) ** 2), shell_sum(jnp.abs(mdl) ** 2), shell_sum((mdl * T.conj()).real)
        shot = shell_sum(info["shot_mode"] * CSH)
        err = shell_sum(jnp.abs(T - mdl) ** 2)
        r_[kk] = dict(coef=c.tolist(), P_ratio=(Pmd / (Pd - shot)).tolist(), one_minus_r=(1 - Xg / onp.sqrt(Pd * Pmd)).tolist(),
                      Perr_over_Pshot=(err / shot).tolist(), band=float(err[4:9].sum() / shot[4:9].sum()))
    del Gk
    rec["runs"][tag] = r_
    log(f"[{tag}] disp rms {lc:.2f}; DM P 0.3-0.4 {r_['dm']['P_ratio'][8]:.3f} 1-r {r_['dm']['one_minus_r'][8]:.1e} | "
        + " | ".join(f"{kk}: band {r_[kk]['band']:.3f} r(0.3-0.4) {1 - r_[kk]['one_minus_r'][8]:.3f}" for kk in GAL) + f"  ({time.time() - t1:.0f}s)")
    (REPO / "results" / f"bench_codes_galaxies{os.environ.get('BG_TAG', '')}.json").write_text(json.dumps(rec, indent=1))
log(f"done ({time.time() - t0:.0f}s)")
