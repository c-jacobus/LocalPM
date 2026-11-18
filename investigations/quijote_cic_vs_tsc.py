"""CIC vs TSC mass assignment in the production chunk N-body, against Quijote at 512^3 / 1 Gpc/h (2026-10-08).

The single-box arm of `chunk_quijote_forward.py` (the production chunk code as one periodic 512^3 chunk, B = 0: TSC
deposit/gather of the custom-VJP primitives, the short-range Gaussian-sum force, the 2LPT long range as an L0 potential
per step; Quijote's real-phase Zel'dovich ICs at z = 127, N_P = 16 BullFrog steps to z = 0), with the N-body force's
deposit and gather switched by CH_PM_ORDER = 3 (TSC, production) or 2 (CIC). Everything else is identical, including
the long-range source deposit and the analysis: the final particles go through the SAME float64 DISCO-DJ CIC deposit +
CIC window deconvolution that built the Quijote truth field, and are compared k-resolved over the whole box.

    python quijote_cic_vs_tsc.py run ORDER       (3 | 2) -> $SCRATCH/.../delta_singlebox_pm{ORDER}.npy + timing json
    python quijote_cic_vs_tsc.py time ORDER      dynamics forward + reversible adjoint of one C = 512 (+32) lightcone chunk
    python quijote_cic_vs_tsc.py compare         -> results/quijote_cic_vs_tsc.json (+ printed table)

Workarounds for the 2026-10-08 /pscratch OST-61 outage: the JAX compile cache is disabled; outputs are pre-created on a
chosen healthy OST (lfs setstripe -o) before numpy writes them.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as onp

MODE = sys.argv[1]
ORDER = int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.environ["CH_PM_ORDER"] = str(ORDER)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
REPO = Path(__file__).resolve().parents[1]
QD = Path("/pscratch/sd/c/cjacobus/Quijote/Training/fiducial_numpy/0")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare")
OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/gravity_split_quijote")
BOX, RES = 1000.0, 512
DX = BOX / RES
A_INI, N_P = float(os.environ.get("BENCH_AINI", 1.0 / 128.0)), int(os.environ.get("BENCH_NP", 16))   # 2026-10-15: late-start timing
SAFE_OST = int(os.environ.get("SAFE_OST", 183))


def safe_create(path):
    """pre-create `path` striped on a healthy OST (numpy's 'wb' keeps the layout)."""
    path = Path(path)
    if path.exists():
        path.unlink()
    subprocess.run(["lfs", "setstripe", "-c", "1", "-o", str(SAFE_OST), str(path)], check=True)


def model():
    from hyppm.lightcone import chunk_hmc_mosaic as M
    jax.config.update("jax_enable_compilation_cache", False)      # the cache dir is on /pscratch
    assert M.PM_ORDER == ORDER, (M.PM_ORDER, ORDER)
    M.N_P, M.A_INI = N_P, A_INI
    from discodj import DiscoDJ
    meta = json.load(open(QD / "meta.json"))
    kw = dict(Omega_c=meta["Omega_m"] - meta["Omega_b"], Omega_b=meta["Omega_b"], h=meta["h"], n_s=meta["n_s"],
              sigma8=meta["sigma_8"])
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=kw, precision="double").with_timetables().cosmo
    return M, cosmo


def analysis_delta(pos):
    """the truth pipeline's analysis: float64 DISCO-DJ CIC deposit in particle batches, then the CIC window removed."""
    from discodj.core.scatter_and_gather import scatter
    n = pos.shape[0]
    mesh = jnp.zeros((RES,) * 3, jnp.float64)
    bs = n // 4
    for lo in range(0, n, bs):
        p = jnp.asarray(pos[lo:lo + bs], jnp.float64)
        mesh = scatter(mesh, p, p.shape[0], RES, BOX, dtype_num=64, worder=2, weight=jnp.ones((p.shape[0], 1), jnp.float64))
    delta = onp.asarray(mesh) / (n / RES ** 3) - 1.0
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    sinc = lambda x: onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1.0, x))
    W = (sinc(k1[:, None, None] * DX / 2) * sinc(k1[None, :, None] * DX / 2) * sinc(kz[None, None, :] * DX / 2)) ** 2
    return onp.fft.irfftn(onp.fft.rfftn(delta) / W, s=delta.shape)


def run():
    t0 = time.time()
    M, cosmo = model()
    G = M.make_global(RES, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
    CH = M.make_chunk(RES, 0, cosmo, G["sched"], G["src"])
    R, L = CH["raw"], CH["L"]
    assert L == RES
    gp = onp.load(CACHE / "gp_grid_512.npy").astype(onp.float32).reshape(-1, 3)        # Zel'dovich psi_1
    p2 = onp.load(OUT / "psi2_grid_512.npy").astype(onp.float32).reshape(-1, 3)        # psi_2_ex
    Q, OWN = jnp.asarray(CH["q_host"]), jnp.asarray(CH["own_host"])
    P1, P2 = jnp.asarray(gp), jnp.asarray(p2)
    del gp, p2
    dens = jax.jit(R["lpt_dep"])(P1, P2, Q, OWN) - 1.0                                # (N_P, 512^3): the 2LPT source
    phi = jax.jit(lambda d: M.lr.long_range_l0_potential_periodic(d.reshape((RES,) * 3), DX, F=4, alpha=1.8, order=5,
                                                                    n_v=2, n_dc=2))
    phis = [phi(dens[k]) for k in range(N_P)]
    del dens, P2
    step = jax.jit(lambda x, pi, ph, c: R["step"](x, pi, M.lr.force_from_l0_potential(ph, DX, F=4, order=5), c))
    x0, pi0 = M.driver.initial_state(cosmo, Q, P1, jnp.zeros_like(P1), A_INI)
    x0, pi0 = x0.astype(M.DT), pi0.astype(M.DT)
    consts = [tuple(float(v) for v in c) for c in R["consts"]]
    times = []
    for rep in range(2):                                   # rep 0 compiles; rep 1 is the timed one
        x, pi = x0, pi0
        jax.block_until_ready((x, pi))
        t1 = time.time()
        for k, c in enumerate(consts):
            x, pi = step(x, pi, phis[k], c)
        jax.block_until_ready((x, pi))
        times.append(time.time() - t1)
        print(f"order {ORDER} rep {rep}: dynamics {times[-1]:.2f} s", flush=True)
    pos = onp.mod(onp.asarray(x).astype(onp.float64), BOX)
    del x, pi, x0, pi0
    delta = analysis_delta(pos)
    f = OUT / f"delta_singlebox_pm{ORDER}.npy"
    safe_create(f)
    onp.save(f, delta.astype(onp.float32))
    rec = dict(order=ORDER, dynamics_s_warm=times[1], dynamics_s_first=times[0], n_p=N_P, total_s=time.time() - t0,
               gpu=jax.devices()[0].device_kind)
    jf = OUT / f"meta_singlebox_pm{ORDER}.json"
    safe_create(jf)
    json.dump(rec, open(jf, "w"), indent=1)
    print(json.dumps(rec), flush=True)


def time_chunk():
    """one C = 512 (+32) lightcone chunk: the dynamics forward (dynamics_lc) and the reversible adjoint (back_lc)."""
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    from hyppm.lightcone import lightcone_mosaic as LM
    M, cosmo = model()
    C, B = 512, 32
    Gg = M.make_global(C, M.gf.load_pk(), cosmo, nz_chunks=1, nxy_chunks=1)
    T = LM.tables(cosmo, M)
    LC = LH.make_lc_chunk(C, B, cosmo, Gg["sched"], Gg["src"], T)
    R, L, DT = LC["raw"], LC["L"], M.DT
    eps = jax.random.normal(jax.random.PRNGKey(0), Gg["shape"], DT)
    dL, p1, p2 = jax.jit(Gg["ics"])(eps)
    del eps
    idx = jnp.asarray((onp.arange(L) - B) % C)
    win = lambda f: jnp.take(jnp.take(jnp.take(f, idx, -3), idx, -2), idx, -1)
    P1 = jnp.moveaxis(win(p1), 0, -1).reshape(-1, 3)
    P2 = jnp.moveaxis(win(p2), 0, -1).reshape(-1, 3)
    del dL, p1, p2, Gg["ics"]
    q = jnp.asarray(LC["CH"]["q_host"])
    FL = jnp.zeros((LH.NP, LC["nwin"], LC["nwin"], LC["nwin"]), DT)
    obs = jnp.asarray([-150.0, L * M.DX / 2, L * M.DX / 2], DT)
    dyn = jax.jit(R["dynamics_lc"])
    out = dyn(P1, P2, FL, q, obs)
    jax.block_until_ready(out)
    t = time.time(); out = dyn(P1, P2, FL, q, obs); jax.block_until_ready(out); t_fwd = time.time() - t
    x, pi, st = out
    xl, pl, Dl, tt, bb, _ = st
    del out, st, P1, P2
    k = jax.random.split(jax.random.PRNGKey(5), 3)
    inj = (jax.random.normal(k[0], xl.shape, DT) * 1e-3, jax.random.normal(k[1], pl.shape, DT) * 1e-3,
           jax.random.normal(k[2], Dl.shape, DT) * 1e-3, xl, Dl, tt, bb)
    del pl
    back = jax.jit(R["back_lc"])
    o = back(x, pi, FL, inj, obs); jax.block_until_ready(o); del o
    t = time.time(); o = back(x, pi, FL, inj, obs); jax.block_until_ready(o); t_bwd = time.time() - t
    rec = dict(order=ORDER, C=C, B=B, dynamics_forward_s=t_fwd, reversible_adjoint_s=t_bwd, gpu=jax.devices()[0].device_kind)
    print(json.dumps(rec), flush=True)
    jf = OUT / f"time_chunk512_pm{ORDER}.json"
    safe_create(jf)
    json.dump(rec, open(jf, "w"), indent=1)


def compare():
    truth = onp.load(CACHE / "quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    T = onp.fft.rfftn(truth)
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, DX)
    K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    knyq = onp.pi / DX
    bands = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, knyq)]
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, knyq, 31)
    arms = [("pm3", "production chunk code, TSC (this run)"), ("pm2", "production chunk code, CIC (this run)"),
            ("singlebox_tsc_2lpt", "chunk code TSC, 2026-09 record"), ("split2lpt", "split, single box, CIC harness (record)"),
            ("ref", "exact spectral force, CIC harness (record)")]
    rec = dict(bands={}, shells={}, k_shell=[], timing={})
    for key, lab in arms:
        f = OUT / (f"delta_singlebox_{key}.npy" if key.startswith("pm") else f"delta_{key}.npy")
        if not f.exists():
            continue
        A = onp.fft.rfftn(onp.load(f).astype(onp.float64))
        Pa, Pb, X = wH * abs(A) ** 2, wH * abs(T) ** 2, wH * (A * T.conj()).real
        b = {}
        for lo, hi in bands:
            s = (K > lo) & (K <= hi)
            b[f"{lo:g}-{hi:.3g}"] = dict(P_ratio_minus_1=float(Pa[s].sum() / Pb[s].sum() - 1),
                                         one_minus_r=float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * Pb[s].sum())))
        sh = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (K >= lo) & (K < hi)
            if s.any():
                sh.append((float(onp.sqrt(lo * hi)), float(Pa[s].sum() / Pb[s].sum() - 1), float(1 - X[s].sum() / onp.sqrt(Pa[s].sum() * Pb[s].sum()))))
        rec["bands"][lab] = b
        rec["shells"][lab] = sh
        print(f"{lab:46s} " + "  ".join(f"[{k_}] P-1 {v['P_ratio_minus_1']:+.4f} 1-r {v['one_minus_r']:.2e}" for k_, v in b.items()), flush=True)
    for o in (3, 2):
        for kind in ("meta_singlebox", "time_chunk512"):
            f = OUT / f"{kind}_pm{o}.json"
            if f.exists():
                rec["timing"][f"{kind}_pm{o}"] = json.load(open(f))
    print(json.dumps(rec["timing"], indent=1), flush=True)
    json.dump(rec, open(REPO / "results" / "quijote_cic_vs_tsc.json", "w"), indent=1)


if __name__ == "__main__":
    {"run": run, "time": time_chunk, "compare": compare}[MODE]()
