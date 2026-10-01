"""Gate G0 of FFT_FREE_IC_LPT.md -- is an explicit 2LPT branch in the IC stage needed at all?

Prediction P1 (registered, confidence 0.7): 1LPT (Zel'dovich) initialisation plus BullFrog is
sufficient for a_init <= 0.05.

Setup (all choices stated, none silently inherited):
  * Box L = 1000 Mpc/h periodic, 512^3 particles, force mesh res_pm = 512 (dx = 1.953 Mpc/h).
  * IC phases: REAL Quijote fiducial realisation 0 -- the cached bare (D=1) Zel'dovich gradient
    `gp_grid_512.npy` read through `hs_seed.build_delta_L(None)`, i.e. `delta_L = -div(Psi_lin)`
    at its TRUE amplitude (no renormalisation of any kind -- see CLAUDE.md READ FIRST). The
    absolute sigma_8 check runs before anything else.
  * psi_1 and psi_2_ex from `investigations/local_2lpt.fft_2lpt(delta_L)` (dealiased path,
    verified elsewhere to match `dj.with_lpt(n_order=2, exact_growth=True)` to roundoff). ALL arms
    use the same psi_1; the ZA arm simply drops psi_2 (grad_inv_mu2 = 0 in
    `driver.initial_state`, which then gives x0 = q + D psi_1, pi0 = psi_1 -- the consistent ZA
    state, Pi = dPsi/dD).
  * Force: the ELLIPTIC LIMIT of the production force -- FFT solve with the discrete 7-point
    Laplacian symbol (lambda_disc) and the 2nd-order central-difference gradient symbol
    (D1_symbol), CIC deposit/gather on the 512 mesh -- exactly Gate E4's matched-operator
    monolithic reference, which run_no_split reproduces to 2.4e-7. The FFT is permitted here (the
    gate is about dynamics, not synthesis), and using the elliptic limit is REQUIRED for REF: the
    hyperbolic solver is only validated in the relaxed regime (N_P ~ 6-16) and degrades at
    N_P ~ 100 (CLAUDE.md, sixteenth session), so a 100-step hyperbolic REF would be a worse
    reference, not a better one.
  * Step loop: `hyppm.bullfrog.resolve` + `hyppm.bullfrog.run_steps(mode="loop")`, never
    hand-rolled. float64 throughout.
  * Output epoch z = 0.5 (a = 2/3).

Subcommands:
  prep                      build delta_L/psi_1/psi_2, calibration checks, collapse weights
  run ARM A_INIT N_STEP     evolve one arm (ARM in {REF, A, B}; REF == B, named for clarity)
  analyze TAG [TAG ...]     metrics of each arm vs REF (tag e.g. B_a0.02_n100)
  report                    combine, apply the pass criterion, write the gate JSON
"""
import functools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ["HS_BARRIER"] = "sc"   # the validated collapse barrier (HALO_SURROGATE sec 34/45);
                                  # pinned here, never inherited from the shell (env-config trap)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "investigations"))
sys.path.insert(0, str(REPO))

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, bullfrog, kernelsplit, calibration

BOX = 1000.0
RES = 512
RES_PM = 512
DX = BOX / RES_PM
N_PART = RES ** 3
A_END = 2.0 / 3.0
CHUNK = N_PART // 32
K_F = 2 * onp.pi / BOX
K_MAX = 0.7
K_LO = 0.3
EDGES = onp.arange(0.0, K_MAX + 1e-9, 2 * K_F)   # dk = 2 k_F, shell-aggregated
A_INITS = (0.02, 0.05, 0.10)
N_STEPS = (4, 6, 10)
REF_TAG = "B_a0.02_n100"
REF50_TAG = "B_a0.02_n50"

SCR = Path(os.environ.get("SCRATCH", "/pscratch/sd/c/cjacobus")) / "hyppm_runs/ic_gates/g0"
SCR.mkdir(parents=True, exist_ok=True)
OUT_JSON = (Path(os.environ["HYPPM_OUT"]) / "g0.json" if os.environ.get("HYPPM_OUT")
            else REPO / "results/ic_gate_g0.json")


def log(m):
    print(m, flush=True)


def tag_of(arm, a_ini, n):
    return f"{'A' if arm == 'A' else 'B'}_a{a_ini:.2f}_n{n}"


def cosmo_q():
    from hyppm.inference import heft_common as hc
    return hc.build_cosmo()


def q_grid_np():
    q1 = onp.arange(RES, dtype=onp.float64) * (BOX / RES)
    return onp.stack(onp.meshgrid(q1, q1, q1, indexing="ij"), axis=-1)


# ------------------------------------------------------------------------------------------------
def prep():
    import hs_seed
    from hyppm.ic import local_2lpt
    t0 = time.time()
    delta_L = hs_seed.build_delta_L(None)      # host float64, -div(gp), true amplitude
    s8, ratio = calibration.assert_linear_amplitude(delta_L, BOX, sigma8_expected=0.834,
                                                    label="delta_L (Quijote real0, D=1)")
    std_cell = float(onp.std(delta_L))
    log(f"[prep] delta_L std = {std_cell:.4f} (spectral div; the 37.8x-bug field read 0.05)")
    assert std_cell > 1.0, "delta_L amplitude is wrong (READ FIRST)"
    onp.save(SCR / "delta_L.npy", delta_L)
    # dealiased S2 at ext_res=768 in float64 does not fit a 40 GB A100 -> host (CPU backend)
    with jax.default_device(jax.devices("cpu")[0]):
        psi1, psi2 = local_2lpt.fft_2lpt(jnp.asarray(delta_L), BOX)
        psi1 = onp.asarray(psi1); psi2 = onp.asarray(psi2)
    gp = onp.load("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_realphase_wholebox_compare/"
                  "gp_grid_512.npy").astype(onp.float64)
    rel = float(onp.sqrt(onp.mean((psi1 - gp) ** 2) / onp.mean(gp ** 2)))
    log(f"[prep] psi_1(fft_2lpt(delta_L)) vs cached Quijote gp: rel rms diff {rel:.3e} "
        f"(curl/Nyquist content of the stored field; all arms use psi_1)")
    log(f"[prep] rms psi1 = {psi1.std():.4f}, rms psi2_ex = {psi2.std():.4f} Mpc/h (D=1 units)")
    del gp
    onp.save(SCR / "psi1.npy", psi1)
    onp.save(SCR / "psi2.npy", psi2)
    del psi1, psi2
    calib = dict(sigma8=float(s8), sigma8_ratio_vs_0834=float(ratio), std_delta_L=std_cell,
                 psi1_vs_gp_relrms=rel)

    # --- collapse-basis weights (arm-independent: depend only on delta_L under CENTROID=raw) ---
    from hyppm.tracer import halo_surrogate as hs
    import hs_s2_headtohead as s2
    assert s2.RES == RES and s2.CENTROID == "raw" and not s2.VNORM
    OUT = REPO / "results"
    c2 = json.load(open(OUT / "HS_S0_GATES_res128.json"))["C2b level variances (statistical)"]["rows"]
    S_l = {int(r["level"]): float(r["S"]) for r in c2}
    S_unres = {int(r["level"]): float(r["S_unres"]) for r in c2}
    sigma_B = float(json.load(open(OUT / f"HS_C1_S1_res{RES}_model_{s2.MOMENT}.json"))["C1"]["sigma_B"])
    ladder = hs.build_ladder(s2.DX, RES)
    B = {l: float(v) for l, v in zip(sorted(S_l), hs.barrier_config([S_l[l] for l in sorted(S_l)],
                                                                    kind="sc"))}
    tau = {l: float(onp.sqrt(sigma_B ** 2 + S_unres[l])) for l in S_l}
    zero = onp.zeros((RES, RES, RES, 3))
    lv_done = []
    for idx, pos, w in s2.collapse_site_iter(delta_L, zero, ladder, B, tau):
        onp.save(SCR / f"collapse_w_{idx:02d}.npy", onp.asarray(w, dtype=onp.float64))
        lv_done.append(int(idx))
        del pos, w
    calib["collapse"] = dict(levels=lv_done, barrier="sc", centroid=s2.CENTROID, peakw=s2.PEAKW,
                             worder=3, sigma_B=sigma_B)
    json.dump(calib, open(SCR / "prep.json", "w"), indent=1)
    log(f"[prep] done in {time.time()-t0:.0f}s, collapse levels {lv_done}")


# ------------------------------------------------------------------------------------------------
_KV = None


def _kernels():
    global _KV
    if _KV is None:
        k_vecs = get_fourier_grid((RES_PM,) * 3, boxsize=BOX, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=64, with_jax=True)["k_vecs"]
        lam = kernelsplit.lambda_disc(k_vecs, DX)
        G = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
        D1 = [kernelsplit.D1_symbol(kv, DX) for kv in k_vecs]
        _KV = (G, D1)
    return _KV


def accel(x_mid, G=None, D1=None):
    """Matched-operator elliptic force (Gate E4's reference): lambda_disc + D1_symbol, CIC."""
    if G is None:
        G, D1 = _kernels()
    shape = (RES_PM,) * 3
    delta = scatter(jnp.zeros(shape, jnp.float64), x_mid, N_PART, RES_PM, BOX, dtype_num=64,
                    worder=2, chunk_size=CHUNK)
    fphi = G * jnp.fft.rfftn(delta)
    comps = []
    for ax in range(3):
        g = -jnp.fft.irfftn(D1[ax] * fphi, s=shape)
        comps.append(gather(g, x_mid, n_part_tot=N_PART, res=RES_PM, boxsize=BOX, dtype_num=64,
                            worder=2, chunk_size=CHUNK))
    return jnp.stack(comps, axis=-1)


@functools.partial(jax.jit, donate_argnums=(0, 1))
def _step(x, pi, d1, d2, al, be, G, D1):
    # kernels passed as ARGUMENTS, not closure constants (CLAUDE.md: ~1 GB device constants)
    x_mid = x + d1 * pi
    A = accel(x_mid, G, D1)
    pi1 = al * pi + be * A
    return x_mid + d2 * pi1, pi1


def run(arm, a_ini, n_step):
    tag = tag_of(arm, a_ini, n_step)
    out = SCR / f"psi_{tag}.npy"
    if out.exists():
        log(f"[run] {tag} exists, skipping"); return
    t0 = time.time()
    cosmo = cosmo_q()
    q = q_grid_np().reshape(-1, 3)
    gp = onp.load(SCR / "psi1.npy").reshape(-1, 3)
    gm = onp.load(SCR / "psi2.npy").reshape(-1, 3) if arm != "A" else 0.0
    x0, pi0 = driver.initial_state(cosmo, q, gp, gm, a_ini)
    x0 = jnp.asarray(x0, jnp.float64); pi0 = jnp.asarray(pi0, jnp.float64)
    del gp, gm
    ratio = kernelsplit.assert_momentum_conserved(accel(x0), tol=1e30)
    sched = bullfrog.resolve(cosmo, a_ini, A_END, n_step, DX, 1.0, min_m=1)
    assert abs(sched.all_a[-1] - A_END) < 1e-12

    G, D1 = _kernels()

    def body(c, carry):
        x, pi = carry
        return _step(x, pi, c.ddrift1, c.ddrift2, c.alpha, c.beta, G, D1)

    x, pi = bullfrog.run_steps(sched, (x0, pi0), body, mode="loop", checkpoint=False)
    x.block_until_ready()
    t_dyn = time.time() - t0
    psi = onp.asarray(x) - q
    psi -= BOX * onp.round(psi / BOX)
    onp.save(out, psi.reshape(RES, RES, RES, 3).astype(onp.float32))
    json.dump(dict(tag=tag, a_ini=a_ini, n_step=n_step, arm=arm, wall_s=t_dyn,
                   momentum_ratio_step0=float(ratio), a_final=sched.all_a[-1]),
              open(SCR / f"run_{tag}.json", "w"))
    log(f"[run] {tag}: {t_dyn:.1f}s, rms psi = {psi.std():.3f}, |mean A|/rms A = {ratio:.2e}")


# ------------------------------------------------------------------------------------------------
_BIN = None


def _bins():
    global _BIN
    if _BIN is None:
        k1 = 2 * onp.pi * onp.fft.fftfreq(RES, d=BOX / RES)
        kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=BOX / RES)
        k = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2)
        w = onp.full(k.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
        idx = onp.digitize(k, EDGES) - 1
        idx[(k == 0) | (k >= EDGES[-1])] = -1
        sel = idx >= 0
        _BIN = (idx[sel].astype(onp.int64), w[sel], sel, len(EDGES) - 1)
    return _BIN


def fft_host(f):
    return onp.asarray(jnp.fft.rfftn(jnp.asarray(f)))


def shell(fa, fb):
    """Aggregate P_a, P_b, cross per shell FIRST, then ratio (CLAUDE.md non-negotiable)."""
    idx, w, sel, nb = _bins()
    a = fa[sel]; b = fb[sel]
    Pa = onp.bincount(idx, w * onp.abs(a) ** 2, nb)
    Pb = onp.bincount(idx, w * onp.abs(b) ** 2, nb)
    C = onp.bincount(idx, w * onp.real(a * onp.conj(b)), nb)
    kk = onp.bincount(idx, w * 0 + w, nb)
    return dict(P_ratio=Pa / Pb, one_minus_r=1.0 - C / onp.sqrt(Pa * Pb), n=kk)


def fields_of(psi, weights):
    """Density, div Psi and the ten collapse operators for one displacement field (FFTs, host)."""
    import hs_s2_headtohead as s2
    q = q_grid_np()
    pos = ((q + psi) % BOX).reshape(-1, 3)
    del q
    posj = jnp.asarray(pos)
    dens = scatter(jnp.zeros((RES,) * 3, jnp.float64), posj, N_PART, RES, BOX, dtype_num=64,
                   worder=2, chunk_size=CHUNK)
    out = {"density": fft_host(dens)}
    dens_h = onp.asarray(dens); del dens
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, d=BOX / RES)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=BOX / RES)
    kv = [k1[:, None, None], k1[None, :, None], kz[None, None, :]]
    div = sum(1j * kv[a] * fft_host(psi[..., a]) for a in range(3))
    out["divpsi"] = div
    for lv, w in weights.items():
        m = s2.deposit(posj, w)
        out[f"C{lv}"] = fft_host(s2.as_contrast(m))
        del m
    del posj
    return out, dens_h


def analyze(tags, ref_tag=REF_TAG):
    """Metrics of each tag vs `ref_tag` (default REF). With a non-default ref (diagnostic pairs,
    e.g. A vs B at the same a_init/N_step) the output is metrics_<tag>__vs_<ref>.json."""
    suffix = "" if ref_tag == REF_TAG else f"__vs_{ref_tag}"
    lvls = json.load(open(SCR / "prep.json"))["collapse"]["levels"]
    weights = {lv: onp.load(SCR / f"collapse_w_{lv:02d}.npy") for lv in lvls}
    psi_ref = onp.load(SCR / f"psi_{ref_tag}.npy").astype(onp.float64)
    t0 = time.time()
    ref, dens_ref = fields_of(psi_ref, weights)
    sd, sk, mx, f10 = calibration.assert_evolved_is_nonlinear(dens_ref, label="REF z=0.5 density",
                                                              raise_on_fail=True)
    if not suffix:
        json.dump(dict(sigma=sd, skew=sk, max=mx, frac_gt10=f10),
                  open(SCR / "ref_evolved_stats.json", "w"))
    log(f"[analyze] REF fields in {time.time()-t0:.0f}s")
    for tag in tags:
        if tag == ref_tag:
            continue
        t1 = time.time()
        psi = onp.load(SCR / f"psi_{tag}.npy").astype(onp.float64)
        d = psi - psi_ref
        d -= BOX * onp.round(d / BOX)
        dmag = onp.sqrt(onp.sum(d ** 2, axis=-1)).ravel()
        res = dict(tag=tag, dpsi_median=float(onp.median(dmag)),
                   dpsi_p95=float(onp.percentile(dmag, 95)), dpsi_rms=float(onp.sqrt(onp.mean(dmag ** 2))))
        del d, dmag
        fa, _ = fields_of(psi, weights)
        del psi
        res["spectra"] = {name: {k: v.tolist() for k, v in shell(fa[name], ref[name]).items()}
                          for name in fa}
        json.dump(res, open(SCR / f"metrics_{tag}{suffix}.json", "w"))
        log(f"[analyze] {tag}: |dPsi| med {res['dpsi_median']:.4f} p95 {res['dpsi_p95']:.4f}, "
            f"{time.time()-t1:.0f}s")


# ------------------------------------------------------------------------------------------------
def _band_err(sp, kmax):
    kc = 0.5 * (EDGES[1:] + EDGES[:-1])
    hi = EDGES[1:]
    sel = (hi <= kmax + 1e-9) & (onp.asarray(sp["n"]) > 0)
    P = onp.asarray(sp["P_ratio"])[sel]; r = onp.asarray(sp["one_minus_r"])[sel]
    iP = int(onp.argmax(onp.abs(P - 1)))
    return dict(maxdP=float(onp.max(onp.abs(P - 1))), k_at_maxdP=float(kc[sel][iP]),
                max_1mr=float(onp.max(r)), k_at_max_1mr=float(kc[sel][int(onp.argmax(r))]))


def report():
    prep_info = json.load(open(SCR / "prep.json"))
    ev = json.load(open(SCR / "ref_evolved_stats.json"))
    M = {p.stem[len("metrics_"):]: json.load(open(p)) for p in SCR.glob("metrics_*.json")
         if "__vs_" not in p.stem}
    runs = {p.stem[len("run_"):]: json.load(open(p)) for p in SCR.glob("run_*.json")}
    fields = list(M[REF50_TAG]["spectra"].keys())
    cells, all_pass = [], {"k<0.7": True, "k<=0.3": True}

    def summarize(tag, band):
        m = M[tag]
        s = {"dpsi_median": m["dpsi_median"], "dpsi_p95": m["dpsi_p95"]}
        for f in fields:
            s[f] = _band_err(m["spectra"][f], band)
        return s

    conv = {t: {b: summarize(t, kb) for b, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO))}
            for t in (REF50_TAG, "B_a0.02_n200") if t in M}
    for a in A_INITS:
        for n in N_STEPS:
            tA, tB = tag_of("A", a, n), tag_of("B", a, n)
            if tA not in M or tB not in M:
                continue
            cell = dict(a_init=a, n_step=n, wall_s_A=runs.get(tA, {}).get("wall_s"),
                        wall_s_B=runs.get(tB, {}).get("wall_s"))
            for bname, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO)):
                SA, SB = summarize(tA, kb), summarize(tB, kb)
                fails = []
                # family 1: density
                fam = {"density": ["density"], "displacement": ["divpsi"],
                       "collapse": [f for f in fields if f.startswith("C")]}
                for famname, flist in fam.items():
                    for f in flist:
                        ea, eb = SA[f], SB[f]
                        if ea["maxdP"] >= 5e-3:
                            fails.append(f"{f}: |P_A/P_REF-1|={ea['maxdP']:.2e}>=5e-3")
                        if ea["max_1mr"] >= 1e-4:
                            fails.append(f"{f}: 1-r_A={ea['max_1mr']:.2e}>=1e-4")
                        if ea["maxdP"] >= 1.2 * eb["maxdP"]:
                            fails.append(f"{f}: dP_A={ea['maxdP']:.2e}>=1.2*dP_B={eb['maxdP']:.2e}")
                        if ea["max_1mr"] >= 1.2 * eb["max_1mr"]:
                            fails.append(f"{f}: (1-r)_A={ea['max_1mr']:.2e}>=1.2*(1-r)_B={eb['max_1mr']:.2e}")
                for key in ("dpsi_median", "dpsi_p95"):
                    if SA[key] >= 1.2 * SB[key]:
                        fails.append(f"{key}: A={SA[key]:.4f}>=1.2*B={SB[key]:.4f}")
                ok = not fails
                cell[bname] = dict(pass_=ok, A=SA, B=SB, n_fail=len(fails), fails=fails[:12])
                if a <= 0.05:
                    all_pass[bname] &= ok
            cells.append(cell)
    # diagnostics beyond the registered criterion: (i) the PURE IC-order effect, A vs B at the
    # same (a_init, N_step) -- stepping error cancels; (ii) 100-step (converged) arms vs REF.
    diag_pairs = {}
    for p in sorted(SCR.glob("metrics_*__vs_*.json")):
        m = json.load(open(p))
        key = p.stem[len("metrics_"):]
        diag_pairs[key] = {b: dict(dpsi_median=m["dpsi_median"], dpsi_p95=m["dpsi_p95"],
                                   **{f: _band_err(m["spectra"][f], kb) for f in fields})
                           for b, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO))}
    diag_conv = {t: {b: summarize(t, kb) for b, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO))}
                 for t in M if t.endswith("_n100")}
    doc = dict(
        gate="G0",
        prediction="P1: G0 passes -- 1LPT (ZA) initialisation plus BullFrog is sufficient for "
                   "a_init <= 0.05, no explicit 2LPT branch (confidence 0.7)",
        criterion="per (a_init, N_step) cell, on every field of all three families (Eulerian CIC "
                  "density; displacement = |dPsi| median/p95 and div Psi; each of the ten collapse "
                  "operators): max_k|P_A/P_REF-1| < 5e-3 AND max_k(1-r_A) < 1e-4 (shell-aggregated, "
                  "dk = 2k_F bins) AND each A error < 1.2x the same B error. Registered band k<0.7; "
                  "k<=0.3 also reported. P1 holds iff every cell with a_init<=0.05 passes.",
        setup=dict(box=BOX, n_part=f"{RES}^3", res_pm=RES_PM, z_eval=0.5,
                   ics="real Quijote fiducial realisation 0 phases (bare gp_grid_512 -> delta_L = "
                       "-div Psi at true amplitude); psi_1, psi_2_ex from local_2lpt.fft_2lpt",
                   force="elliptic limit of production force: FFT with lambda_disc + D1_symbol, "
                         "CIC (Gate E4 matched-operator reference); float64",
                   ref=f"{REF_TAG} (2LPT, a_init=0.02, 100 BullFrog steps)",
                   stepper="hyppm.bullfrog.resolve + run_steps(mode='loop')",
                   collapse_basis="HS ten-level collapse operators O_4..O_13, barrier sc, "
                                  "centroid raw, peakw hessian, TSC deposit on 512 mesh, weights "
                                  "from delta_L (arm-independent), positions q+Psi_arm at z=0.5"),
        calibration=dict(prep_info, ref_evolved_z05=ev),
        ref_convergence_vs_REF100=conv,
        measured=cells,
        diagnostic_A_vs_B_same_schedule=diag_pairs,
        diagnostic_100step_arms_vs_REF=diag_conv,
        pass_=dict(all_a_init_le_0p05=all_pass),
    )
    doc["pass"] = bool(all_pass["k<0.7"])
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    json.dump(doc, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)
    log(f"[report] wrote {OUT_JSON}")
    for c in cells:
        log(f"a={c['a_init']:.2f} n={c['n_step']:2d}  k<0.7: {'PASS' if c['k<0.7']['pass_'] else 'FAIL'}"
            f" ({c['k<0.7']['n_fail']})   k<=0.3: {'PASS' if c['k<=0.3']['pass_'] else 'FAIL'}"
            f" ({c['k<=0.3']['n_fail']})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "run":
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "analyze":
        analyze(sys.argv[2:])
    elif cmd == "analyze_vs":           # analyze_vs REFTAG TAG [TAG ...]
        analyze(sys.argv[3:], ref_tag=sys.argv[2])
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
