"""Gate G11 of FFT_FREE_IC_LPT.md -- start-up transient: spectral vs stencil-matched ICs (H8).

The FFT-free IC path builds Psi^(1) from exact derivative-of-Gaussian kernels (isotropic symbol
i k T_phi), while the PM force uses stencils (lambda_disc, D1_symbol). Does that mismatch produce a
measurable start-up transient?

Setup (every choice stated):
  * Periodic L = 1000 Mpc/h, 512^3 particles, res_pm = 512, float64, a_init = 0.02, output z = 0.5.
  * ONE white-noise field eps = jax.random.normal(PRNGKey(7), (512,)^3, float64) for every arm
    (the same field G6/G7 used). Target linear field delta_hat = T_delta(|k|) eps_hat,
    T_delta = sqrt(P/h^3), P = hyppm.ic.gauss_fit.load_pk() (Quijote, EH, a = 1 unit growth), built
    by hyppm.ic.twolevel.global_reference. Absolute sigma_8 check BEFORE anything else.
  * All arms are 2LPT and share ONE psi_2_ex = local_2lpt.fft_2lpt(delta)[1] (dealiased, CPU).
    Only psi_1 differs:
      a  spectral / DoG-exact: fft_2lpt's psi_1 of delta (= i k T_phi eps; sign checked)
      b  radially pre-warped: a times W(|k|), W = shell mean of the per-mode ratio of the PM
         operator's gradient-of-inverse-Laplacian symbol (-D1/lambda_disc) to the exact one
         (i k/k^2), projected on the exact direction: W = <(s.k)/|lambda_disc|>, s_i = sin(k_i h)/h
      c  stencil-matched: -D1_symbol(k) delta_hat / lambda_disc(k), mode by mode (anisotropic)
      d  the FFT-free two-level synthesis exactly as tests/gates/g6.py builds it; its 'psi' output
  * Force: the elliptic limit of the production force (g0.accel: FFT with lambda_disc + D1_symbol,
    CIC), stepped with hyppm.bullfrog.resolve + run_steps (g0._step). REF = arm a, 100 steps
    (checked against 50).

Subcommands:  prep | run ARM N | analyze | report
    CUDA_VISIBLE_DEVICES=2 python tests/gates/g11.py prep
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import g0                                           # reuse the validated dynamics harness
from g0 import BOX, RES, DX, N_PART, A_END, CHUNK, EDGES, K_MAX, K_LO
from hyppm import bullfrog, kernelsplit, calibration, driver
from hyppm.ic import gauss_fit as gf

A_INI = 0.02
ARMS = ("a", "b", "c", "d")
N_STEPS = (6, 10)
REF_TAG, REF50_TAG = "a_n100", "a_n50"
SCR = Path(os.environ.get("SCRATCH", "/pscratch/sd/c/cjacobus")) / "hyppm_runs/ic_gates/g11"
SCR.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO / "results/ic_gate_g11.json"
log = g0.log


def kgrid():
    k1 = 2 * onp.pi * onp.fft.fftfreq(RES, d=DX)
    kz = 2 * onp.pi * onp.fft.rfftfreq(RES, d=DX)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def rfft3(f):
    return onp.fft.rfftn(f)


def irfft3(f):
    return onp.fft.irfftn(f, s=(RES,) * 3)


def spectral_div(psi):              # psi (N,N,N,3) -> real div
    kv = kgrid()
    return irfft3(sum(1j * kv[a] * rfft3(psi[..., a]) for a in range(3)))


# ------------------------------------------------------------------------------------------------
def prep():
    from hyppm.ic import local_2lpt
    t0 = time.time()
    info = {}
    eps = onp.asarray(jax.random.normal(jax.random.PRNGKey(7), (RES,) * 3, jnp.float64))
    info["eps_std"] = float(eps.std())
    pk = gf.load_pk()
    from hyppm.ic import twolevel as tl
    delta, psi_ref = tl.global_reference(eps, DX, pk)      # psi_ref (3,N,N,N) = i k T_phi eps
    psi_ref = onp.moveaxis(psi_ref, 0, -1)

    # --- absolute calibration (READ FIRST): sigma_8 against 0.834, and against this grid's own
    # band-limited expectation computed from P(k) alone (never from the field) ---
    s8, ratio = calibration.assert_linear_amplitude(delta, BOX, sigma8_expected=0.834,
                                                    label="delta (eps key 7, EH Quijote, D=1)")
    kx, ky, kz = kgrid()
    K = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    w = onp.full(K.shape, 2.0); w[..., 0] = 1.0; w[..., -1] = 1.0
    Ks = onp.where(K > 0, K, 1.0)
    x = Ks * 8.0
    W = 3 * (onp.sin(x) - x * onp.cos(x)) / x ** 3
    s8_grid = float(onp.sqrt((w * onp.where(K > 0, pk(Ks) * W ** 2, 0.0)).sum() / BOX ** 3))
    kk = onp.geomspace(1e-4, 50, 200001)
    xx = kk * 8.0
    WW = 3 * (onp.sin(xx) - xx * onp.cos(xx)) / xx ** 3
    s8_cont = float(onp.sqrt(onp.trapezoid(kk ** 2 * pk(kk) * WW ** 2, kk) / (2 * onp.pi ** 2)))
    log(f"[prep] sigma_8: field {s8:.4f}, grid-band-limited P(k) expectation {s8_grid:.4f}, "
        f"continuum P(k) {s8_cont:.4f} (Quijote 0.834); std(delta) = {delta.std():.4f}")
    assert abs(s8_cont / 0.834 - 1) < 0.01, "tabulated P(k) is not Quijote-normalised"
    assert abs(s8 / s8_grid - 1) < 0.05, "field amplitude disagrees with its own P(k)"
    info.update(sigma8_field=float(s8), sigma8_field_over_0834=float(ratio),
                sigma8_grid_expected=s8_grid, sigma8_continuum=s8_cont,
                std_delta=float(delta.std()))
    onp.save(SCR / "delta.npy", delta)

    # --- arm a: fft_2lpt's psi_1 of delta; shared psi_2_ex (dealiased, CPU: does not fit 40 GB) ---
    with jax.default_device(jax.devices("cpu")[0]):
        p1, p2 = local_2lpt.fft_2lpt(jnp.asarray(delta), BOX)
        psi_a = onp.asarray(p1); psi2 = onp.asarray(p2)
    del p1, p2
    dd = -spectral_div(psi_a)
    # Nyquist planes: DISCO-DJ's gradient kernel and the reference differ only there (odd symbol
    # is ambiguous at k = -k_Nyq for a real field), so compare with and without them
    fd = rfft3(delta); fdd = rfft3(dd)
    ny = onp.zeros(fd.shape, bool); ny[RES // 2] = True; ny[:, RES // 2] = True; ny[..., -1] = True
    rel_div = float(onp.sqrt((abs(fd - fdd) ** 2)[~ny].sum() / (abs(fd) ** 2)[~ny].sum()))
    rel_ref = float(onp.sqrt(((psi_a - psi_ref) ** 2).sum() / (psi_ref ** 2).sum()))
    fa = [rfft3(psi_a[..., i]) for i in range(3)]
    fr = [rfft3(psi_ref[..., i]) for i in range(3)]
    rel_ref_noNyq = float(onp.sqrt(sum((abs(a - b) ** 2)[~ny].sum() for a, b in zip(fa, fr))
                                   / sum((abs(b) ** 2)[~ny].sum() for b in fr)))
    log(f"[prep] arm a: -div Psi_1 = delta to {rel_div:.2e} (non-Nyquist modes); vs i k T_phi eps: "
        f"{rel_ref:.2e} (all), {rel_ref_noNyq:.2e} (non-Nyquist)")
    assert rel_div < 1e-10 and rel_ref_noNyq < 1e-10
    info.update(a_minus_div_psi_vs_delta=rel_div, a_vs_global_reference=rel_ref,
                a_vs_global_reference_nonNyquist=rel_ref_noNyq,
                rms_psi1=float(psi_a.std()), rms_psi2=float(psi2.std()))
    onp.save(SCR / "psi1_a.npy", psi_a)
    onp.save(SCR / "psi2.npy", psi2)
    del psi2, psi_ref, fr

    # --- arm c: PM operators mode by mode; arm b: its shell-mean projected ratio, isotropic ---
    lam = -(4.0 / DX ** 2) * (onp.sin(kx * DX / 2) ** 2 + onp.sin(ky * DX / 2) ** 2
                              + onp.sin(kz * DX / 2) ** 2)
    lam_s = onp.where(K > 0, lam, -1.0)
    s = [onp.sin(kv * DX) / DX for kv in (kx, ky, kz)]
    Psi_c = [onp.where(K > 0, -(1j * s[i]) * fd / lam_s, 0) for i in range(3)]
    ratio_mode = onp.where(K > 0, (s[0] * kx + s[1] * ky + s[2] * kz) / -lam_s, 0.0)
    dkb = g0.K_F / 2
    kb_edges = onp.arange(0, K.max() + dkb, dkb)
    ib = onp.digitize(K, kb_edges) - 1
    num = onp.bincount(ib.ravel(), (w * ratio_mode).ravel(), len(kb_edges))
    den = onp.bincount(ib.ravel(), w.ravel(), len(kb_edges))
    num2 = onp.bincount(ib.ravel(), (w * ratio_mode ** 2).ravel(), len(kb_edges))
    ok = den > 0
    kc = onp.bincount(ib.ravel(), (w * K).ravel(), len(kb_edges))[ok] / den[ok]
    Wk = num[ok] / den[ok]
    Wspread = onp.sqrt(onp.maximum(num2[ok] / den[ok] - Wk ** 2, 0))
    Wk[kc == 0] = 1.0
    Wgrid = onp.interp(K, kc, Wk)
    for kq in (0.1, 0.3, 0.7, 1.0, 1.6):
        j = int(onp.argmin(abs(kc - kq)))
        log(f"[prep] W(k={kc[j]:.3f}) = {Wk[j]:.4f}, in-shell rms spread of arm c's ratio "
            f"{Wspread[j]:.4f}")
    info["W_table"] = dict(k=[float(kc[int(onp.argmin(abs(kc - kq)))]) for kq in
                              (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6)],
                           W=[float(Wk[int(onp.argmin(abs(kc - kq)))]) for kq in
                              (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6)],
                           spread_c=[float(Wspread[int(onp.argmin(abs(kc - kq)))]) for kq in
                                     (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6)])
    onp.save(SCR / "psi1_c.npy", onp.stack([irfft3(p) for p in Psi_c], -1))
    del Psi_c
    onp.save(SCR / "psi1_b.npy", onp.stack([irfft3(Wgrid * f) for f in fa], -1))
    del fa, lam, lam_s, s, ratio_mode, Wgrid

    # --- arm d: the FFT-free two-level synthesis, exactly as tests/gates/g6.py ---
    from hyppm.ic import sepconv as sc, multilevel as ml, synthesis as sy
    from hyppm.ic.metrics import shell_stats_vec
    fdf, fpf = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fdf, fpf)
    h = spec.h
    assert abs(h - DX) < 1e-12
    kw = dict(rmax=200.0, dr=6.0, k_max=onp.pi / (4 * h), screen_min=5.0, poles_per_decade=3,
              corner_weight=0.3)
    cd = ml.fit_coarse("delta", fdf, fpf, pk, **kw)
    cp = ml.fit_coarse("phi", fdf, fpf, pk, **kw)
    t1 = time.time()
    _, p_d, _ = sy.synthesize_two_level(jnp.asarray(eps), spec, cd, cp, nc=2, n_cycles=16)
    log(f"[prep] two-level synthesis {time.time() - t1:.0f}s")
    p_d = onp.asarray(p_d)                              # (3,N,N,N)
    psi_a3 = onp.moveaxis(onp.load(SCR / "psi1_a.npy"), -1, 0)
    kb = 0.65 * onp.pi / h
    kF = 2 * onp.pi / BOX
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.45, 6)[:-1],
                   onp.geomspace(0.45, kb, 4)]
    st = shell_stats_vec(p_d, psi_a3, h, edges=edges)
    dPd = float(max(abs(onp.array(st["P_ratio"]) - 1)))
    log(f"[prep] arm d vs a, IC Psi shell power: max|P-1| = {dPd:.2e}, max(1-r) = "
        f"{max(st['one_minus_r']):.2e} over k in [k_F, {kb:.3f}]")
    info["d_vs_a_IC_psi_shell"] = dict(st, max_dP=dPd, max_1mr=float(max(st["one_minus_r"])))
    onp.save(SCR / "psi1_d.npy", onp.moveaxis(p_d, 0, -1))
    json.dump(info, open(SCR / "prep.json", "w"), indent=1)
    log(f"[prep] done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------
def run(arm, n_step):
    tag = f"{arm}_n{n_step}"
    out = SCR / f"psi_{tag}.npy"
    if out.exists():
        log(f"[run] {tag} exists"); return
    t0 = time.time()
    cosmo = g0.cosmo_q()
    q = g0.q_grid_np().reshape(-1, 3)
    gp = onp.load(SCR / f"psi1_{'d' if arm == 'e' else ('a' if arm == 'z' else arm)}.npy"
                  ).reshape(-1, 3)
    if arm == "z":                                   # ZA yardstick: arm a's psi_1, no psi_2
        gm = onp.zeros_like(gp)
        gp = onp.load(SCR / "psi1_a.npy").reshape(-1, 3)
    else:
        gm = onp.load(SCR / ("psi2_e.npy" if arm == "e" else "psi2.npy")).reshape(-1, 3)
    x0, pi0 = driver.initial_state(cosmo, q, gp, gm, A_INI)
    x0 = jnp.asarray(x0, jnp.float64); pi0 = jnp.asarray(pi0, jnp.float64)
    del gp, gm
    ratio = kernelsplit.assert_momentum_conserved(g0.accel(x0), tol=1e30)
    sched = bullfrog.resolve(cosmo, A_INI, A_END, n_step, DX, 1.0, min_m=1)
    assert abs(sched.all_a[-1] - A_END) < 1e-12
    G, D1 = g0._kernels()

    def body(c, carry):
        x, pi = carry
        return g0._step(x, pi, c.ddrift1, c.ddrift2, c.alpha, c.beta, G, D1)

    x, pi = bullfrog.run_steps(sched, (x0, pi0), body, mode="loop", checkpoint=False)
    x.block_until_ready()
    psi = onp.asarray(x) - q
    psi -= BOX * onp.round(psi / BOX)
    onp.save(out, psi.reshape(RES, RES, RES, 3))
    json.dump(dict(tag=tag, wall_s=time.time() - t0, momentum_ratio_step0=float(ratio)),
              open(SCR / f"run_{tag}.json", "w"))
    log(f"[run] {tag}: {time.time() - t0:.1f}s, rms psi {psi.std():.3f}, |<A>|/rms {ratio:.1e}")


# ------------------------------------------------------------------------------------------------
def fields_of(psi):
    q = g0.q_grid_np()
    pos = jnp.asarray(((q + psi) % BOX).reshape(-1, 3))
    del q
    from discodj.core.scatter_and_gather import scatter
    dens = scatter(jnp.zeros((RES,) * 3, jnp.float64), pos, N_PART, RES, BOX, dtype_num=64,
                   worder=2, chunk_size=CHUNK)
    out = {"density": g0.fft_host(dens)}
    dens_h = onp.asarray(dens)
    del dens, pos
    kv = kgrid()
    out["divpsi"] = sum(1j * kv[a] * g0.fft_host(psi[..., a]) for a in range(3))
    return out, dens_h


def compare(tag, ref_tag, cache):
    for t in (tag, ref_tag):
        if t not in cache:
            p = onp.load(SCR / f"psi_{t}.npy") if not t.startswith("IC_") else \
                onp.load(SCR / f"psi1_{t[3:]}.npy")
            f, dh = fields_of(p) if not t.startswith("IC_") else ({"divpsi": sum(
                1j * kv * g0.fft_host(p[..., a]) for a, kv in enumerate(kgrid()))}, None)
            cache[t] = (p, f, dh)
    pa, fa, _ = cache[tag]
    pb, fb, _ = cache[ref_tag]
    d = pa - pb
    d -= BOX * onp.round(d / BOX)
    dm = onp.sqrt((d ** 2).sum(-1)).ravel()
    res = dict(tag=tag, ref=ref_tag, dpsi_median=float(onp.median(dm)),
               dpsi_p95=float(onp.percentile(dm, 95)))
    res["spectra"] = {k: {kk: v.tolist() for kk, v in g0.shell(fa[k], fb[k]).items()}
                      for k in fa}
    for b, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO)):
        res[b] = {k: g0._band_err(res["spectra"][k], kb) for k in fa}
    json.dump(res, open(SCR / f"cmp_{tag}__vs_{ref_tag}.json", "w"))
    s = res["k<0.7"]
    log(f"[cmp] {tag:8s} vs {ref_tag:8s}: |dPsi| med {res['dpsi_median']:.2e} p95 "
        f"{res['dpsi_p95']:.2e}; " + "; ".join(
            f"{k} max|P-1| {s[k]['maxdP']:.2e} max(1-r) {s[k]['max_1mr']:.2e}" for k in fa))
    return res


def analyze():
    cache = {}
    # REF absolute check (READ FIRST, output end)
    p = onp.load(SCR / f"psi_{REF_TAG}.npy")
    f, dh = fields_of(p)
    sd, sk, mx, f10 = calibration.assert_evolved_is_nonlinear(dh, label="REF z=0.5 density",
                                                              raise_on_fail=True)
    json.dump(dict(sigma=sd, skew=sk, max=mx, frac_gt10=f10), open(SCR / "ref_stats.json", "w"))
    cache[REF_TAG] = (p, f, None)
    compare(REF50_TAG, REF_TAG, cache)
    cache.pop(REF50_TAG)
    for arm in ARMS:
        for n in N_STEPS:
            compare(f"{arm}_n{n}", REF_TAG, cache)
    cache.pop(REF_TAG)
    for n in N_STEPS:
        for arm in ARMS[1:]:
            compare(f"{arm}_n{n}", f"a_n{n}", cache)
            cache.pop(f"{arm}_n{n}")
        cache.pop(f"a_n{n}")
    # the input difference itself (IC Psi_1, D=1 units)
    for arm in ARMS[1:]:
        compare(f"IC_{arm}", "IC_a", cache)
        cache.pop(f"IC_{arm}")


def prep_e():
    """Follow-up arm (e): fully FFT-free IC = arm d's psi_1 + hyppm.ic.lpt2 psi_2 (built from psi1_d).
    Arm (z): ZA yardstick (arm a's psi_1, psi_2 = 0), the G0-style 2LPT-correction size on this
    noise field."""
    from hyppm.ic import lpt2, synthesis as sy
    from hyppm.ic.metrics import shell_stats_vec
    h = DX
    pk = gf.load_pk()
    t0 = time.time()
    f2 = lpt2.fit_poisson(h)
    pspec = lpt2.poisson_spec(f2)
    c2 = lpt2.fit_poisson_coarse(f2, pk)
    ttaps = lpt2.tidal_taps(h)
    dtaps = sy.deriv_taps(h, 0.5 * onp.pi / h)
    p1d = jnp.asarray(onp.moveaxis(onp.load(SCR / "psi1_d.npy"), -1, 0))
    S2, p2 = jax.jit(lambda p: lpt2.lpt2_periodic(p, pspec, c2, ttaps, dtaps))(p1d)
    p2 = onp.asarray(p2); del S2, p1d
    log(f"[prep_e] lpt2 chain {time.time() - t0:.0f}s (incl. fits/compile)")
    ref = onp.moveaxis(onp.load(SCR / "psi2.npy"), -1, 0)
    kF = 2 * onp.pi / BOX
    edges = onp.r_[onp.geomspace(kF * 0.999, 0.1, 8)[:-1], onp.geomspace(0.1, 0.45, 6)[:-1],
                   onp.geomspace(0.45, 1.045, 4)]
    st = shell_stats_vec(p2, ref, h, edges=edges)
    for k, P, r in zip(st["k"], st["P_ratio"], st["one_minus_r"]):
        log(f"[prep_e] psi2_e vs fft_2lpt psi_2_ex  k={k:.3f}  P-1={P - 1:+.2e}  1-r={r:.2e}")
    rel = float(onp.sqrt(((p2 - ref) ** 2).sum() / (ref ** 2).sum()))
    log(f"[prep_e] rms psi2_e {p2.std():.4f} vs {ref.std():.4f}; rel rms diff {rel:.3e}")
    onp.save(SCR / "psi2_e.npy", onp.moveaxis(p2, 0, -1))
    json.dump(dict(psi2_e_vs_fft2lpt_shell=st, rel_rms=rel, rms_psi2_e=float(p2.std()),
                   rms_psi2_fft=float(ref.std())), open(SCR / "prep_e.json", "w"), indent=1)


def analyze_e():
    cache = {}
    p = onp.load(SCR / f"psi_{REF_TAG}.npy")
    cache[REF_TAG] = (p, fields_of(p)[0], None)
    for arm in ("e", "z"):
        for n in N_STEPS:
            compare(f"{arm}_n{n}", REF_TAG, cache)
    cache.pop(REF_TAG)
    for n in N_STEPS:
        for arm, ref in (("e", "a"), ("e", "d"), ("z", "a"), ("d", "a")):
            compare(f"{arm}_n{n}", f"{ref}_n{n}", cache)
        cache.clear()


def report_e():
    C = {q.stem[4:]: json.load(open(q)) for q in SCR.glob("cmp_*.json")}

    def row(key):
        c = C[key]
        return {b: dict(dpsi_median=c["dpsi_median"], dpsi_p95=c["dpsi_p95"], **c[b])
                for b in ("k<0.7", "k<=0.3")}

    doc = json.load(open(OUT_JSON))
    doc["followup_arm_e"] = dict(
        arms=dict(e="fully FFT-free IC: psi_1 = arm d; psi_2 = hyppm.ic.lpt2.lpt2_periodic(psi1_d) "
                    "(fit_poisson/poisson_spec/fit_poisson_coarse, tidal_taps, deriv_taps 0.5 pi/h)",
                  z="ZA yardstick: arm a's psi_1, psi_2 = 0 (grad_inv_mu2 = 0)"),
        ic_psi2_check=json.load(open(SCR / "prep_e.json")),
        e_vs_REF={f"e_n{n}": row(f"e_n{n}__vs_{REF_TAG}") for n in N_STEPS},
        z_vs_REF={f"z_n{n}": row(f"z_n{n}__vs_{REF_TAG}") for n in N_STEPS},
        same_schedule={f"{a}_n{n}_vs_{b}": row(f"{a}_n{n}__vs_{b}_n{n}")
                       for n in N_STEPS for a, b in (("e", "a"), ("e", "d"), ("z", "a"))},
        spectra_same_schedule={f"{a}_n{n}_vs_{b}": C[f"{a}_n{n}__vs_{b}_n{n}"]["spectra"]
                               for n in N_STEPS for a, b in (("e", "a"), ("e", "d"), ("z", "a"))},
    )
    tmp = OUT_JSON.with_suffix(".json.tmp")
    json.dump(doc, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)
    log(f"[report_e] wrote followup_arm_e into {OUT_JSON}")


def report():
    prep_info = json.load(open(SCR / "prep.json"))
    C = {p.stem[4:]: json.load(open(p)) for p in SCR.glob("cmp_*.json")}
    runs = {p.stem[4:]: json.load(open(p)) for p in SCR.glob("run_*.json")}

    def row(key):
        c = C[key]
        return {b: dict(dpsi_median=c["dpsi_median"], dpsi_p95=c["dpsi_p95"], **c[b])
                for b in ("k<0.7", "k<=0.3")}

    doc = dict(
        gate="G11",
        question="Do DoG-exact (spectral) Psi_1 displacements produce a measurable start-up "
                 "transient when handed to the stencil-based PM force? (plan sec 4 G11, hazard H8)",
        setup=dict(box=BOX, n_part=f"{RES}^3", res_pm=RES, a_init=A_INI, z_eval=0.5,
                   noise="jax.random.normal(PRNGKey(7), (512,)^3, float64), one field for all arms",
                   target="delta_hat = sqrt(P/h^3) eps_hat, P = hyppm.ic.gauss_fit.load_pk() "
                          "(Quijote EH, a=1)",
                   psi2="shared: local_2lpt.fft_2lpt(delta)[1] (dealiased)",
                   arms=dict(a="fft_2lpt psi_1 of delta (= i k T_phi eps)",
                             b="a x W(|k|), W = shell mean of (s.k)/|lambda_disc|, "
                               "s_i = sin(k_i h)/h (radial pre-warp to -D1/lambda_disc)",
                             c="-D1_symbol delta_hat / lambda_disc mode by mode",
                             d="two-level FFT-free synthesis as g6.py (G1_profile k_s=0.25, coif3 "
                               "F=4, fit_coarse rmax=200 dr=6 screen_min=5 ppd=3 cw=0.3, "
                               "n_cycles=16, nc=2); its psi output"),
                   force="elliptic limit of production force (tests/gates/g0.accel): FFT with "
                         "lambda_disc + D1_symbol, CIC; float64",
                   stepper="bullfrog.resolve + run_steps(mode='loop')",
                   bins="dk = 2 k_F, shell-aggregated before ratioing; bands by bin upper edge"),
        calibration=dict(prep_info, ref_evolved_z05=json.load(open(SCR / "ref_stats.json"))),
        runs=runs,
        ref_convergence=row(f"{REF50_TAG}__vs_{REF_TAG}"),
        vs_REF={f"{a}_n{n}": row(f"{a}_n{n}__vs_{REF_TAG}") for a in ARMS for n in N_STEPS},
        vs_arm_a_same_schedule={f"{a}_n{n}": row(f"{a}_n{n}__vs_a_n{n}")
                                for a in ARMS[1:] for n in N_STEPS},
        input_difference_IC_psi1={a: row(f"IC_{a}__vs_IC_a") for a in ARMS[1:]},
    )
    # full per-bin spectra of the same-schedule comparisons (small)
    doc["spectra_same_schedule"] = {f"{a}_n{n}": C[f"{a}_n{n}__vs_a_n{n}"]["spectra"]
                                    for a in ARMS[1:] for n in N_STEPS}
    doc["k_bin_centres"] = (0.5 * (EDGES[1:] + EDGES[:-1])).tolist()
    tmp = OUT_JSON.with_suffix(".json.tmp")
    json.dump(doc, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)
    log(f"[report] wrote {OUT_JSON}")


# ------------------------------------------------------------------------------------------------
# N1: the ten HS collapse operators O_4..O_13 on the FFT-free arms (d, e) and the ZA yardstick (z)
# against arm (a), same schedule. Weights exactly as tests/gates/g0.py:prep builds them (barrier
# sc, centroid raw, peak weight hessian, TSC on the 512 mesh), but from THIS gate's delta_L (the
# exact spectral delta of eps PRNGKey(7), SCR/delta.npy), identical for every arm.
N1_ARMS = ("d", "e", "z")
N1_PAIRS = tuple((a, "a") for a in N1_ARMS)


def _n1_pin_hs_env():
    # pin the collapse-basis configuration to G0's, never inherit it from the shell
    os.environ["HS_BARRIER"] = "sc"
    os.environ["HS_CENTROID"] = "raw"
    os.environ["HS_PEAKW"] = "hessian"
    os.environ["HS_VNORM"] = "0"
    os.environ["HS_RES"] = str(RES)
    os.environ["HS_DTYPE"] = "32"                    # G0 ran on the module default (float32 cascade)
    os.environ.pop("HS_PEAKSHARP", None)
    os.environ["HS_REAL"] = "legacy"
    sys.path.insert(0, str(REPO / "investigations"))
    import hs_s2_headtohead as s2
    assert (s2.RES == RES and s2.CENTROID == "raw" and s2.PEAKW == "hessian" and not s2.VNORM
            and s2.PEAKSHARP == 1.0 and abs(s2.BOX - BOX) < 1e-9)
    return s2


def prep_n1():
    s2 = _n1_pin_hs_env()
    from hyppm.tracer import halo_surrogate as hs
    t0 = time.time()
    delta = onp.load(SCR / "delta.npy")
    s8, ratio = calibration.assert_linear_amplitude(delta, BOX, sigma8_expected=0.834,
                                                    label="G11 delta (eps key 7, D=1)")
    log(f"[prep_n1] std(delta) = {delta.std():.4f} (prep.json: "
        f"{json.load(open(SCR / 'prep.json'))['std_delta']:.4f})")
    assert delta.std() > 1.0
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
    g0dir = SCR.parent / "g0"
    lv_done, wstats = [], {}
    for idx, pos, w in s2.collapse_site_iter(delta, zero, ladder, B, tau):
        wn = onp.asarray(w, dtype=onp.float64)
        onp.save(SCR / f"collapse_w_{idx:02d}.npy", wn)
        st = dict(sum=float(wn.sum()), frac_nonzero=float((wn > 0).mean()), max=float(wn.max()))
        g0f = g0dir / f"collapse_w_{idx:02d}.npy"
        if g0f.exists():                          # absolute cross-check: Quijote real0 phases
            wq = onp.load(g0f)
            st.update(g0_quijote_sum=float(wq.sum()), g0_quijote_frac_nonzero=float((wq > 0).mean()))
            del wq
        wstats[int(idx)] = st
        log(f"[prep_n1] O_{idx}: sum w {st['sum']:.4e} (G0 Quijote real0: "
            f"{st.get('g0_quijote_sum', float('nan')):.4e}), frac>0 {st['frac_nonzero']:.4f}")
        lv_done.append(int(idx))
        del pos, w, wn
    json.dump(dict(sigma8=float(s8), sigma8_ratio=float(ratio), levels=lv_done, barrier="sc",
                   centroid="raw", peakw="hessian", worder=3, sigma_B=sigma_B, weights=wstats),
              open(SCR / "prep_n1.json", "w"), indent=1)
    log(f"[prep_n1] done in {time.time() - t0:.0f}s")


def analyze_n1():
    s2 = _n1_pin_hs_env()
    lvls = json.load(open(SCR / "prep_n1.json"))["levels"]
    q = g0.q_grid_np()
    for n in N_STEPS:
        t0 = time.time()
        arms = ("a",) + N1_ARMS
        pos = {}
        for arm in arms:
            p = onp.load(SCR / f"psi_{arm}_n{n}.npy")
            pos[arm] = jnp.asarray(((q + p) % BOX).reshape(-1, 3))
            del p
        res = {f"{a}_n{n}__vs_{b}_n{n}": dict(spectra={}) for a, b in N1_PAIRS}
        # density re-measured through this path: must reproduce the stored cmp_*.json exactly
        from discodj.core.scatter_and_gather import scatter
        F = {}
        for arm in arms:
            dens = scatter(jnp.zeros((RES,) * 3, jnp.float64), pos[arm], N_PART, RES, BOX,
                           dtype_num=64, worder=2, chunk_size=CHUNK)
            F[arm] = g0.fft_host(dens); del dens
        for a, b in N1_PAIRS:
            res[f"{a}_n{n}__vs_{b}_n{n}"]["spectra"]["density"] = {
                kk: v.tolist() for kk, v in g0.shell(F[a], F[b]).items()}
        for lv in lvls:
            t1 = time.time()
            w = jnp.asarray(onp.load(SCR / f"collapse_w_{lv:02d}.npy"))
            F = {}
            for arm in arms:
                m = s2.deposit(pos[arm], w)
                F[arm] = g0.fft_host(s2.as_contrast(m)); del m
            for a, b in N1_PAIRS:
                res[f"{a}_n{n}__vs_{b}_n{n}"]["spectra"][f"C{lv}"] = {
                    kk: v.tolist() for kk, v in g0.shell(F[a], F[b]).items()}
            del w, F
            s = res[f"d_n{n}__vs_a_n{n}"]["spectra"][f"C{lv}"]
            e03 = g0._band_err(s, K_LO)
            log(f"[analyze_n1] N={n} O_{lv}: d vs a k<=0.3 max|P-1| {e03['maxdP']:.2e} "
                f"max(1-r) {e03['max_1mr']:.2e}  ({time.time() - t1:.0f}s)")
        for key, r in res.items():
            for b, kb in (("k<0.7", K_MAX), ("k<=0.3", K_LO)):
                r[b] = {f: g0._band_err(sp, kb) for f, sp in r["spectra"].items()}
            old = json.load(open(SCR / f"cmp_{key}.json"))
            chk = {b: dict(maxdP_new=r[b]["density"]["maxdP"], maxdP_stored=old[b]["density"]["maxdP"],
                           max_1mr_new=r[b]["density"]["max_1mr"],
                           max_1mr_stored=old[b]["density"]["max_1mr"]) for b in ("k<0.7", "k<=0.3")}
            r["density_reproduces_stored_cmp"] = chk
            log(f"[analyze_n1] {key}: density check {chk['k<0.7']}")
            json.dump(r, open(SCR / f"n1_{key}.json", "w"))
        del pos
        log(f"[analyze_n1] N={n} done in {time.time() - t0:.0f}s")


P10_TEXT = ("Every operator satisfies |dP| <= 5e-4 and 1-r <= 1e-6 at k <= 0.3 for (d) vs (a). "
            "Confidence 0.8. Falsified if any operator exceeds 5e-3.")


def report_n1():
    prep = json.load(open(SCR / "prep_n1.json"))
    table, spectra, worst = {}, {}, (None, -1.0, None)
    verdict_pass, verdict_false = True, False
    for n in N_STEPS:
        for a, b in N1_PAIRS:
            key = f"{a}_n{n}__vs_{b}_n{n}"
            r = json.load(open(SCR / f"n1_{key}.json"))
            table[f"{a}_n{n}_vs_{b}"] = {bd: r[bd] for bd in ("k<0.7", "k<=0.3")}
            table[f"{a}_n{n}_vs_{b}"]["density_reproduces_stored_cmp"] = r["density_reproduces_stored_cmp"]
            spectra[f"{a}_n{n}_vs_{b}"] = r["spectra"]
            if a == "d":
                for f, e in r["k<=0.3"].items():
                    if not f.startswith("C"):
                        continue
                    if e["maxdP"] > 5e-4 or e["max_1mr"] > 1e-6:
                        verdict_pass = False
                    if e["maxdP"] > 5e-3 or e["max_1mr"] > 5e-3:
                        verdict_false = True
                    sc = max(e["maxdP"] / 5e-4, e["max_1mr"] / 1e-6)
                    if sc > worst[1]:
                        worst = (f"O_{f[1:]} (N={n})", sc, e)
    outcome = "falsified" if verdict_false else ("pass" if verdict_pass else "intermediate")
    doc = json.load(open(OUT_JSON))
    doc["N1_collapse_operators"] = dict(
        question="Collapse operators O_4..O_13 on the FFT-free arms: (d) vs (a), (e) vs (a), and the "
                 "ZA yardstick (z) vs (a), same schedule, N = 6 and 10",
        weights="HS O_4..O_13 exactly as tests/gates/g0.py prep (barrier sc, centroid raw, peakw "
                "hessian, TSC worder=3 on the 512 mesh, S_l from HS_S0_GATES_res128, sigma_B from "
                "HS_C1_S1_res512), built from THIS gate's delta (eps PRNGKey(7), SCR/delta.npy), "
                "identical for every arm; positions q + Psi_arm at z = 0.5",
        bins="dk = 2 k_F, shell-aggregated before ratioing; band membership by bin upper edge",
        weight_calibration=prep,
        per_operator=table,
        prediction_P10=P10_TEXT,
        P10_outcome=dict(outcome=outcome, worst_d_vs_a_k_le_0p3=dict(
            operator=worst[0], ratio_to_pass_bound=worst[1], errors=worst[2])),
        spectra=spectra,
    )
    tmp = OUT_JSON.with_suffix(".json.tmp")
    json.dump(doc, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)
    log(f"[report_n1] P10: {outcome}; worst {worst[0]} ({worst[1]:.2f}x pass bound) {worst[2]}")
    log(f"[report_n1] wrote N1_collapse_operators into {OUT_JSON}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("prep_n1", "analyze_n1", "report_n1"):
        {"prep_n1": prep_n1, "analyze_n1": analyze_n1, "report_n1": report_n1}[cmd]()
        raise SystemExit(0)
    if cmd == "prep":
        prep()
    elif cmd == "run":
        for n in sys.argv[3:]:
            run(sys.argv[2], int(n))
    elif cmd == "analyze":
        analyze()
    elif cmd == "report":
        report()
    elif cmd == "prep_e":
        prep_e()
    elif cmd == "analyze_e":
        analyze_e()
    elif cmd == "report_e":
        report_e()
    else:
        raise SystemExit(__doc__)
