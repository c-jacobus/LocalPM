"""Wave (W) vs split multigrid (S-G0) gravity on the Quijote whole-box harness (GRAVITY_SPLIT_SOLVER.md
G3/G4, periodic geometry): same ICs (Quijote real phases, z = 127), same 512^3 particles, same
512^3 CIC deposit/gather, same BullFrog N_P = 8 schedule via `hyppm.bullfrog.run_steps`. Only the
force differs:

  W       production damped wave: phi carried across steps (FFT warm start at a_ini), m_n substeps of
          the CFL deta per step, tau = critical damping at k_F; 7-point Laplacian, 2nd-order gradient
          (`driver.field_subcycle` + `kernelsplit.short_range_acceleration`) -- run_no_split's force.
  W-conv  W's own converged operator, solved exactly each step (FFT with the 7-point symbol): isolates
          W's relaxation error from its discretisation.
  S-G0    split: L0 multigrid long range (alpha = 1.8, 4th order by defect correction, quintic
          transfers, n_V = n_DC = 2; periodic here) + Gaussian-sum short range (eps = 0, provisional).
          No solver state across steps.
  REF     exact spectral force, i k rho_hat / k^2 (diagnostic only).

    python investigations/gravity_split_quijote.py static          (force response on a random field)
    python investigations/gravity_split_quijote.py run ARM         (dynamics -> delta at z = 0, cached)
    python investigations/gravity_split_quijote.py compare         (vs Quijote, figure)
"""
import json
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from hyppm import driver, bullfrog, hyperbolic, kernelsplit  # noqa: E402
from hyppm.operators import gradient  # noqa: E402
from hyppm.gravity.split import long_range as lr, short_range_gsum as sg  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
OUT = "/pscratch/sd/c/cjacobus/hyppm_runs/gravity_split_quijote"
BOX, RES = 1000.0, 512
DX = BOX / RES
ALPHA = float(os.environ.get("GS_ALPHA", 1.8))
EPS_DX = float(os.environ.get("GS_EPS_DX", 0.0))      # softening eps in units of the fine dx (default 0)
SHORT = os.environ.get("GS_SHORT", "dog")
WORDER = int(os.environ.get("GS_WORDER", 2))           # dynamics deposit/gather: 2 = CIC (default), 3 = TSC               # "dog" (8 passes/term) or "potential" (3/term + 1 derivative)


# ----------------------------------------------------------------------------- mesh forces
def _k(n, d):
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=d)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=d)
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def make_forces(n=RES, d=DX, dtype=jnp.float32):
    """Mesh force functions rho -> (3, n, n, n) for each arm (W is handled in the runner)."""
    KX, KY, KZ = _k(n, d)
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    lam = (4 / d ** 2) * (onp.sin(KX * d / 2) ** 2 + onp.sin(KY * d / 2) ** 2 + onp.sin(KZ * d / 2) ** 2)
    inv_lam = jnp.asarray(onp.where(lam > 0, -1.0 / onp.where(lam > 0, lam, 1), 0.0), dtype)   # phi = -rho/lam
    ik_over_k2 = [jnp.asarray(onp.where(K2 > 0, Kc / onp.where(K2 > 0, K2, 1), 0.0), dtype) for Kc in (KX, KY, KZ)]
    if SHORT == "potential":
        spec, info = sg.fit_kernel_potential(ALPHA, d, eps=EPS_DX * d)
        short = lambda r: sg.force_periodic_potential(r, spec)
    else:
        spec, info = sg.fit_kernel(ALPHA, d, eps=EPS_DX * d)
        short = lambda r: sg.force_periodic(r, spec)

    def f_wconv(rho):
        phi = jnp.fft.irfftn(jnp.fft.rfftn(rho) * inv_lam, s=rho.shape)
        return jnp.stack([-gradient(phi, d, axis=a) for a in range(3)])

    def f_ref(rho):
        fr = jnp.fft.rfftn(rho)
        return jnp.stack([jnp.fft.irfftn(1j * c * fr, s=rho.shape) for c in ik_over_k2])

    def f_split(rho):
        FL = lr.long_range_force_periodic(rho, d, F=4, alpha=ALPHA, order=5, n_v=2, n_dc=2)
        return (FL + short(rho)).astype(rho.dtype)

    def f_long(rho):
        return lr.long_range_force_periodic(rho, d, F=4, alpha=ALPHA, order=5, n_v=2, n_dc=2)

    return dict(wconv=f_wconv, ref=f_ref, split=f_split, long=f_long,
                short=short), info


def static():
    """Force response on a random field: per |k| shell, coherent ratio <F.F_ref>/<F_ref^2> and 1-r."""
    n = 256
    fs, info = make_forces(n, DX, jnp.float64)
    print("S-G0 kernel:", {k: v for k, v in info.items() if k not in ("coeffs",)}, flush=True)
    rho = jax.random.normal(jax.random.PRNGKey(0), (n,) * 3, jnp.float64)
    F = {k: onp.asarray(jax.jit(f)(rho)) for k, f in fs.items()}
    KX, KY, KZ = _k(n, DX)
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    w = onp.full(K.shape, 2.0)
    w[..., 0] = w[..., -1] = 1.0
    edges = onp.geomspace(2 * onp.pi / (n * DX) * 0.999, onp.pi / DX, 16)
    fr = [onp.fft.rfftn(c) for c in F["ref"]]
    Pref = sum(w * abs(c) ** 2 for c in fr)
    out = {}
    for name in ("wconv", "split", "long", "short"):
        fa = [onp.fft.rfftn(c) for c in F[name]]
        X = sum(w * (a * b.conj()).real for a, b in zip(fa, fr))
        Pa = sum(w * abs(a) ** 2 for a in fa)
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (K >= lo) & (K < hi)
            rows.append(dict(k=float(onp.sqrt(lo * hi)), ratio=float(X[m].sum() / Pref[m].sum()),
                             one_minus_r=float(1 - X[m].sum() / onp.sqrt(Pa[m].sum() * Pref[m].sum()))))
        out[name] = rows
        print(f"{name:6s} k    " + " ".join(f"{r['k']:.3f}" for r in rows), flush=True)
        print(f"       ratio " + " ".join(f"{r['ratio']:.4f}" for r in rows), flush=True)
        print(f"       1-r   " + " ".join(f"{r['one_minus_r']:.0e}" for r in rows), flush=True)
    os.makedirs(f"{REPO}/results", exist_ok=True)
    json.dump(dict(info=info, response=out), open(f"{REPO}/results/static_force_response{'' if SHORT == 'dog' else '_' + SHORT}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- dynamics
def psi2_cache():
    """psi_2_ex of the harness ICs (unit growth), from delta_1 = -div psi_1 (spectral) through the
    validated `local_2lpt.fft_2lpt` (dealiased). Host/CPU: the dealiased 512^3 solve needs ~34 GiB."""
    from quijote_realphase_wholebox_compare import CACHE_DIR
    from hyppm.ic import local_2lpt
    gp = onp.load(f"{CACHE_DIR}/gp_grid_512.npy").astype(onp.float64)          # (512,512,512,3)
    KX, KY, KZ = _k(RES, DX)
    fd = sum(1j * K * onp.fft.rfftn(gp[..., i]) for i, K in enumerate((KX, KY, KZ)))
    delta1 = -onp.fft.irfftn(fd, s=(RES,) * 3)
    p1, p2 = local_2lpt.fft_2lpt(jnp.asarray(delta1), BOX)
    p1 = onp.asarray(p1)
    print("psi_1 recomputed vs harness gp: rel", float(onp.abs(p1 - gp).max() / onp.abs(gp).max()), flush=True)
    os.makedirs(OUT, exist_ok=True)
    onp.save(f"{OUT}/psi2_grid_512.npy", onp.asarray(p2, onp.float32))


def run(arm):
    from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, A_INI, A_END, N_P, CS, CACHE_DIR
    from discodj import DiscoDJ
    from discodj.core.scatter_and_gather import scatter
    os.makedirs(OUT, exist_ok=True)
    tag = arm + (f"_eps{EPS_DX:g}" if EPS_DX > 0 else "") + ("_tsc" if WORDER == 3 else "")
    out_path = f"{OUT}/delta_{tag}.npy"
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=QUIJOTE_COSMO_KWARGS, precision="double").with_timetables().cosmo
    q = jnp.asarray(onp.load(f"{CACHE_DIR}/q_grid_512.npy").reshape(-1, 3), jnp.float32)
    gp = jnp.asarray(onp.load(f"{CACHE_DIR}/gp_grid_512.npy").reshape(-1, 3), jnp.float32)
    n_part = q.shape[0]
    # Zel'dovich-only ICs, as the whole-box harness (gm = scalar 0: quijote_meshres_sweep_run.py)
    x0, pi0 = driver.initial_state(cosmo, q, gp, jnp.float32(0.0), A_INI)
    x0, pi0 = x0.astype(jnp.float32), pi0.astype(jnp.float32)
    sched = bullfrog.resolve(cosmo, A_INI, A_END, N_P, DX, CS, safety=0.9)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOX))
    shape = (RES,) * 3
    dep = lambda x: scatter(jnp.zeros(shape, jnp.float32), x, n_part, RES, BOX, dtype_num=32, worder=WORDER,
                            chunk_size=RES ** 2)
    from discodj.core.scatter_and_gather import gather

    def gat(Fm, x):
        return jnp.stack([gather(Fm[a], x, n_part_tot=n_part, res=RES, boxsize=BOX, dtype_num=32, worder=WORDER,
                                 chunk_size=RES ** 2) for a in range(3)], axis=-1)

    forces, info = make_forces()
    fm = forces.get(arm.split("_")[0])
    if arm in ("split2lpt", "splitza"):
        # long range from the analytic LPT field at each step's SOURCE epoch (x_mid = x + d1 pi:
        # D_src = D_n + ddrift1_n), short range from the evolved particles
        from hyppm import forcesplit
        p2 = jnp.asarray(onp.load(f"{OUT}/psi2_grid_512.npy").reshape(-1, 3), jnp.float32) if arm == "split2lpt" else None
        a_tab = onp.geomspace(A_INI, A_END, 4000)
        D_tab = onp.asarray([float(cosmo.Dplus(a)) for a in a_tab])
        src = []
        for n in range(N_P):
            Ds = sched.all_D[n] + sched.ddrift1[n]
            a_s = float(onp.interp(Ds, D_tab, a_tab))
            src.append((Ds, float(forcesplit.growth_E(cosmo, a_s)) if p2 is not None else 0.0))
        long_f, short_f = forces["long"], forces["short"]
        lpt_fields = []
        # precomputable once, no dependence on the evolved particles: store the L0 POTENTIAL per
        # step ((RES/4)^3, 8 MB), not the fine force (3 x 512^3 per step = 24 GB for 16 steps)
        l0pot = jax.jit(lambda r: lr.long_range_l0_potential_periodic(r, DX, F=4, alpha=ALPHA, order=5, n_v=2, n_dc=2))
        for Ds, Es in src:
            xl = q + Ds * gp + (Es * p2 if p2 is not None else 0.0)
            lpt_fields.append(l0pot(dep(xl)))
        l0force = jax.jit(lambda p: lr.force_from_l0_potential(p, DX, F=4, order=5))
        step_idx = [0]

    if arm == "w":
        def body(c, carry):
            x, pi, phi, phi_prev = carry
            x_mid = x + c.ddrift1 * pi
            d = dep(x_mid)
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, d, DX, c.deta, CS, tau, c.m)
            A = kernelsplit.short_range_acceleration(phi, x_mid, DX, BOX, RES, dtype_num=32, worder=2)
            pi1 = c.alpha * pi + c.beta * A
            return x_mid + c.ddrift2 * pi1, pi1, phi, phi_prev
        phi0 = driver.fft_poisson_solve(dep(x0), BOX).astype(jnp.float32)
        carry = (x0, pi0, phi0, phi0)
    elif arm in ("split2lpt", "splitza"):
        def body(c, carry):
            x, pi = carry
            n = step_idx[0]
            step_idx[0] += 1
            x_mid = x + c.ddrift1 * pi
            A = gat(l0force(lpt_fields[n]) + short_f(dep(x_mid)), x_mid)
            pi1 = c.alpha * pi + c.beta * A
            return x_mid + c.ddrift2 * pi1, pi1
        carry = (x0, pi0)
    else:
        def body(c, carry):
            x, pi = carry
            x_mid = x + c.ddrift1 * pi
            A = gat(fm(dep(x_mid)), x_mid)
            pi1 = c.alpha * pi + c.beta * A
            return x_mid + c.ddrift2 * pi1, pi1
        carry = (x0, pi0)
    t0 = time.time()
    res = bullfrog.run_steps(sched, carry, body, mode="loop", checkpoint=False)
    x = jax.block_until_ready(res[0])
    t_dyn = time.time() - t0
    from abacus_realphase_wholebox_vs_abacus_res768 import deconvolve_full, scatter_batched
    delta = onp.asarray(scatter_batched(onp.asarray(x), n_part, RES, BOX, 64, 2, batch_size=n_part // 4))
    delta = onp.asarray(deconvolve_full(delta, BOX, worder=2))          # as the harness scores it
    onp.save(out_path, delta.astype(onp.float32))
    meta = dict(arm=arm, seconds=t_dyn, substeps=sum(sched.m_n) if arm == "w" else 0, alpha=ALPHA,
                kernel=info if arm == "split" else None)
    meta["eps_dx"] = EPS_DX
    json.dump(meta, open(f"{OUT}/meta_{tag}.json", "w"), indent=1, default=float)
    print(f"{arm}: dynamics {t_dyn:.1f} s; saved {out_path}", flush=True)


# ----------------------------------------------------------------------------- comparison
ARMS = [("w", "W (damped wave)", "#2a78d6", "-"), ("wconv", "W, converged operator", "#eb6834", "--"),
        ("split", "split multigrid (S-G0)", "#1baf7a", "-"), ("ref", "exact spectral force (REF)", "#eda100", ":")]
BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.0)]


def shells(a, b, edges):
    """Aggregate P_a, P_b, cross per shell FIRST, then the ratio (CLAUDE.md rule)."""
    KX, KY, KZ = _k(a.shape[0], BOX / a.shape[0])
    K = onp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2).ravel()
    w = onp.full((a.shape[0], a.shape[1], a.shape[2] // 2 + 1), 2.0)
    w[..., 0] = w[..., -1] = 1.0
    w = w.ravel()
    fa, fb = onp.fft.rfftn(a).ravel(), onp.fft.rfftn(b).ravel()
    idx = onp.digitize(K, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    nb = len(edges) - 1
    agg = lambda v: onp.bincount(idx[ok], (w * v)[ok], nb)
    Pa, Pb, X, nm = agg(abs(fa) ** 2), agg(abs(fb) ** 2), agg((fa * fb.conj()).real), agg(onp.ones_like(K))
    keep = nm > 0
    return dict(k=onp.sqrt(edges[:-1] * edges[1:])[keep], ratio=(Pa / Pb)[keep],
                one_minus_r=(1 - X / onp.sqrt(Pa * Pb))[keep], Pa=Pa[keep], Pb=Pb[keep], X=X[keep])


def compare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from quijote_realphase_wholebox_compare import CACHE_DIR
    from hyppm.balance_cmaps import balance_red
    from cmap import Colormap
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 14,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                         "ytick.right": True, "axes.linewidth": 1.1, "savefig.facecolor": "white"})
    truth = onp.load(f"{CACHE_DIR}/quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi / DX, 36)
    have = [a for a in ARMS if os.path.exists(f"{OUT}/delta_{a[0]}.npy")]
    fields = {a[0]: onp.load(f"{OUT}/delta_{a[0]}.npy").astype(onp.float64) for a in have}
    stats, table = {}, {}
    for key, *_ in have:
        st = shells(fields[key], truth, edges)
        stats[key] = st
        meta = json.load(open(f"{OUT}/meta_{key}.json"))
        row = dict(seconds=meta["seconds"])
        for lo, hi in BANDS:
            m = (st["k"] > lo) & (st["k"] <= hi)
            # band values aggregate the shells again (sum of powers, then the ratio)
            row[f"{lo}-{hi}"] = dict(P_ratio_minus_1=float(st["Pa"][m].sum() / st["Pb"][m].sum() - 1),
                                     one_minus_r=float(1 - st["X"][m].sum() / onp.sqrt(st["Pa"][m].sum() * st["Pb"][m].sum())),
                                     max_abs_P_ratio_minus_1=float(onp.abs(st["ratio"][m] - 1).max()),
                                     max_one_minus_r=float(st["one_minus_r"][m].max()))
        table[key] = row
        print(f"{key:6s} {meta['seconds']:7.1f} s | " + " | ".join(
            f"k {lo}-{hi}: P-1 {row[f'{lo}-{hi}']['P_ratio_minus_1']:+.2e}, 1-r {row[f'{lo}-{hi}']['one_minus_r']:.1e}"
            for lo, hi in BANDS), flush=True)
    if "w" in fields and "split" in fields:
        ws = shells(fields["split"], fields["w"], edges)
        table["split_vs_w"] = dict(k=ws["k"].tolist(), ratio=ws["ratio"].tolist(), one_minus_r=ws["one_minus_r"].tolist())
    json.dump(table, open(f"{REPO}/results/quijote_wave_vs_multigrid.json", "w"), indent=1)

    fig = plt.figure(figsize=(17, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9])
    tpath = f"{REPO}/results/quijote_force_timing.json"
    tim = json.load(open(tpath)) if os.path.exists(tpath) else {}
    # 1 + delta over a 15.6 Mpc/h slab; the CIC-deconvolved field can dip below -1, hence the floor
    sl = lambda f: onp.log10(onp.maximum(1 + f[:, :, 250:258].mean(2), 0.05))
    panels = [("Quijote N-body", truth)] + [(lab, fields[k]) for k, lab, *_ in have if k in ("w", "split")]
    cm = balance_red().reversed().to_mpl()
    lo_, hi_ = onp.percentile(sl(truth), [0.5, 99.7])
    for i, (lab, f) in enumerate(panels[:3]):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(sl(f).T, origin="lower", extent=[0, BOX, 0, BOX], cmap=cm, vmin=lo_, vmax=hi_)
        ax.set_title(lab)
        ax.set_xlabel(r"$x$ [Mpc/$h$]")
        if i == 0:
            ax.set_ylabel(r"$y$ [Mpc/$h$]")
    fig.colorbar(im, ax=ax, shrink=0.85, label=r"$\log_{10}(1+\delta)$, $z=0$")
    if "w" in fields and "split" in fields:
        ax = fig.add_subplot(gs[0, 3])
        d = fields["split"][:, :, 250:258].mean(2) - fields["w"][:, :, 250:258].mean(2)
        v = onp.percentile(abs(d), 99.5)
        im2 = ax.imshow(d.T, origin="lower", extent=[0, BOX, 0, BOX], cmap=Colormap("cmocean:balance").to_mpl(),
                        vmin=-v, vmax=v)
        ax.set_title("split $-$ W")
        ax.set_xlabel(r"$x$ [Mpc/$h$]")
        fig.colorbar(im2, ax=ax, shrink=0.8, label=r"$\Delta\delta$")
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax2 = fig.add_subplot(gs[1, 2:4])
    for key, lab, col, ls in have:
        st = stats[key]
        cost = f" ({tim[key]['forward_s']:.2f} s/step)" if key in tim else ""
        ax1.semilogx(st["k"], 100 * (st["ratio"] - 1), ls=ls, color=col, lw=2, label=lab + cost)
        ax2.loglog(st["k"], onp.maximum(st["one_minus_r"], 1e-7), ls=ls, color=col, lw=2, label=lab)
    for ax in (ax1, ax2):
        ax.axvline(0.3, color="0.5", lw=0.8, ls="--")
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.set_xlim(edges[0], onp.pi / DX)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_ylim(-30, 10)
    ax1.set_ylabel(r"$P/P_{\rm Quijote}-1$ [%]")
    ax1.legend(frameon=False, fontsize=11, loc="lower left")
    ax2.set_ylabel(r"$1-r(k)$ vs Quijote")
    fig.suptitle(r"Wave vs split multigrid gravity: Quijote 1 Gpc/$h$, $512^3$ particles and mesh, "
                 r"BullFrog $N_P=16$ (the harness schedule), same ICs and deposit/gather; $z=0$", fontsize=14)
    fig.savefig(f"{REPO}/results/gravity_wave_vs_multigrid_quijote.png", dpi=120)
    print(f"{REPO}/results/gravity_wave_vs_multigrid_quijote.png", flush=True)


def timing():
    """Warm per-step force cost at 512^3 float32, forward and forward+VJP: the split force (whole
    mesh force, rho -> F) vs W's field solve for the production step mix (field_subcycle with each
    step's own m, summed over the N_P steps, then divided by N_P) plus its 2nd-order gradient."""
    from quijote_realphase_wholebox_compare import QUIJOTE_COSMO_KWARGS, A_INI, A_END, N_P, CS
    from discodj import DiscoDJ
    cosmo = DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=QUIJOTE_COSMO_KWARGS, precision="double").with_timetables().cosmo
    sched = bullfrog.resolve(cosmo, A_INI, A_END, N_P, DX, CS, safety=0.9)
    tau = float(hyperbolic.critical_damping(CS, 2 * onp.pi / BOX))
    rho = jax.random.normal(jax.random.PRNGKey(0), (RES,) * 3, jnp.float32)
    forces, _ = make_forces()

    def t(fn, *a, reps=3):
        jax.block_until_ready(fn(*a))
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(*a))
            ts.append(time.perf_counter() - t0)
        return float(onp.median(ts))
    out = {}
    for name in ("split", "long", "short", "ref", "wconv"):
        f = jax.jit(forces[name])
        g = jax.jit(jax.grad(lambda r, f=f: jnp.sum(f(r) ** 2)))
        out[name] = dict(forward_s=t(f, rho))
        try:
            out[name]["grad_s"] = t(g, rho)
        except Exception as ex:  # noqa: BLE001
            out[name]["grad_error"] = str(ex)[:160]
        print(name, out[name], flush=True)
    wsum_f = wsum_g = 0.0
    for m, de in sorted(set(zip(sched.m_n, sched.deta_n))):
        cnt = sum(1 for mm, dd in zip(sched.m_n, sched.deta_n) if (mm, dd) == (m, de))
        f = jax.jit(lambda r, p, m=m, de=de: jnp.stack([-gradient(driver.field_subcycle(p, p, r, DX, float(de), CS, tau, m)[0], DX, axis=a) for a in range(3)]))
        g = jax.jit(jax.grad(lambda r, p, f=f: jnp.sum(f(r, p) ** 2)))
        wsum_f += cnt * t(f, rho, rho, reps=2)
        wsum_g += cnt * t(g, rho, rho, reps=2)
    out["w"] = dict(forward_s=wsum_f / len(sched.m_n), grad_s=wsum_g / len(sched.m_n), m_n=list(sched.m_n))
    print("w (mean per step)", out["w"], flush=True)
    json.dump(out, open(f"{REPO}/results/quijote_force_timing.json", "w"), indent=1)


def soft():
    """Softening scan: split S-G0 with eps = 0 .. 1 dx, late-time P(k) and r(k) against Quijote."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from quijote_realphase_wholebox_compare import CACHE_DIR
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "axes.labelsize": 14, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    truth = onp.load(f"{CACHE_DIR}/quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi / DX, 36)
    runs = [("0", "split"), ("0.25", "split_eps0.25"), ("0.5", "split_eps0.5"), ("0.75", "split_eps0.75"),
            ("1", "split_eps1")]
    # sequential blues, light -> dark with eps; REF in the categorical yellow, dotted
    blues = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
    out = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    for (e, tag), col in zip(runs, blues):
        st = shells(onp.load(f"{OUT}/delta_{tag}.npy").astype(onp.float64), truth, edges)
        out[e] = {b: dict(P_ratio_minus_1=float(st["Pa"][(st["k"] > lo) & (st["k"] <= hi)].sum()
                                                / st["Pb"][(st["k"] > lo) & (st["k"] <= hi)].sum() - 1),
                          one_minus_r=float(1 - st["X"][(st["k"] > lo) & (st["k"] <= hi)].sum() / onp.sqrt(
                              st["Pa"][(st["k"] > lo) & (st["k"] <= hi)].sum() * st["Pb"][(st["k"] > lo) & (st["k"] <= hi)].sum())))
                  for b, (lo, hi) in zip(["<=0.1", "0.1-0.3", "0.3-0.5", "0.5-1"], BANDS)}
        a1.semilogx(st["k"], 100 * (st["ratio"] - 1), color=col, lw=2, label=rf"$\epsilon$ = {e} dx")
        a2.loglog(st["k"], st["one_minus_r"], color=col, lw=2, label=rf"$\epsilon$ = {e} dx")
        print(f"eps {e} dx: " + " | ".join(f"{b}: P-1 {v['P_ratio_minus_1']:+.2e} 1-r {v['one_minus_r']:.1e}"
                                           for b, v in out[e].items()), flush=True)
    st = shells(onp.load(f"{OUT}/delta_ref.npy").astype(onp.float64), truth, edges)
    a1.semilogx(st["k"], 100 * (st["ratio"] - 1), color="#eda100", lw=2, ls=":", label="exact spectral (REF)")
    a2.loglog(st["k"], st["one_minus_r"], color="#eda100", lw=2, ls=":", label="exact spectral (REF)")
    for a in (a1, a2):
        a.axvline(0.3, color="0.5", lw=0.8, ls="--")
        a.set_xlabel(r"$k$ [$h$/Mpc]")
        a.set_xlim(edges[0], onp.pi / DX)
    a1.axhline(0, color="k", lw=0.8)
    a1.set_ylim(-35, 5)
    a1.set_ylabel(r"$P/P_{\rm Quijote}-1$ [%]")
    a2.set_ylabel(r"$1-r(k)$ vs Quijote")
    a1.legend(frameon=False, fontsize=11, loc="lower left")
    fig.suptitle(r"Split multigrid gravity: Gaussian softening $\epsilon$ from 0 to the fine grid dx "
                 r"(1.95 Mpc/$h$), Quijote 1 Gpc/$h$ $512^3$, $z=0$", fontsize=13)
    fig.savefig(f"{REPO}/results/gravity_split_softening_scan.png", dpi=120)
    json.dump(out, open(f"{REPO}/results/softening_scan.json", "w"), indent=1)


def spectra():
    """Single-box vs chunked split gravity against the 1 Gpc/h Quijote N-body box: P/P_Q - 1 and 1 - r."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from quijote_realphase_wholebox_compare import CACHE_DIR
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "axes.labelsize": 14, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    truth = onp.load(f"{CACHE_DIR}/quijote_true_delta_deconv_res512_z0.npy").astype(onp.float64)
    edges = onp.geomspace(2 * onp.pi / BOX * 0.999, onp.pi / DX, 36)
    # categorical slots in fixed order; the chunked arm is the new one, dashed; references dotted
    arms = [("w", "W, damped wave (single box)", "#2a78d6", "-"),
            ("chunked2x2x2_b32", "split, CHUNKED 2x2x2 (500 Mpc/h + 62.5 Mpc/h buffers), 2LPT long range", "#eb6834", "--"),
            ("split", "split, single box, long range from particles", "#1baf7a", "-"),
            ("ref", "exact spectral force (single box)", "#eda100", ":"),
            ("split2lpt", "split, single box, 2LPT long range (CIC)", "#e87ba4", "-"),
            ("singlebox_tsc_2lpt", "split, single box, 2LPT long range, TSC (chunk code, 1 chunk)", "#7a5cd6", "-.")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True)
    out = {}
    for key, lab, col, ls in arms:
        f = f"{OUT}/delta_{key}.npy"
        if not os.path.exists(f):
            continue
        st = shells(onp.load(f).astype(onp.float64), truth, edges)
        out[key] = {f"{lo}-{hi}": dict(
            P_ratio_minus_1=float(st["Pa"][(st["k"] > lo) & (st["k"] <= hi)].sum() / st["Pb"][(st["k"] > lo) & (st["k"] <= hi)].sum() - 1),
            one_minus_r=float(1 - st["X"][(st["k"] > lo) & (st["k"] <= hi)].sum() / onp.sqrt(
                st["Pa"][(st["k"] > lo) & (st["k"] <= hi)].sum() * st["Pb"][(st["k"] > lo) & (st["k"] <= hi)].sum())))
            for lo, hi in BANDS}
        a1.semilogx(st["k"], 100 * (st["ratio"] - 1), color=col, ls=ls, lw=2, label=lab)
        a2.loglog(st["k"], st["one_minus_r"], color=col, ls=ls, lw=2, label=lab)
        print(f"{key:18s} " + " | ".join(f"{b}: P-1 {v['P_ratio_minus_1']:+.2e} 1-r {v['one_minus_r']:.1e}" for b, v in out[key].items()), flush=True)
    for a in (a1, a2):
        a.axvline(0.3, color="0.5", lw=0.8, ls="--")
        a.set_xlabel(r"$k$ [$h$/Mpc]")
        a.set_xlim(edges[0], onp.pi / DX)
    a1.axhline(0, color="k", lw=0.8)
    a1.set_ylim(-30, 5)
    a1.set_ylabel(r"$P/P_{\rm Quijote}-1$ [%]")
    a2.set_ylabel(r"$1-r(k)$ vs Quijote")
    a1.legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.suptitle(r"Single-box vs chunked split gravity against Quijote N-body: 1 Gpc/$h$, $512^3$, "
                 r"BullFrog $N_P=16$, same ICs; $z=0$", fontsize=13)
    fig.savefig(f"{REPO}/results/gravity_split_chunked_vs_single_quijote.png", dpi=120)
    json.dump(out, open(f"{REPO}/results/chunked_vs_single_quijote.json", "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "static":
        static()
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "spectra":
        spectra()
    elif cmd == "psi2":
        psi2_cache()
    elif cmd == "soft":
        soft()
    elif cmd == "timing":
        timing()
    elif cmd == "compare":
        compare()
