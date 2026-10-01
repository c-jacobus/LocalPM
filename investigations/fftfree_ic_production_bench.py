"""Production forward pass on ONE 1 Gpc/h chunk at 512 cells/Gpc, with the IC stage swappable
between the global-FFT 2LPT that production uses today and the FFT-free path (`hyppm/ic`).

Forward model: open-boundary `hyppm.chunked.run_chunk` (buffer, 2LPT ghosts on a decoupled coarse
ghost mesh, inflow BC, Option-A 3.5-e-fold substep budget, float32) exactly as
`lightcone_hmc_collapse.py` calls it, then the collapse-tracer galaxy painting of
`hs_collapse_anneal.make_collapse_forward_at_s`: plane-parallel redshift-space positions along z
at z = 0, collapse-ladder (SC barrier, sec-46 coefficients) weights from the local linear field,
TSC deposit per level, per-level Finger-of-God smear along the line of sight.

Two departures from the existing production scripts, both forced at this chunk size:
  * a single output epoch, not the lightcone: a 1 Gpc/h core seen from a corner spans r <= 1732
    Mpc/h, so nearly every step boundary must be kept, and the (x, pi) history would be ~25 GB per
    array at NL = 616 in float32 -- it does not fit next to the particles on a 40 GB A100;
  * the FoG smear is a real-space 1D Gaussian stencil along z (`sepconv`), not the periodic
    k-space multiply the 250 Mpc/h periodic runs use -- the chunk is not periodic.

Geometry: periodic super-box 1000 Mpc/h at RES 512 (dx = 1.953, the tracer-locked resolution);
the chunk core IS 1 Gpc/h (512^3) with a buffer of BUF cells (default 52 = 101.6 Mpc/h, the
validated tiling buffer), so the buffer wraps onto periodic images -- the force solve is still the
open-boundary one, and both IC arms see identical data.

IC arms, both from the SAME white noise eps (unit variance per cell):
  fft     : delta_hat = T(k) eps_hat by a global FFT, then `local_2lpt.fft_2lpt` (dealiased,
            DISCO-DJ exact growth) on the 512^3 box
  fftfree : `hyppm.ic`: two-level delta/Psi^(1) (fine separable Gaussians + coarse multigrid/
            kernel level) and `lpt2` Psi^(2) (tidal tensor by band-optimised derivatives, two-level
            Poisson), on the periodic box (equivalent to per-chunk tiles: G7)
Then both arms gather the same local (NL^3) and ghost (RES_GH^3) arrays.

Timing: every stage jitted separately, run once to compile, then timed warm (median of FB_REPS).
Also timed: the fine synthesis in CHUNK form (core + buffer + halo), the true per-chunk cost.

    CUDA_VISIBLE_DEVICES=0 python fftfree_ic_production_bench.py
env: FB_BUF (52), FB_NP (8), FB_DTYPE (32), FB_REPS (3), FB_ARMS (fft,fftfree), FB_SEED (0)
"""
import json
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from discodj import DiscoDJ
from hyppm import chunked, driver, calibration
from hyppm.bullfrog import BullFrogSchedule
from discodj.core.scatter_and_gather import scatter
from hyppm.ic import gauss_fit as gf, sepconv as sc, multilevel as ml, restriction as rs
from hyppm.ic import synthesis as sy, lpt2, fft_reference
from hyppm.ic.metrics import shell_stats
from hyppm.inference import heft_common as hc
from hyppm.tracer import halo_surrogate as hs
from hyppm.tracer import hs_collapse_anneal as A

BOX, RES = 1000.0, 512
DX = BOX / RES
NC = RES                                          # 1 Gpc/h core
BUF = int(os.environ.get("FB_BUF", 26))   # 50.8 Mpc/h: the largest buffer a 512^3 core fits with (chunk_cost_2gpc)
NL = NC + 2 * BUF
BOX_L = NL * DX
N_P = int(os.environ.get("FB_NP", 8))
DT32 = int(os.environ.get("FB_DTYPE", 32)) == 32
DT = jnp.float32 if DT32 else jnp.float64
REPS = int(os.environ.get("FB_REPS", 3))
ARMS = [a for a in os.environ.get("FB_ARMS", "fft,fftfree").split(",") if a not in ("", "none")]
SEED = int(os.environ.get("FB_SEED", 0))
RES_GH = 128
GH_F = RES // RES_GH
A_INI, A_END, CS = 1.0 / 100.0, 1.0, 1.0
LEVELS = list(range(4, 14))
OUT = "/pscratch/sd/c/cjacobus/hyppm_runs/ic_gates/production_bench"
REPO = os.path.join(os.path.dirname(__file__), "..")


def timed(f, *a):
    """(result, compile+first seconds, warm median seconds)."""
    t = time.perf_counter()
    r = jax.block_until_ready(f(*a))
    t_first = time.perf_counter() - t
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        r = jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return r, t_first, float(onp.median(ts))


def log(*a):
    print(*a, flush=True)


# ============================================================================= IC arms
FFT_DEALIAS = os.environ.get("FB_FFT_DEALIAS", "1") == "1"


def ic_fft(eps, pk, gather_fn):
    """Global-FFT synthesis + FFT 2LPT on the periodic box (`hyppm.ic.fft_reference.fft_ic`, the
    lean float32 version: production's `local_2lpt.fft_2lpt` builds float64 kernels, runs
    complex128 whatever the input, and needs 34 GiB of temporaries + 6 GiB of outputs at 512^3 --
    it does not fit this chunk on a 40 GB A100). Gathered to the chunk inside the same jit."""
    @jax.jit
    def f(e):
        dL, p1, p2 = fft_reference.fft_ic(e, DX, pk, dealias=FFT_DEALIAS)
        return (dL,) + gather_fn(dL, p1, p2)
    return f


def build_fftfree(pk):
    fd, fp = gf.fits_from_ledger(0.25, key="G1_profile")
    spec = sc.make_spec(fd, fp)
    co = dict(rmax=200.0, dr=6.0, screen_min=5.0, poles_per_decade=3, corner_weight=0.3,
              k_max=onp.pi / (4 * DX))
    cd = ml.fit_coarse("delta", fd, fp, pk, **co)
    cp = ml.fit_coarse("phi", fd, fp, pk, **co)
    f2 = lpt2.fit_poisson(DX)
    pspec = lpt2.poisson_spec(f2)
    c2 = lpt2.fit_poisson_coarse(f2, pk)
    ttaps = lpt2.tidal_taps(DX)
    dtaps = sy.deriv_taps(DX, 0.5 * onp.pi / DX)
    return dict(spec=spec, cd=cd, cp=cp, pspec=pspec, c2=c2, ttaps=ttaps, dtaps=dtaps)


def ic_fftfree_stages(F):
    spec, cd, cp = F["spec"], F["cd"], F["cp"]

    @jax.jit
    def fine(e):                                     # fine level, periodic box
        return sc.synthesize_periodic(e, spec)

    KR = int(os.environ.get("FB_KRANK", 12)) or None     # Tucker rank of K_B (N2)
    NCY = int(os.environ.get("FB_NCYC", 12))              # V-cycles per pole (N7)

    @jax.jit
    def coarse(e):                                   # restriction + coarse ops (global)
        lo = rs.restrict(e, "coif3", 2)
        return (ml.apply_coarse(lo, cd, NCY, kernel_rank=KR),
                ml.apply_coarse(lo, cp, NCY, kernel_rank=KR))

    @jax.jit
    def prolong(c_d, c_p):                           # onto the fine grid + Psi derivative
        P = lambda c: rs.prolong_dual(c, "coif3", 2, (RES,) * 3)
        phic = P(c_p)
        return P(c_d), jnp.stack([sy.periodic_deriv(phic, F["dtaps"], a) for a in range(3)])

    @jax.jit
    def s2(psi1):
        return lpt2.s2_from_tidal(lpt2.tidal_from_psi(psi1, F["ttaps"]))

    NCY2 = int(os.environ.get("FB_NCYC2", 16))            # psi_2 coarse Poisson: Tucker-12 at 16
    # cycles matches the dense kernel's accuracy (|dP| 1.1e-4 vs exact, investigations/
    # fftfree_psi2_speed.py); 12 cycles gives 2.5e-4. The kernel rank follows FB_KRANK.

    @jax.jit
    def psi2(S2):
        return lpt2.psi2_periodic(S2, F["pspec"], F["c2"], F["dtaps"], n_cycles=NCY2,
                                  kernel_rank=KR)
    return dict(fine=fine, coarse=coarse, prolong=prolong, s2=s2, psi2=psi2)


# ============================================================================= forward pieces
def main():
    os.makedirs(OUT, exist_ok=True)
    pk = gf.load_pk()
    cosmo = hc.build_cosmo()
    Bb, tau_l, masses, bvec, sig_los, gamma = A.load_collapse_config()
    lad = hs.build_ladder(DX, NL)
    sched = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)
    k_min = onp.sqrt(3.0) * onp.pi / ((NL + 1) * DX)
    TAU_A = float(2.0 * CS * k_min)
    _m_cfl, _deta = driver.subcycle_counts(cosmo, sched["all_a"], DX, CS)
    _m_b = [min(int(mf), max(4, int(onp.ceil(3.5 / (TAU_A * float(dv) / 2.0)))))
            for mf, dv in zip(_m_cfl, _deta)]
    SCHED = BullFrogSchedule(
        alpha=tuple(float(v) for v in sched["alpha"]), beta=tuple(float(v) for v in sched["beta"]),
        ddrift1=tuple(float(v) for v in sched["ddrift1"]),
        ddrift2=tuple(float(v) for v in sched["ddrift2"]),
        m_n=tuple(_m_b), deta_n=tuple(float(v) for v in _deta),
        all_a=tuple(float(v) for v in sched["all_a"]), all_D=tuple(float(v) for v in sched["all_D"]))
    log(f"chunk: core {NC}^3 ({NC * DX:.0f} Mpc/h), buffer {BUF} ({BUF * DX:.1f} Mpc/h), NL {NL}, "
        f"N_P {N_P}, substeps {sum(_m_b)} (CFL {sum(_m_cfl)}), dtype {'f32' if DT32 else 'f64'}")

    lo = -BUF
    idx = onp.arange(lo, lo + NL) % RES
    ax = onp.arange(NL) * DX
    q_loc = jnp.asarray(onp.stack(onp.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3), DT)
    q_gh = jnp.asarray(onp.asarray(DiscoDJ(dim=3, res=RES_GH, boxsize=BOX,
                                           cosmo=hc.QUIJOTE_COSMO_KWARGS,
                                           precision="double").q).reshape(-1, 3), DT)
    ghost_idx = chunked.build_ghost_idx(lo, lo + NL, lo, lo + NL, lo, lo + NL, GH_F, RES_GH)
    sl = (slice(BUF, BUF + NC),) * 3

    def gather_raw(dL, p1, p2):
        """box fields -> local (NL^3) particle arrays, ghost samples, local linear field."""
        loc = lambda f: f[onp.ix_(idx, idx, idx)]
        P1 = jnp.stack([loc(c) for c in p1], -1).reshape(-1, 3).astype(DT)
        P2 = jnp.stack([loc(c) for c in p2], -1).reshape(-1, 3).astype(DT)
        G1 = jnp.stack([c[::GH_F, ::GH_F, ::GH_F] for c in p1], -1).reshape(-1, 3).astype(DT)
        G2 = jnp.stack([c[::GH_F, ::GH_F, ::GH_F] for c in p2], -1).reshape(-1, 3).astype(DT)
        return P1, P2, G1, G2, loc(dL).astype(DT)
    gather = jax.jit(gather_raw)

    def dynamics(P1, P2, G1, G2):
        # called as production calls it (lightcone_hmc_collapse.forward): q grids closed over,
        # not jitted as a whole -- run_chunk builds host-side kernels from its q arguments
        x, _n, _b, _r, pi = chunked.run_chunk(
            cosmo, q_loc, P1, P2, q_gh, G1, G2, NL, BOX_L, DX, RES_GH, BOX, DX * GH_F,
            lo, lo + NL, lo, lo + NL, lo, lo + NL, A_INI, A_END, N_P, cs=CS, shell_width=10,
            chunk_size_local=NL ** 2, n_chunks_ghost=1, apply_correction=True,
            warmstart_step0=500, warmstart_per_step=0,
            use_checkpoint=os.environ.get("FB_CKPT", "1") == "1",
            return_momentum=True, ghost_idx=ghost_idx, schedule=SCHED,
            tau=TAU_A, dtype_num=32 if DT32 else 64)
        return x, pi

    growth = float(A_END * cosmo.Dplusda(A_END))
    fog = {l: tuple(gf.gauss_stencil(sig_los[l], DX, 4.0)[1].tolist()) for l in LEVELS}

    def smear_z(f, taps):
        J = (len(taps) - 1) // 2
        return sc.conv1d_valid(jnp.pad(f, ((0, 0), (0, 0), (J, J)), mode="wrap"), taps, 2)

    def deposit(pos, w):
        """`hyppm.paint.deposit_plain` in float32 with a particle chunk_size: unchunked, XLA's
        autotuner finds no config for the [1.8e8, 27] weight reduction (the n_part ~ 2e8 wall)."""
        return scatter(jnp.zeros((NL,) * 3, pos.dtype), pos, pos.shape[0], NL, BOX_L,
                       dtype_num=32 if pos.dtype == jnp.float32 else 64, worder=3, weight=w,
                       chunk_size=NL ** 2)

    @jax.jit
    def rsd_positions(x, pi):
        return x + (pi[:, 2:3] * growth) * jnp.asarray([0.0, 0.0, 1.0], x.dtype)

    dep_j = jax.jit(deposit)
    smear_j = {l: jax.jit(lambda f, _t=fog[l]: smear_z(f, _t)) for l in LEVELS}
    tot_j = jax.jit(lambda d: hs.survival_totals(d, lad, Bb, tau_l))

    def paint(x, pi, dl_loc):
        """plane-parallel RSD along z at z = 0 + collapse ladder + TSC + per-level FoG smear.
        The ladder runs eagerly level by level, each level's weights deposited immediately: one
        fused jit asked XLA for 115 GiB, a weights-only jit for 28.5 GiB (all ten levels' per-particle
        weights at once next to the resident particles)."""
        pos_s = rsd_positions(x, pi)
        tot = tot_j(dl_loc)
        d_s = jnp.zeros((NL,) * 3, x.dtype)
        for L, p_l, d_l in hs.first_crossing_iter(dl_loc, lad, Bb, tau_l, tot):
            if L.index not in LEVELS:
                continue
            wgt = p_l * hs.peak_weight(d_l, lad.dx_at(L.n_dec), mode="hessian", sharp=1.0)
            if L.n_dec:
                wgt = hs.prolong(wgt, L.n_dec) / (8.0 ** L.n_dec)
            dep = dep_j(pos_s, (bvec[f"C{L.index}"] * wgt).reshape(-1, 1).astype(x.dtype))
            d_s = d_s + smear_j[L.index](dep)
        dm = dep_j(x, jnp.ones((x.shape[0], 1), x.dtype))
        return d_s[sl], dm[sl]

    eps_host = onp.asarray(jax.random.normal(jax.random.PRNGKey(SEED), (RES,) * 3, jnp.float64),
                           dtype=onp.float32 if DT32 else onp.float64)
    report = dict(config=dict(BOX=BOX, RES=RES, NC=NC, BUF=BUF, NL=NL, N_P=N_P,
                              dtype="f32" if DT32 else "f64", substeps=sum(_m_b),
                              device=str(jax.devices()[0].device_kind)), arms={})
    results = {}
    for arm in ARMS:
        T = {}
        eps = jnp.asarray(eps_host)
        if arm == "fft":
            (dL, P1, P2, G1, G2, dl_loc), T["ic_first"], T["ic_total"] = timed(
                ic_fft(eps, pk, gather_raw), eps)
            del eps
            T["gather"] = 0.0                          # fused into the IC jit
            log(f"[{arm}] IC (FFT synthesis + FFT 2LPT + gather, warm): {T['ic_total']:.3f} s")
        else:
            F = build_fftfree(pk)
            S = ic_fftfree_stages(F)
            fine, T["fine_first"], T["fine"] = timed(S["fine"], eps)
            (c_d, c_p), T["coarse_first"], T["coarse"] = timed(S["coarse"], eps)
            (dc, pc), T["prolong_first"], T["prolong"] = timed(S["prolong"], c_d, c_p)
            dL = fine["delta"] + dc
            p1 = fine["psi"] + pc
            del fine, dc, pc
            S2, T["s2_first"], T["s2"] = timed(S["s2"], p1)
            p2, T["psi2_first"], T["psi2"] = timed(S["psi2"], S2)
            del S2
            if arm == "fftfree0":
                # DC-removed control: the FFT path zeroes k=0 by construction, the local synthesis
                # does not (its delta_L mean is -1.5e-3 at seed 0). Applied after psi2 (S2 only sees
                # derivatives of Psi_1, which a uniform shift leaves unchanged) to avoid extra copies; remove delta_L's mean and
                # Psi_1's bulk mean so the arm differs from `fftfree` in the k=0 mode only.
                log(f"[{arm}] removing DC: mean delta_L {float(jnp.mean(dL)):+.3e}")
                dL = dL - jnp.mean(dL)
                p1 = p1 - jnp.mean(p1, axis=(1, 2, 3), keepdims=True)
                p2 = p2 - jnp.mean(p2, axis=(1, 2, 3), keepdims=True)
            T["ic_total"] = T["fine"] + T["coarse"] + T["prolong"] + T["s2"] + T["psi2"]
            log(f"[{arm}] IC stages (s, warm): fine {T['fine']:.3f} coarse {T['coarse']:.3f} "
                f"prolong {T['prolong']:.3f} S2 {T['s2']:.3f} psi2 {T['psi2']:.3f} "
                f"-> total {T['ic_total']:.3f}")
            # the per-chunk form: fine synthesis on core + buffer + halo (what a tile pays)
            H = F["spec"].halo
            e_chunk = jnp.pad(eps, BUF + H, mode="wrap")
            fch = jax.jit(lambda e: sc.synthesize_fine(e, F["spec"], H))
            try:
                _, _, T["fine_chunk_form"] = timed(fch, e_chunk)
                log(f"[{arm}] fine synthesis in chunk form ({NL + 2 * H}^3 -> {NL}^3): "
                    f"{T['fine_chunk_form']:.3f} s")
            except Exception as ex:  # noqa: BLE001
                T["fine_chunk_form"] = f"failed: {str(ex)[:120]}"
            del e_chunk, fch, eps
        # absolute calibration, before anything is evolved (READ FIRST rule)
        dL_host = onp.asarray(dL, dtype=onp.float64)
        s8 = calibration.linear_sigma8(dL_host, BOX)
        log(f"[{arm}] calib: sigma_8(delta_L) = {s8:.4f} (Quijote 0.834), std {float(jnp.std(dL)):.3f}")
        if arm != "fft":
            (P1, P2, G1, G2, dl_loc), _, T["gather"] = timed(gather, dL, p1, p2)
            del p1, p2
        del dL
        jax.clear_caches()                          # drop IC executables and their constants
        live = jax.live_arrays()
        log(f"[{arm}] live device arrays before dynamics: {len(live)}, "
            f"{sum(a.nbytes for a in live) / 2**30:.2f} GiB; largest "
            + ", ".join(f"{a.shape}{a.dtype}" for a in sorted(live, key=lambda a: -a.nbytes)[:6]))
        (xf, pif), T["dynamics_first"], T["dynamics"] = timed(dynamics, P1, P2, G1, G2)
        log(f"[{arm}] dynamics: first {T['dynamics_first']:.1f} s, warm {T['dynamics']:.1f} s")
        del P1, P2, G1, G2
        (dgal, dmat), T["paint_first"], T["paint"] = timed(paint, xf, pif, dl_loc)
        log(f"[{arm}] paint: first {T['paint_first']:.1f} s, warm {T['paint']:.1f} s")
        del xf, pif
        dg = onp.asarray(dgal, dtype=onp.float64)
        ev = calibration.evolved_stats(onp.asarray(dmat, dtype=onp.float64) /
                                       onp.asarray(dmat, dtype=onp.float64).mean() - 1)
        log(f"[{arm}] evolved matter (z = 0): {ev}; galaxy sigma {dg.std():.3f}")
        T["forward_total"] = T["ic_total"] + T["gather"] + T["dynamics"] + T["paint"]
        report["arms"][arm] = dict(times=T, sigma8=s8, galaxy_sigma=float(dg.std()),
                                   evolved_matter=ev)
        results[arm] = dict(dgal=dg, dmat=onp.asarray(dmat, dtype=onp.float64),
                            dL=dL_host[onp.ix_(idx, idx, idx)][sl])
        onp.savez(f"{OUT}/fields_{arm}_s{SEED}.npz", **results[arm])
        with open(f"{OUT}/times_{arm}_s{SEED}.json", "w") as f:
            json.dump(report["arms"][arm], f, indent=1, default=float)
        log(f"[{arm}] times (s, warm): " + ", ".join(f"{k} {v:.3f}" for k, v in T.items()
                                                      if isinstance(v, float) and "first" not in k))
        del dgal, dmat, dl_loc
        jax.clear_caches()
    for arm in ["fft", "fftfree"]:                  # arms run in separate processes: load
        fn = f"{OUT}/fields_{arm}_s{SEED}.npz"
        if arm not in results and os.path.exists(fn):
            results[arm] = dict(onp.load(fn))
            report["arms"].setdefault(arm, json.load(open(f"{OUT}/times_{arm}_s{SEED}.json")))
    if "fft" in results and "fftfree" in results:
        edges = onp.r_[onp.geomspace(2 * onp.pi / BOX * 0.999, 0.1, 6)[:-1],
                       onp.geomspace(0.1, 0.3, 4)[:-1], onp.geomspace(0.3, 1.0, 4)]
        cmp = {}
        for key in ["dL", "dmat", "dgal"]:
            st = shell_stats(results["fftfree"][key], results["fft"][key], DX, edges=edges)
            cmp[key] = st
            log(f"fftfree vs fft, {key}: k " + " ".join(f"{v:.3f}" for v in st["k"]))
            log("     P-1 " + " ".join(f"{v - 1:+.1e}" for v in st["P_ratio"]))
            log("     1-r " + " ".join(f"{v:.1e}" for v in st["one_minus_r"]))
        report["fftfree_vs_fft"] = cmp
    tag = os.environ.get("FB_TAG", "")
    with open(f"{REPO}/results/ic_gate_production_bench{tag}.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    log(json.dumps({a: v["times"] for a, v in report["arms"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
