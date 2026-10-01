"""Matched-resolution sweep (RES = 256, 320, 384, 512) against real Quijote N-body, with the
T(k) transfer nuisance applied: where does each level agree to 1% and to 5%, in P(k) and in r(k),
and what does each cost in time and memory?

MATCHED means particles AND force mesh at the same `RES`, in a 1000 Mpc/h box -- the axis sec 19
swept when it found RES=512 is the gradient ceiling on a 40 GiB A100. (This is a DIFFERENT axis
from `quijote_meshres_sweep_run.py`, which holds particles at Quijote's native 512 and varies
only the force mesh.)

GROUND TRUTH is Quijote's own `disp_z0.0.npy` -- real Gadget N-body, not a 2LPT proxy -- run from
the SAME `disp_IC.npy` phases, so `r(k)` is meaningful and not a sample-variance comparison. This
project's standing rule about comparing fields of different particle resolution is followed: each
level's model field is deposited on ITS OWN native mesh, and Quijote's 512 field is brought DOWN
to that mesh by exact Fourier truncation -- never the coarse field oversampled onto a finer one.

T(k). The forward model carries a smooth, k-dependent amplitude systematic (few-step quasi-N-body
under-produces small-scale power). A transfer nuisance absorbs it, and this project's own
convention is that it must be a polynomial in `lambda_disc` -- a bounded real-space stencil, not
an FFT multiplier -- fitted over the FULL Brillouin zone with the in-band modes weighted, and
tapered to exactly 1 above the fit band. All three rules are load-bearing and all three are
standing rules here, so they are applied rather than rediscovered.

WHAT T(k) CANNOT DO, and why r is reported separately: a real, per-mode gain cannot change a
correlation coefficient. `r(k)` is invariant under T by construction, so the two columns answer
different questions -- P is "can a nuisance absorb the amplitude error" and r is "is the phase
information there at all". Only the second is a hard limit on what inference can recover.

Usage: RS_LEVELS=256,320,384,512 python3 res_sweep_quijote_tk.py
"""
import gc
import json
import os
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient
from hyppm.paint_gather import gather_multi, scatter_multi_scan
from discodj import DiscoDJ

QDIR = Path(hc.QUIJOTE_DIR)
CACHE = Path(hc.CACHE_DIR) / "res_sweep"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
BOX = float(hc.QUIJOTE_META["BoxSize"])
RES_NATIVE = int(hc.QUIJOTE_META["N_grid"])
A_INI = hc.A_INI
N_P = int(os.environ.get("RS_NP", 8))
CS = 1.0
CHUNK = int(os.environ.get("RS_CHUNK", 500_000))
LEVELS = [int(v) for v in os.environ.get("RS_LEVELS", "256,320,384,512").split(",")]
TK_DEG = 3


# ------------------------------------------------------------------ spectra helpers
def fourier_downsample(delta, n2):
    """Exact band-limited restriction n1 -> n2 by Fourier truncation (n2 < n1, both even)."""
    n1 = delta.shape[0]
    if n1 == n2:
        return onp.asarray(delta)
    dk = onp.fft.rfftn(onp.asarray(delta, dtype=onp.float64))
    h = n2 // 2
    out = onp.zeros((n2, n2, h + 1), dtype=complex)
    out[:h, :h, :] = dk[:h, :h, :h + 1]
    out[:h, -h:, :] = dk[:h, -h:, :h + 1]
    out[-h:, :h, :] = dk[-h:, :h, :h + 1]
    out[-h:, -h:, :] = dk[-h:, -h:, :h + 1]
    return onp.fft.irfftn(out, s=(n2,) * 3) * (n2 / n1) ** 3


def _sinc(x):
    return onp.where(onp.abs(x) < 1e-12, 1.0, onp.sin(x) / onp.where(x == 0, 1, x))


def deconvolve_cic(delta, boxsize, worder=3):
    """Divide out the mass-assignment window. `worder=3` (TSC) -> exponent 3."""
    res = delta.shape[0]
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    dx = boxsize / res
    wx = _sinc(kx * dx / 2)[:, None, None]
    wy = _sinc(kx * dx / 2)[None, :, None]
    wz = _sinc(kz * dx / 2)[None, None, :]
    W = (wx * wy * wz) ** worder
    return onp.fft.irfftn(onp.fft.rfftn(delta) / W, s=(res,) * 3)


def k_arrays(res, boxsize):
    kf = 2 * onp.pi / boxsize
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    kmag = onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    dx = boxsize / res
    lam = 2.0 * (3.0 - onp.cos(kx[:, None, None] * dx) - onp.cos(kx[None, :, None] * dx)
                 - onp.cos(kz[None, None, :] * dx)) / dx ** 2
    return kmag, lam


def binned_spectra(dm, dt, boxsize, n_bins=40):
    """Shell-aggregate FIRST, then ratio -- this project's standing rule."""
    res = dm.shape[0]
    kmag, _ = k_arrays(res, boxsize)
    A = onp.fft.rfftn(dm - dm.mean())
    B = onp.fft.rfftn(dt - dt.mean())
    kf = 2 * onp.pi / boxsize
    edges = onp.linspace(kf, onp.pi / (boxsize / res), n_bins + 1)
    kc, pm, pt, cx, nm = [], [], [], [], []
    for i in range(n_bins):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        c = int(m.sum())
        if c < 8:
            continue
        kc.append(0.5 * (edges[i] + edges[i + 1]))
        pm.append(float(onp.sum(onp.abs(A[m]) ** 2)) / c)
        pt.append(float(onp.sum(onp.abs(B[m]) ** 2)) / c)
        cx.append(float(onp.sum((A[m] * onp.conj(B[m])).real)) / c)
        nm.append(c)
    return (onp.array(kc), onp.array(pm), onp.array(pt), onp.array(cx), onp.array(nm))


def fit_tk(kc, pm, pt, res, boxsize, k_fit, deg=TK_DEG, w_band=10.0):
    """Degree-`deg` polynomial in `lambda_disc` fitted to sqrt(P_true/P_model).

    Three standing rules, all applied: fit against the EXACT discrete symbol (not a continuum
    `k^2` substitution); constrain over the WHOLE Brillouin zone with a taper to exactly 1 above
    the fit band, or the operator is unconstrained where it will still be evaluated; and WEIGHT
    the in-band modes, because `lambda ~ k^2` compresses the science band into a sliver of the
    fit variable and an unweighted fit starves it.
    """
    kmag, lam = k_arrays(res, boxsize)
    tgt_1d = onp.sqrt(onp.maximum(pt, 1e-30) / onp.maximum(pm, 1e-30))
    # evaluate the target on the 3-D grid by interpolation in k, tapered to 1 above k_fit
    t3 = onp.interp(kmag.ravel(), kc, tgt_1d, left=tgt_1d[0], right=1.0).reshape(kmag.shape)
    hi, lo_ = 1.30 * k_fit, k_fit
    ramp = onp.clip((kmag - lo_) / max(hi - lo_, 1e-9), 0.0, 1.0)
    smooth = ramp * ramp * (3 - 2 * ramp)
    t3 = t3 * (1 - smooth) + 1.0 * smooth
    # In-band weight NORMALISED so the band carries a fixed share of the total, instead of a
    # fixed per-mode factor. `lambda ~ k^2` already compresses the science band into a sliver of
    # the fit variable, and the sliver SHRINKS with resolution: modes with k <= 0.3 are ~1% of
    # the Brillouin zone volume at RES=256 but ~0.1% at RES=512. A fixed per-mode weight of 100
    # therefore balances at 256 and loses 10:1 to the out-of-band target=1 modes at 512 -- which
    # is exactly what was measured, T collapsing to |max|=1.024 at RES=512 while the deficit it
    # was meant to absorb ran to 15%. Normalising removes the resolution dependence.
    inb = (kmag <= k_fit).ravel()
    n_in, n_out = max(int(inb.sum()), 1), max(int((~inb).sum()), 1)
    w = onp.where(inb, w_band * n_out / n_in, 1.0)
    # c0 is PINNED at 1. `T(lambda=0) = 1` is known exactly -- the k -> 0 limit of a transfer
    # function is unity -- and this project has already been burned by leaving it free: an
    # unconstrained fit trades c0 away for a marginally better aggregate residual and regresses
    # the lowest-k bins. Measured here too: unpinned, the post-T P ratio was out of 5% in the
    # FIRST bin at every level, while the raw (no-T) ratio was fine there.
    V = onp.stack([lam.ravel() ** p for p in range(1, deg + 1)], axis=1)
    rhs = t3.ravel() - 1.0
    c_hi, *_ = onp.linalg.lstsq(V * onp.sqrt(w)[:, None], rhs * onp.sqrt(w), rcond=None)
    c = onp.concatenate([[1.0], c_hi])
    T3 = (1.0 + V @ c_hi).reshape(lam.shape)
    # the 1-D T per bin, shell-averaged the same way the spectra are
    T1 = onp.array([T3[(kmag >= 0)].mean()] * 0) if False else None
    Tb = []
    kf = 2 * onp.pi / boxsize
    edges = onp.linspace(kf, onp.pi / (boxsize / res), 41)
    for i in range(len(kc)):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        Tb.append(float(T3[m].mean()) if m.sum() else 1.0)
    return c, onp.array(Tb), float(onp.max(onp.abs(T3)))


def crossings(kc, dev, thresholds=(0.01, 0.05)):
    """Largest k below which |dev| stays under each threshold (dev is a fractional deviation)."""
    out = {}
    for t in thresholds:
        bad = onp.where(onp.abs(dev) > t)[0]
        out[t] = float(kc[bad[0] - 1]) if len(bad) and bad[0] > 0 else (
            float(kc[-1]) if not len(bad) else 0.0)
    return out


# ------------------------------------------------------------------ IC and truth
def build_ic(res, force=False):
    qp, gp = CACHE / f"q_{res}.npy", CACHE / f"gp_{res}.npy"
    if qp.exists() and gp.exists() and not force:
        return onp.load(qp), onp.load(gp)
    t0 = time.time()
    disp = onp.load(QDIR / "disp_IC.npy")
    if res != RES_NATIVE:
        disp = onp.stack([fourier_downsample(disp[..., a], res) for a in range(3)], axis=-1)
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    D_ai = float(forcesplit.growth_D(cosmo, A_INI))
    gpg = (disp / D_ai).astype(onp.float32)
    del disp
    with jax.default_device(jax.devices("cpu")[0]):
        q = onp.asarray(DiscoDJ(dim=3, res=res, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                                precision="double").q)
    onp.save(qp, q); onp.save(gp, gpg)
    print(f"    [ic res={res}] built in {time.time()-t0:.1f}s", flush=True)
    return q, gpg


def build_truth(res, force=False):
    """Quijote's real z=0 N-body field, deposited on ITS native mesh then Fourier-truncated."""
    tp = CACHE / f"truth_{res}.npy"
    if tp.exists() and not force:
        return onp.load(tp)
    nat = CACHE / f"truth_{RES_NATIVE}.npy"
    if nat.exists():
        d512 = onp.load(nat)
    else:
        t0 = time.time()
        disp = onp.load(QDIR / "disp_z0.0.npy")
        with jax.default_device(jax.devices("cpu")[0]):
            q = onp.asarray(DiscoDJ(dim=3, res=RES_NATIVE, boxsize=BOX,
                                    cosmo=hc.QUIJOTE_COSMO_KWARGS, precision="double").q)
        pos = (q.astype(onp.float32) + disp).reshape(-1, 3)
        del disp, q
        gc.collect()
        n = pos.shape[0]
        mesh = onp.zeros((RES_NATIVE,) * 3, dtype=onp.float64)
        bs = 8_000_000
        for lo in range(0, n, bs):
            hi = min(lo + bs, n)
            sub = jnp.asarray(pos[lo:hi], dtype=jnp.float32)
            m = scatter_multi_scan(sub, jnp.ones((hi - lo, 1), dtype=jnp.float32),
                                   RES_NATIVE, BOX, CHUNK)[0]
            mesh += onp.asarray(m, dtype=onp.float64)
            del sub, m
        del pos
        gc.collect()
        mesh = mesh / (n / RES_NATIVE ** 3) - 1.0
        d512 = deconvolve_cic(mesh, BOX)
        onp.save(nat, d512)
        print(f"    [truth {RES_NATIVE}] built in {time.time()-t0:.1f}s", flush=True)
    d = d512 if res == RES_NATIVE else fourier_downsample(d512, res)
    onp.save(tp, d)
    return d


# ------------------------------------------------------------------ dynamics
def run_level(res):
    """Matched-resolution dynamics to a=1, returning the deposited, deconvolved model field."""
    dx = BOX / res
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    _sch = driver.bullfrog_schedule(cosmo, A_INI, 1.0, N_P, dtype_num=64)
    _m_n, _deta_n = driver.subcycle_counts(cosmo, _sch["all_a"], dx, CS)
    # Plain Python floats, resolved OUTSIDE any trace: `bullfrog_schedule` returns jnp arrays,
    # and indexing one inside a jitted step makes it a tracer that `float()` then refuses.
    sch = {k: [float(v) for v in _sch[k]] for k in ("alpha", "beta", "ddrift1", "ddrift2")}
    m_n = [int(v) for v in _m_n]
    deta_n = [float(v) for v in _deta_n]
    q, gpg = build_ic(res)
    n = res ** 3
    DT = jnp.float32
    q_f = jnp.asarray(q.reshape(-1, 3), dtype=jnp.float64)
    gp_f = jnp.asarray(gpg.reshape(-1, 3), dtype=jnp.float64)
    del q, gpg
    gc.collect()
    x, pi = driver.initial_state(cosmo, q_f, gp_f, 0.0, A_INI)
    x, pi = x.astype(DT), pi.astype(DT)
    del q_f, gp_f
    gc.collect()

    def step(n_, x, pi, phi, phi_prev):
        x_mid = x + DT(sch["ddrift1"][n_]) * pi
        delta = scatter_multi_scan(x_mid, jnp.ones((n, 1), dtype=DT), res, BOX, CHUNK)[0]
        delta = delta / (n / res ** 3) - 1.0
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta, dx, deta_n[n_], CS,
                                              tau, m_n[n_])
        acc = jnp.stack([-gradient(phi, dx, axis=a) for a in range(3)], axis=0)
        A = gather_multi(acc, x_mid, res, BOX, CHUNK)
        pi = DT(sch["alpha"][n_]) * pi + DT(sch["beta"][n_]) * A
        return x_mid + DT(sch["ddrift2"][n_]) * pi, pi, phi, phi_prev

    phi = jnp.zeros((res,) * 3, dtype=DT)
    phi_prev = phi
    t0 = time.time()
    for i in range(N_P):
        x, pi, phi, phi_prev = jax.jit(step, static_argnums=0)(i, x, pi, phi, phi_prev)
    jax.block_until_ready(x)
    t_dyn = time.time() - t0
    del phi, phi_prev, pi
    gc.collect()
    mesh = scatter_multi_scan(x, jnp.ones((n, 1), dtype=DT), res, BOX, CHUNK)[0]
    dm = onp.asarray(mesh, dtype=onp.float64) / (n / res ** 3) - 1.0
    del x, mesh
    gc.collect()
    return deconvolve_cic(dm, BOX), t_dyn, int(sum(m_n))


def main():
    rows = []
    for res in LEVELS:
        print(f"\n=== RES={res} (matched), dx={BOX/res:.4f}, k_Nyq={onp.pi*res/BOX:.4f} ===",
              flush=True)
        dm, t_dyn, nsub = run_level(res)
        dt = build_truth(res)
        kc, pm, pt, cx, nm = binned_spectra(dm, dt, BOX)
        del dm, dt
        gc.collect()
        r = cx / onp.sqrt(onp.maximum(pm * pt, 1e-300))
        pratio = pm / onp.maximum(pt, 1e-300)
        k_nyq = onp.pi * res / BOX
        # Fit T over the SCIENCE band, not half the Brillouin zone. A degree-3 polynomial in
        # `lambda_disc` was calibrated by this project at ~1% in-band residual over `k <= 0.3`,
        # which at RES=512 is only 0.19 k_Nyq; asking the same 4 coefficients to follow a steep
        # deficit across 0.5 k_Nyq instead gives |T| up to 3.09 and a WORSE post-T residual than
        # no T at all (measured at a RES=128 smoke test: 0.848 -> 0.394, still far out of band).
        # k_fit is the band the nuisance is calibrated in; crossings are reported over the whole
        # measured range, where T is tapered to exactly 1 above k_fit.
        k_fit = min(float(os.environ.get("RS_KFIT", 0.3)), 0.5 * k_nyq)
        c, Tb, tmax = fit_tk(kc, pm, pt, res, BOX, k_fit)
        pratio_T = pratio * Tb ** 2
        sel = kc <= k_fit
        row = dict(res=res, dx=BOX / res, k_nyq=float(k_nyq), n_part=res ** 3,
                   substeps=nsub, t_dynamics_s=t_dyn,
                   tk_coeffs=[float(v) for v in c], tk_absmax=tmax,
                   k_P1=crossings(kc, pratio - 1)[0.01], k_P5=crossings(kc, pratio - 1)[0.05],
                   k_PT1=crossings(kc, pratio_T - 1)[0.01],
                   k_PT5=crossings(kc, pratio_T - 1)[0.05],
                   k_r1=crossings(kc, 1 - r)[0.01], k_r5=crossings(kc, 1 - r)[0.05],
                   k_fit=float(k_fit),
                   maxdev_P_inband=float(onp.max(onp.abs(pratio[sel] - 1))),
                   maxdev_PT_inband=float(onp.max(onp.abs(pratio_T[sel] - 1))),
                   max1mr_inband=float(onp.max(1 - r[sel])),
                   k_bins=[float(v) for v in kc],
                   pratio=[float(v) for v in pratio],
                   pratio_T=[float(v) for v in pratio_T],
                   r=[float(v) for v in r])
        rows.append(row)
        print(f"    dynamics {t_dyn:.1f}s ({nsub} substeps)   T(k) |max|={tmax:.3f}", flush=True)
        print(f"    P  within 1%/5% to k = {row['k_P1']:.3f} / {row['k_P5']:.3f}", flush=True)
        print(f"    P+T within 1%/5% to k = {row['k_PT1']:.3f} / {row['k_PT5']:.3f}", flush=True)
        print(f"    r  within 1%/5% to k = {row['k_r1']:.3f} / {row['k_r5']:.3f}", flush=True)
        with open(OUT / "res_sweep_quijote_tk.json", "w") as fh:
            json.dump(rows, fh, indent=1)
    print("\n" + json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
