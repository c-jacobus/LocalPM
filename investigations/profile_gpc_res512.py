"""Stage-by-stage cost of the HEFT+RSD inference forward model and its gradient at the project's
own production scale: BOXSIZE=1000 Mpc/h, RES=512, N_P=8.

WHY STAGE-ISOLATED RATHER THAN BY ABLATION. `paint_profile_forward.py` measured stage costs as
DIFFERENCES between whole-model variants, which is the right technique when everything fits.
At RES=512 it is not available: 512^3 float64 is 1.07 GiB per mesh and 134.2M particles is
3.22 GiB per particle-vector, so several stages cannot be resident together at all, and a
difference between two things that OOM is not a measurement. Each stage is therefore built,
timed and torn down on its own, with realistic input shapes and values -- and where a stage's
gradient does not fit on one 40 GiB A100, that is recorded as the result, not worked around.

Every stage reports forward, gradient, and the compiled transient (`memory_analysis`), so the
rate-limiting item can be identified on both axes at once.
"""
import gc
import json
import os
import sys
import time
import traceback

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, hyperbolic, kernelsplit, operators
from discodj.core.scatter_and_gather import scatter
from hyppm.inference.heft_rsd_forward import build_q_grid, CS, WORDER, LOS
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt, fft_2lpt_psi1
from hyppm.inference.heft_common import wrap_pm_diff
from hyppm.paint import build_los_svd_basis, deposit_los_svd_multi, deposit_plain
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.paint_scatter import scatter_multi_flat
from hyppm.run_no_split_smooth import frozen_schedule_at_s
from hyppm.run_no_split_jitted import _build_jitted_loop

RES = int(os.environ.get("PROF_RES", 512))
BOX = float(os.environ.get("PROF_BOX", 1000.0))
N_S = float(os.environ.get("PROF_NS", 8.0))
DTYPE_NUM = int(os.environ.get("PROF_DTYPE", 64))
CHUNK = int(os.environ.get("PROF_CHUNK", 4_000_000))
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
BIAS = {"O_1": 1.0, "O_delta": 0.8, "O_delta2": 0.3, "O_s2": 0.2, "O_lap": 0.1}
DT = getattr(jnp, f"float{DTYPE_NUM}")
ROWS = []


def timeit(f, args, n=2):
    """Compile, then time. EVERY stage is jitted, so eager per-op dispatch (which at RES=64
    swamped a 310-substep `field_subcycle` by 25x) cannot contaminate the comparison, and each
    stage is measured on the same footing as the already-jitted dynamics loop."""
    jf = jax.jit(f)
    t0 = time.time(); r = jf(*args); jax.block_until_ready(r); t_compile = time.time() - t0
    ts = []
    for _ in range(n):
        t0 = time.time(); r = jf(*args); jax.block_until_ready(r); ts.append(time.time() - t0)
    del r
    return min(ts), t_compile


def peak_gib(f, *args):
    try:
        m = jax.jit(f).lower(*args).compile().memory_analysis()
        return float(m.temp_size_in_bytes) / 1024 ** 3
    except Exception:
        return float("nan")


def stage(name, fwd, args, scalarize=None, grad_argnums=0, do_grad=True):
    """Time `fwd(*args)` and, unless it fails, `grad(sum(fwd(*args)**2))`."""
    rec = {"stage": name, "fwd_s": None, "grad_s": None, "peak_gib": None,
           "grad_peak_gib": None, "compile_s": None, "note": ""}
    try:
        rec["fwd_s"], rec["compile_s"] = timeit(fwd, args)
        rec["peak_gib"] = peak_gib(fwd, *args)
    except Exception as e:
        rec["note"] = f"forward failed: {type(e).__name__}: {str(e)[:120]}"
        ROWS.append(rec); _emit(rec); gc.collect(); return rec
    if do_grad:
        red = scalarize or (lambda o: jnp.sum(jnp.asarray(o) ** 2))
        gfun = jax.grad(lambda *a: red(fwd(*a)), argnums=grad_argnums)
        try:
            rec["grad_s"], _ = timeit(gfun, args)
            rec["grad_peak_gib"] = peak_gib(gfun, *args)
        except Exception as e:
            msg = str(e).split("\n")[0][:150]
            rec["note"] = f"gradient failed: {type(e).__name__}: {msg}"
    ROWS.append(rec); _emit(rec)
    gc.collect()
    return rec


def _emit(r):
    def fmt(v, w=8, p=3):
        return f"{v:{w}.{p}f}" if isinstance(v, float) and v == v else " " * (w - 3) + "---"
    print(f"  {r['stage']:36s} fwd {fmt(r['fwd_s'])}s  grad {fmt(r['grad_s'])}s  "
          f"transient {fmt(r['peak_gib'], 6, 2)}/{fmt(r['grad_peak_gib'], 6, 2)} GiB  "
          f"{r['note']}", flush=True)


def main():
    dx = BOX / RES
    npart = RES ** 3
    lam = onp.pi / (2 * dx)
    cosmo = hc.build_cosmo()
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(cosmo.Dplusda(1.0)); aH = 100.0 * float(cosmo.E(1.0))
    sched = frozen_schedule_at_s(cosmo, BOX, RES, hc.A_INI, 1.0, N_S, cs=CS,
                                 dtype_num=DTYPE_NUM, n_max=8)
    print(f"=== HEFT+RSD forward model, BOX={BOX:.0f} Mpc/h, RES={RES}, N_s={N_S:g}, "
          f"float{DTYPE_NUM} ===")
    print(f"    {npart/1e6:.1f}M particles, dx={dx:.4f} Mpc/h, mesh {RES**3*8/1024**3:.3f} GiB "
          f"(float64), particle vector {npart*3*8/1024**3:.3f} GiB")
    print(f"    BullFrog steps {sched['n_steps']}, substeps m_n={sched['m_n']} "
          f"(total {sum(sched['m_n'])})")
    print(f"    deposit chunk = {CHUNK/1e6:.1f}M particles\n")

    rng = onp.random.default_rng(0)
    dL = jnp.asarray(rng.normal(scale=0.05, size=(RES,) * 3))
    s_hat = jnp.fft.rfftn(dL)

    # ---- S1  whitened Fourier -> real
    stage("S1 irfftn(s_hat)  [state var]",
          lambda h: jnp.fft.irfftn(h, s=(RES,) * 3), (s_hat,))

    # ---- S2  2LPT Poisson solve, both variants
    stage("S2 fft_2lpt_psi1  [4 FFT]", lambda d: fft_2lpt_psi1(d, BOX), (dL,))
    stage("S2'fft_2lpt full  [+psi_2_ex]", lambda d: fft_2lpt(d, BOX)[0], (dL,))

    # ---- S3  HEFT operators
    stage("S3 build_operators_jax [9 FFT]",
          lambda d: jnp.stack([build_operators_jax(d, BOX, lam)[n] for n in OPERATOR_NAMES]),
          (dL,))

    # ---- S4  dynamics, and its three pieces
    q_flat = build_q_grid(RES, BOX).reshape(-1, 3).astype(DT)
    x = (q_flat + jnp.asarray(rng.normal(scale=2.0, size=(npart, 3)))).astype(DT)
    mesh0 = jnp.zeros((RES,) * 3, dtype=DT)

    stage("S4a scatter (1x, TSC)",
          lambda xx: scatter(mesh0, xx, npart, RES, BOX, dtype_num=DTYPE_NUM, worder=WORDER),
          (x,))
    delta_a = scatter(mesh0, x, npart, RES, BOX, dtype_num=DTYPE_NUM, worder=WORDER)
    phi0 = driver.fft_poisson_solve(delta_a, BOX).astype(DT)
    stage("S4b field_subcycle (1 step)",
          lambda p, d: jnp.stack(driver.field_subcycle(p, p, d, dx, sched["deta_n"][0], CS, tau,
                                                       sched["m_n"][0])),
          (phi0, delta_a))
    stage("S4c short_range_accel (3x gather)",
          lambda p, xx: kernelsplit.short_range_acceleration(p, xx, dx, BOX, RES,
                                                             dtype_num=DTYPE_NUM,
                                                             worder=WORDER),
          (phi0, x))
    stage("S4d fft_poisson_solve (warm start)",
          lambda d: driver.fft_poisson_solve(d, BOX), (delta_a,))
    del delta_a, phi0
    gc.collect()

    loop = _build_jitted_loop(RES, BOX, npart, sched["n_steps"], dx, CS, tau, DTYPE_NUM,
                              WORDER, sched["m_n"], sched["deta_n"], sched["alphas"],
                              sched["betas"], sched["ddrift1s"], sched["ddrift2s"])
    pi0 = jnp.asarray(rng.normal(scale=1e-3, size=(npart, 3))).astype(DT)
    stage(f"S4 dynamics, all {sched['n_steps']} BullFrog steps",
          lambda xx, pp: loop(xx, pp)[0], (x, pi0),
          grad_argnums=0)

    # ---- S5  RSD shift + sigma_v (elementwise; cheap by construction, measured anyway)
    ops = {n: jnp.asarray(rng.normal(scale=0.1, size=(RES,) * 3)) for n in OPERATOR_NAMES}
    stage("S5 sigma_v + RSD shift",
          lambda xx, pp: (xx + jnp.sum(pp * LOS, -1, keepdims=True) * growth * LOS,
                          sigma_v_lagrangian(ops, **DISP)),
          (x, pi0), scalarize=lambda o: jnp.sum(o[0] ** 2) + jnp.sum(o[1] ** 2))

    # ---- S6  the deposit
    sig = jnp.asarray(rng.uniform(1.0, 12.0, size=npart))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=(npart, 1)))
    basis = build_los_svd_basis(onp.asarray(sig[:200_000]), dx, n_cells=20, n_modes=5)
    stage("S6a deposit_plain (1 scatter)",
          lambda xx, ww: deposit_plain(xx, ww, RES, BOX, worder=WORDER), (x, w))
    stage(f"S6 deposit svd5m (chunk {CHUNK/1e6:g}M)",
          lambda xx, ww: deposit_los_svd_multi(xx, ww, sig, RES, BOX, basis, chunk=CHUNK),
          (x, w))

    # ---- S7  likelihood taper
    fld = jnp.asarray(rng.normal(size=(RES,) * 3))
    stage("S7 likelihood rfftn + taper",
          lambda f: jnp.abs(jnp.fft.rfftn(f)) ** 2, (fld,),
          scalarize=lambda o: jnp.sum(o))

    print()
    payload = {"config": {"res": RES, "boxsize": BOX, "n_s": N_S, "dtype": DTYPE_NUM,
                          "n_particles": npart, "chunk": CHUNK,
                          "n_bullfrog": sched["n_steps"], "m_n_total": sum(sched["m_n"])},
               "stages": ROWS}
    out = os.environ.get("HYPPM_OUT", "../results")
    p = os.path.join(out, f"profile_gpc_res{RES}_f{DTYPE_NUM}.json")
    with open(p, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
