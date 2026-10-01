"""A full 1 Gpc/h, RES=512 box on ONE 40 GiB A100: forward AND gradient, with production
systematics (HEFT bias operators, redshift-space distortions, per-particle Fingers-of-God
dispersion, a T(k) transfer nuisance).

`profile_gpc_res512.py` established this did not run at all: DISCO-DJ's `scatter` VJP wants an
`f64[n, 27, 3]` (87 GiB at 134.2M particles), and `kernelsplit.short_range_acceleration` fails in
its FORWARD at 51.25 GiB, both in unchunked preprocessing that `chunk_size` structurally cannot
reach. Four changes, each measured and separately gated (suite R), close that:

  1. `paint_fused_scan.deposit_los_fused_scan` -- the RSD deposit as ONE primitive
     `(pos, weight, sigma) -> one mesh`, so the `M+1` channel weight vectors and the `M+1`
     channel meshes never cross a function boundary and autodiff never materialises them.
  2. `paint_fused._conv_axis` as a circulant GEMM. The 41-tap LOS stencil as `jnp.roll`s was the
     single largest consumer in the whole gradient -- an HLO probe found `f64[512,512,511]`,
     `[...,510]`, `[...,509]`, ... and rematerialization reporting "can't reduce below 25.51GiB".
  3. `lax.scan` chunking everywhere instead of Python loops. A Python loop UNROLLS: compile time
     grows with the chunk count (RES=512 compiles ran past ten minutes; they are now ~3 s) and,
     more importantly, unrolled bodies' live ranges may overlap so `chunk` stops bounding the
     peak at all.
  4. `paint_gather.gather_multi` / `scatter_multi_scan` -- shared-stencil, scan-chunked,
     hand-differentiated replacements for the DISCO-DJ calls in the force loop.

The field solve itself is untouched: `driver.field_subcycle`, the validated damped-wave stepper.

Usage: python3 gpc512_full_gradient.py            # float64, N_P=8
       G_DTYPE=32 G_NP=8 python3 gpc512_full_gradient.py
"""
import gc
import json
import re
import os
import time

import numpy as onp
import jax
import jax.ad_checkpoint
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from hyppm import driver, hyperbolic
from hyppm.operators import gradient
from hyppm.paint import build_los_svd_basis
from hyppm.paint_fused_scan import deposit_los_fused_scan
from hyppm.paint_gather import gather_multi, scatter_multi_scan
from hyppm.dispersion import sigma_v_lagrangian
from hyppm.inference.heft_operators_jax import build_operators_jax, OPERATOR_NAMES
from hyppm.ic.local_2lpt import fft_2lpt_psi1

RES = int(os.environ.get("G_RES", 512))
BOX = float(os.environ.get("G_BOX", 1000.0))
N_P = int(os.environ.get("G_NP", 8))
DTN = int(os.environ.get("G_DTYPE", 64))
CHUNK = int(os.environ.get("G_CHUNK", 2_000_000))
CKPT = os.environ.get("G_CKPT", "1") == "1"
BARRIER = os.environ.get("G_BARRIER", "1") == "1"
UNROLL = int(os.environ.get("G_UNROLL", 8))
SAVE_PHI = os.environ.get("G_SAVEPHI", "0") == "1"
CHAN_OUTER = os.environ.get("G_CHANOUTER", "0") == "1"
DT = jnp.float64 if DTN == 64 else jnp.float32
CS = 1.0
LOS = jnp.asarray([0.0, 0.0, 1.0], dtype=DT)
BIAS = dict(O_1=1.0, O_delta=0.8, O_delta2=0.3, O_s2=0.2, O_lap=0.1)
DISP = dict(sigma0_kms=300.0, c1=0.6, c2=0.2, cs=0.15)
N = RES ** 3
DX = BOX / RES


def best_partition(m_n, n_buckets):
    """Split the steps into <= n_buckets CONSECUTIVE groups minimising total substeps.

    Every step in a group runs the group's own `max(m_n)`, so the cost of a group is
    `len(group) * max(group)`. `m_n` is monotonically decreasing (2479, 1322, 1030, 879,
    788, 731, 698, 687 at RES=512 / N_P=8), so one group for all of them costs
    `8 * 2479 = 19832` against the native `8614` -- a 2.30x arithmetic overhead purely to
    make the scan length uniform. Splitting the big first step off recovers most of it:
    two groups cost `2479 + 7*1322 = 11733` (1.36x), three `9981` (1.16x), four `9226`
    (1.07x). Brute force over compositions -- `N_P` is 8.
    """
    n = len(m_n)
    best, best_cut = None, None
    def rec(start, left, cuts):
        nonlocal best, best_cut
        if start == n:
            tot = 0
            prev = 0
            for c in cuts + [n]:
                grp = m_n[prev:c]
                tot += len(grp) * max(grp)
                prev = c
            if best is None or tot < best:
                best, best_cut = tot, list(cuts)
            return
        if left == 1:
            rec(n, 0, cuts)
            return
        for c in range(start + 1, n + 1):
            rec(c, left - 1, cuts + [c]) if c < n else rec(n, 0, cuts)
    rec(0, n_buckets, [])
    bounds, prev = [], 0
    for c in (best_cut or []) + [n]:
        if c > prev:
            bounds.append((prev, c))
            prev = c
    return bounds, best


def freeze(cosmo):
    """Schedule and substep counts as plain Python numbers, resolved OUTSIDE any trace."""
    sch = driver.bullfrog_schedule(cosmo, hc.A_INI, 1.0, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, sch["all_a"], DX, CS)
    return dict(alpha=[float(v) for v in sch["alpha"]], beta=[float(v) for v in sch["beta"]],
                dd1=[float(v) for v in sch["ddrift1"]], dd2=[float(v) for v in sch["ddrift2"]],
                m_n=[int(v) for v in m_n], deta=[float(v) for v in deta_n])


def main():
    t_all = time.time()
    cosmo = hc.build_cosmo()
    tau = float(hyperbolic.critical_damping(CS, 2 * 2 * onp.pi / BOX))
    growth = float(cosmo.Dplusda(1.0))
    aH = 100.0 * float(cosmo.E(1.0))
    lam = onp.pi / (2 * DX)
    sch = freeze(cosmo)
    print(f"=== 1 Gpc/h, RES={RES} ({N/1e6:.1f}M particles), float{DTN}, N_P={N_P}, "
          f"chunk={CHUNK/1e6:g}M, checkpoint={CKPT} ===")
    print(f"    dx={DX:.4f} Mpc/h, mesh {N*(8 if DTN==64 else 4)/2**30:.3f} GiB, "
          f"particle vector {N*3*(8 if DTN==64 else 4)/2**30:.3f} GiB, "
          f"substeps {sum(sch['m_n'])}", flush=True)

    rng = onp.random.default_rng(0)
    # NOT a captured constant: `q` is 3.0 GiB at RES=512 and closing over it bakes it into the
    # executable -- XLA warned "4.30GB of constants captured during lowering" and it counts
    # against the same 40 GiB. Built inside the trace from three `arange`s instead, which is a
    # few elementwise ops and no residency.
    def build_q():
        i = jnp.arange(RES, dtype=DT) * DT(DX)
        return jnp.stack(jnp.meshgrid(i, i, i, indexing="ij"), axis=-1).reshape(-1, 3)
    RANK = int(os.environ.get("G_RANK", 5))
    basis = build_los_svd_basis(rng.uniform(0.5, 9.0, size=200_000), DX, n_cells=20,
                                n_modes=RANK)
    if DTN == 32:
        basis = tuple(x.astype(onp.float32)
                      if isinstance(x, onp.ndarray) and x.dtype == onp.float64 else x
                      for x in basis)
    d_obs = jnp.asarray(rng.normal(scale=0.1, size=(RES,) * 3)).astype(DT)
    print(f"    (Lagrangian grid built inside the trace, not captured)", flush=True)

    # ---- true BPTT: one scanned body, recomputed in the backward, nothing per-step stored.
    #
    # `jax.lax.scan` needs ONE body, so every BullFrog step must have the same `field_subcycle`
    # scan length -- but the CFL schedule gives each step its own (m_n = 2479, 1322, 1030, 879,
    # 788, 731, 698, 687). The fix is not to pad with no-ops: run `m_max` substeps at EVERY step
    # with `deta'_n = (m_n deta_n) / m_max`. That covers the identical conformal-time interval
    # `Delta_eta_n` in more, smaller substeps -- strictly a FINER discretisation of the same
    # integral, and unconditionally stable because `deta' <= deta <= max_stable_deta`. The price
    # is arithmetic, not accuracy: `N_P * m_max` substeps against `sum(m_n)`.
    SCAN_STEPS = os.environ.get("G_SCANSTEPS", "0") == "1"
    N_BUCKET = int(os.environ.get("G_BUCKETS", 1))

    BUCKETS, TOTAL_SUB = best_partition(sch["m_n"], N_BUCKET)
    print(f"    buckets {BUCKETS} -> {TOTAL_SUB} substeps "
          f"({TOTAL_SUB/max(sum(sch['m_n']),1):.2f}x native {sum(sch['m_n'])})", flush=True)

    def make_scan_step(m_scan):
        def scan_step(carry, consts):
            x, pi, phi, phi_prev = carry
            dd1, dd2, alpha, beta, deta_u = consts
            x_mid = x + dd1 * pi
            delta = scatter_multi_scan(x_mid, jnp.ones((N, 1), dtype=DT), RES, BOX, CHUNK)[0]
            delta = delta / (N / RES ** 3) - 1.0
            # `unroll` is `field_subcycle`'s own scan unroll factor, default 8. This project
            # already identified it as THE res_pm=768 memory blocker (temp 10.1/10.1/16.9/30.4
            # GiB for unroll 1/2/4/8) -- at RES=512 each unrolled body is mesh-sized. It is a
            # pure scheduling choice, verified there to change nothing computed at any value.
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta, DX, deta_u, CS, tau,
                                                  m_scan, unroll=UNROLL)
            if SAVE_PHI:
                # Mark the field solution saveable so the BPTT replay REUSES it instead of
                # recomputing it. The field solve is ~89% of the forward and a gradient runs the
                # dynamics three times (forward, replay, backward VJP), so this removes roughly
                # a third of the whole budget -- at the cost of storing 2 x 0.5 GiB per step.
                phi = jax.ad_checkpoint.checkpoint_name(phi, "phi")
                phi_prev = jax.ad_checkpoint.checkpoint_name(phi_prev, "phi_prev")
            acc = jnp.stack([-gradient(phi, DX, axis=a) for a in range(3)], axis=0)
            A = gather_multi(acc, x_mid, RES, BOX, CHUNK)
            pi = alpha * pi + beta * A
            return (x_mid + dd2 * pi, pi, phi, phi_prev), None
        return scan_step

    SEG = int(os.environ.get("G_SEG", 1))
    _POLICY = (jax.checkpoint_policies.save_only_these_names("phi", "phi_prev")
               if SAVE_PHI else None)

    def run_scanned(x, pi, phi, phi_prev):
        """Segmented BPTT over BUCKETS of BullFrog steps.

        Two nested ideas:

        * **BPTT via scan.** A `lax.scan` over steps emits ONE body and executes it
          sequentially, so the forward's working set stops growing with `N_P` (measured: 29.18
          GiB unrolled at `N_P=8` vs a flat 12.04 GiB scanned) and the backward replays one body
          at a time rather than letting eight unrolled bodies' live ranges overlap.
        * **Segmentation.** With `SEG = 1` the backward stores the carry once per step -- 4.0 GiB
          per step in float32 at RES=512, the exact measured slope of `grad ~ 23.4 + 4.0 N_P`.
          With `SEG = K` it stores `N_P/K` carries and REPLAYS `K` steps to rebuild each, so the
          residual term becomes `~(N_P/K + K) * 4 GiB`: the classical square-root BPTT trade.

        Buckets exist because `lax.scan` needs one static `field_subcycle` length while the CFL
        schedule gives each step its own; see `best_partition`.
        """
        dd1 = sch["dd1"]; dd2 = sch["dd2"]; al = sch["alpha"]; be = sch["beta"]
        carry = (x, pi, phi, phi_prev)
        for (lo, hi) in BUCKETS:
            m_b = max(sch["m_n"][lo:hi])
            deta_b = [sch["m_n"][n] * sch["deta"][n] / m_b for n in range(lo, hi)]
            consts = (jnp.asarray(dd1[lo:hi], dtype=DT), jnp.asarray(dd2[lo:hi], dtype=DT),
                      jnp.asarray(al[lo:hi], dtype=DT), jnp.asarray(be[lo:hi], dtype=DT),
                      jnp.asarray(deta_b, dtype=DT))
            step = make_scan_step(m_b)
            k = hi - lo
            if SEG < 0:
                # maximal: ONE stored carry per bucket, replaying the whole bucket. The
                # `k/d + d` optimum assumes the replay is free of residency, which it is not
                # quite -- measured, SEG=4 beat the "optimal" SEG=2 at k=8 (34.64 vs 36.58 GiB),
                # so fewer stored carries is worth more here than the formula says.
                seg = k
            elif SEG == 0:
                # auto: the divisor of this bucket's length minimising the BPTT residual term
                # `k/d + d`. Buckets have awkward lengths (the optimal partitions are (1,7),
                # (1,1,6), (1,1,1,5)), so a single global SEG would silently fall back to 1 on
                # most of them -- which is what made BUCKETS=3 use MORE gradient memory than
                # BUCKETS=1 in a first test, not less.
                seg = min((d for d in range(1, k + 1) if k % d == 0),
                          key=lambda d: k // d + d)
            else:
                seg = SEG if (SEG > 1 and k % SEG == 0) else 1
            if seg > 1:
                n_seg = k // seg
                consts = tuple(c.reshape(n_seg, seg) for c in consts)

                def segment(cr, sc, _step=step):
                    return jax.lax.scan(_step, cr, sc)[0], None

                body = (jax.checkpoint(segment, policy=_POLICY) if CKPT else segment)
            else:
                body = (jax.checkpoint(step, policy=_POLICY) if CKPT else step)
            carry, _ = jax.lax.scan(body, carry, consts)
            if BARRIER and len(BUCKETS) > 1:
                # The BUCKET loop is itself an unrolled Python `for` -- the same construct that
                # cost 17 GiB one level down. Each bucket is a separate `lax.scan` with its own
                # working set, and nothing orders one bucket's temporaries after the previous
                # one's, which is the leading suspect for why B=3 needs MORE memory (41.4 GiB)
                # than B=1 (34.6) despite storing FEWER carries (3 vs 2 -- wait, more; see the
                # sweep in sec 18).
                carry = jax.lax.optimization_barrier(carry)
        return carry

    def step_body(n, x, pi, phi, phi_prev):
        x_mid = x + DT(sch["dd1"][n]) * pi
        delta = scatter_multi_scan(x_mid, jnp.ones((N, 1), dtype=DT), RES, BOX, CHUNK)[0]
        delta = delta / (N / RES ** 3) - 1.0
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta, DX, sch["deta"][n], CS, tau,
                                              sch["m_n"][n], unroll=UNROLL)
        acc = jnp.stack([-gradient(phi, DX, axis=a) for a in range(3)], axis=0)
        A = gather_multi(acc, x_mid, RES, BOX, CHUNK)
        pi = DT(sch["alpha"][n]) * pi + DT(sch["beta"][n]) * A
        return x_mid + DT(sch["dd2"][n]) * pi, pi, phi, phi_prev

    # GROUPED checkpointing. `jax.checkpoint` on each step individually saves that step's
    # (x, pi, phi, phi_prev) -- 4 GiB in float32 at RES=512 -- but the measured cost is 8.6 GiB
    # per step (`grad ~ 18.2 + 8.6 N_P` GiB, fitted over N_P = 2, 4, 8), i.e. about half is the
    # residual and half is per-step recompute working set that the UNROLLED outer loop lets
    # overlap. Grouping G steps under one checkpoint trades residual count for recompute depth:
    # ceil(N_P/G) residuals instead of N_P, at the cost of replaying G steps per group.
    GROUP = int(os.environ.get("G_GROUP", 1))

    def run_group(n0, k, x, pi, phi, phi_prev):
        for j in range(k):
            x, pi, phi, phi_prev = step_body(n0 + j, x, pi, phi, phi_prev)
        return x, pi, phi, phi_prev

    grouped = (jax.checkpoint(run_group, static_argnums=(0, 1)) if CKPT else run_group)

    # The IC and bias stages historically ran in float64 regardless of the model's own dtype.
    # At RES=512 that is expensive in a way an HLO probe made visible: `build_operators_jax`
    # returns SEVEN mesh-sized fields (7 GiB in float64) and `psi_1` is an `(n, 3)` float64 =
    # 3 GiB, and `f64[512,512,512]` was among the most numerous buffers in the whole gradient.
    # `G_OPDTYPE=32` runs both in the model's dtype instead. Default 64 = unchanged.
    OPDT = jnp.float64 if int(os.environ.get("G_OPDTYPE", 64)) == 64 else jnp.float32

    def _bias_stage(dL):
        """delta_L -> the two per-particle arrays the deposit consumes.

        Reduced to `(w, sx)` BEFORE the dynamics and never referenced again: computing them
        after the loop -- the natural reading order -- pins all six operator meshes live across
        every BullFrog step and their cotangents across the whole backward.
        """
        ops = build_operators_jax(dL.astype(OPDT), BOX, lam,
                                  dtype=(None if OPDT is jnp.float64 else OPDT))
        sx = (sigma_v_lagrangian(ops, **DISP) / aH).reshape(-1).astype(DT)
        w = sum(BIAS[nm] * ops[nm] for nm in OPERATOR_NAMES).reshape(-1).astype(DT)
        return w, sx

    def _ic_stage(dL):
        psi1 = fft_2lpt_psi1(dL.astype(OPDT), BOX).reshape(-1, 3)
        x, pi = driver.initial_state(cosmo, build_q().astype(psi1.dtype), psi1, 0.0, hc.A_INI)
        return x.astype(DT), pi.astype(DT)

    # Both run ONCE, in float64, and between them hold ~10 mesh-sized float64 intermediates
    # (`build_operators_jax` alone returns seven, and `psi_1` is an (n, 3) float64 = 3 GiB).
    # Unwrapped, autodiff STORES all of that for the entire backward -- including across every
    # BullFrog step, which is the wrong place to be holding the initial-conditions stage.
    # Checkpointed, the backward replays them, which is two FFT passes.
    _bias = jax.checkpoint(_bias_stage) if CKPT else _bias_stage
    _ic = jax.checkpoint(_ic_stage) if CKPT else _ic_stage

    def forward(dL):
        w, sx = _bias(dL)
        x, pi = _ic(dL)
        phi = jnp.zeros((RES,) * 3, dtype=DT)
        phi_prev = phi
        if SCAN_STEPS:
            x, pi, phi, phi_prev = run_scanned(x, pi, phi, phi_prev)
            pos_s = x + jnp.sum(pi * LOS, -1, keepdims=True) * DT(growth) * LOS
            return deposit_los_fused_scan(pos_s, w, sx, RES, BOX, basis, 2, CHUNK,
                                          CHAN_OUTER)
        for n0 in range(0, N_P, GROUP):
            k = min(GROUP, N_P - n0)
            x, pi, phi, phi_prev = grouped(n0, k, x, pi, phi, phi_prev)
            if BARRIER:
                # The BullFrog loop is an unrolled Python `for`, and its steps' working sets
                # overlap: the forward's peak grows 2.9 GiB PER STEP (12.04 / 17.94 / 29.18 GiB
                # at N_P = 2 / 4 / 8) even though each step's `acc` and gathered `A` are dead as
                # soon as `pi` is formed. Nothing in the graph orders one step's temporaries
                # after the previous step's, so the scheduler is free to overlap them. This makes
                # the ordering explicit. It changes no value -- `optimization_barrier` is the
                # identity -- and grouped checkpointing did NOT fix this (89.4 -> 77.6 GiB from
                # GROUP 1 -> 4), which is what identifies liveness rather than residuals as the
                # binding term.
                x, pi, phi, phi_prev = jax.lax.optimization_barrier(
                    (x, pi, phi, phi_prev))
        pos_s = x + jnp.sum(pi * LOS, -1, keepdims=True) * DT(growth) * LOS
        return deposit_los_fused_scan(pos_s, w, sx, RES, BOX, basis, 2, CHUNK,
                                          CHAN_OUTER)

    def loss(dL):
        return jnp.sum((forward(dL) - d_obs) ** 2).astype(jnp.float64)

    dL0 = jnp.asarray(rng.normal(scale=0.05, size=(RES,) * 3)).astype(DT)
    out = {"config": dict(res=RES, box=BOX, n_p=N_P, dtype=DTN, chunk=CHUNK, ckpt=CKPT,
                          group=GROUP, barrier=BARRIER, scan_steps=SCAN_STEPS, seg=SEG, buckets=len(BUCKETS), substeps_run=TOTAL_SUB, unroll=UNROLL, rank=RANK, save_phi=SAVE_PHI, chan_outer=CHAN_OUTER, opdtype=int(os.environ.get("G_OPDTYPE", 64)),
                          n_particles=N, substeps=sum(sch["m_n"]))}

    for lbl, fn in (("forward", jax.jit(forward)), ("gradient", jax.jit(jax.grad(loss)))):
        try:
            t0 = time.time()
            comp = fn.lower(dL0).compile()
            m = comp.memory_analysis()
            tc = time.time() - t0
            tot = (m.temp_size_in_bytes + m.argument_size_in_bytes
                   + m.output_size_in_bytes) / 2 ** 30
            print(f"    {lbl:9s} compile {tc:6.1f}s   temp {m.temp_size_in_bytes/2**30:6.2f} "
                  f"args {m.argument_size_in_bytes/2**30:5.2f} out "
                  f"{m.output_size_in_bytes/2**30:5.2f}  TOTAL {tot:6.2f} GiB", flush=True)
            if os.environ.get("G_PROBE", "0") == "1":
                # Which arrays, and HOW MANY of each -- the count is what separates "one big
                # buffer" from "one per BullFrog step", and that distinction is the whole
                # question when the memory law is linear in N_P.
                txt = comp.as_text()
                sizes, counts = {}, {}
                for shp in re.findall(r"\b([fsupb]\d+\[[0-9,]+\])", txt):
                    base, dims = shp.split("[")
                    bits = int(re.match(r"[a-z](\d+)", base).group(1))
                    nn = 1
                    for d in dims.rstrip("]").split(","):
                        if d:
                            nn *= int(d)
                    sizes[shp] = nn * bits / 8
                    counts[shp] = counts.get(shp, 0) + 1
                print(f"      largest shapes in the {lbl} module:")
                for shp, b in sorted(sizes.items(), key=lambda kv: -kv[1])[:10]:
                    print(f"        {b/2**30:8.3f} GiB x{counts[shp]:4d}  {shp}", flush=True)
                del txt
            if os.environ.get("G_COMPILE_ONLY", "0") == "1":
                out[lbl] = dict(compile_s=tc, temp_gib=m.temp_size_in_bytes / 2 ** 30,
                                total_gib=tot)
                del comp
                gc.collect()
                continue
            r = fn(dL0); jax.block_until_ready(r)
            t0 = time.time(); r = fn(dL0); jax.block_until_ready(r); tw = time.time() - t0
            val = (float(jnp.std(r)) if lbl == "forward"
                   else float(jnp.linalg.norm(r)))
            print(f"    {lbl:9s} {tw:7.2f}s   "
                  f"{'mesh std' if lbl == 'forward' else '|grad|'} {val:.6g}", flush=True)
            out[lbl] = dict(compile_s=tc, wall_s=tw, temp_gib=m.temp_size_in_bytes / 2 ** 30,
                            total_gib=tot, value=val)
            del r, comp
        except Exception as e:
            msg = str(e).splitlines()[0][:140]
            print(f"    {lbl:9s} FAIL  {msg}", flush=True)
            out[lbl] = {"fail": msg}
        gc.collect()

    out["total_s"] = time.time() - t_all
    d = os.environ.get("HYPPM_OUT", "../results")
    with open(os.path.join(d, f"gpc512_full_gradient_f{DTN}_np{N_P}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"    total {out['total_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
