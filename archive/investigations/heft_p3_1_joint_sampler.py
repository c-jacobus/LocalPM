"""A.2 -- joint HMC over `(x_hat, c1, c2)` with the bias coefficients MARGINALIZED analytically.

Why this shape. Item 2 established that profiling a `262,144`-dimensional nuisance field and then
estimating parameters at the profiled point is biased by `50-113 sigma` (Neyman-Scott). The `b_i`
enter linearly so they marginalize in closed form (A.1, gates J1/J2 passed). `(c1, c2)` enter
NONLINEARLY through `T(k)` so they must be sampled. The field must be sampled because it is the
dominant nuisance -- and, per the revised-scope diagnostic, because typical-set field samples carry
the small-scale power the MAP lacks, which is what drives `b_lap`'s `100 sigma` bias.

    target:  U(x, c1, c2) = -[ log_prior(x) + log Z_b(x, c1, c2) + log_prior_c(c1, c2) ]

`log Z_b` is A.1's exact Gaussian marginal, so `b` never enters the chain state; its conditional
posterior is available in closed form at every field sample for reporting.

SCOPE, stated up front because the justification changed. Sampling `(c1,c2)` is NOT expected to fix
`b_delta2` or `b_lap` by breaking a degeneracy -- the free discriminator showed neither is
transfer-degenerate (`b_lap` is still `-102.9 sigma` with `c1` forced to `0`). It is done because
profiling ANY nuisance is what Neyman-Scott punishes. The expected outcome is
approximately-unbiased `b_1`, `b_delta`, `b_s2`, and a much-improved `b_lap` (power-driven, and
sampled fields have correct power), with `b_delta2` still biased (phase-driven).

MASS MATRIX. The field block uses the measured shell Fisher. The `(c1,c2)` block is measured
EXPLICITLY as a `2x2` by central differences of the gradient -- not assumed diagonal -- because the
plan flags the `b_lap`-`c1` degeneracy and the A.1 correlation matrix put the genuinely flat
direction in the nuisance block. A diagonal guess there is exactly the kind of assumption that
costs a chain its mixing.

CONVENTIONS, all load-bearing and all previously earned: the field force is `conj(jax.grad(U))`
(JAX returns the conjugate Wirtinger derivative); every field inner product is the real
`Re(sum(conj(u) v))`; the physical-subspace projection is `rfftn(irfftn(.))`, never zeroing the
`weight=1` planes.
"""
import os
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import (RES, BOXSIZE, build_q_grid, make_forward, make_forward_deposited,
                               BUDGET_FRAC)
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_operators_jax import OPERATOR_NAMES
from hyppm.inference.heft_p3_1_map import build_mass_for_config, _ip, TRUE_BIAS, run_map_lbfgs
from heft_p3_1_r_decomposition import decompose
from heft_p3_1_barrier_test import build_wf_start
from heft_p3_1_lpt_recon import zeldovich_displacement, deposit_undisplaced

LOGD = os.environ.get("FLATDIR_OUT", "/pscratch/sd/c/cjacobus/hyppm_runs/heft_p3_1_logs")
NOP = len(OPERATOR_NAMES)


def make_target(fwd_dep, x2s, lpw, d_target, kmag_j, inv_var_k, sigma_b, sigma_c):
    """Returns `U(x, c1, c2)` with `b` analytically marginalized, plus a `b_conditional` reporter."""
    P_b = jnp.eye(NOP) / sigma_b ** 2
    logdet_Sig_b = 2.0 * NOP * jnp.log(sigma_b)
    w = inv_var_k.reshape(-1)
    y = None  # bound below

    def pieces(x, c1, c2):
        dep = fwd_dep(x2s(x))
        T_k = 1.0 - c1 * kmag_j ** 2 - c2 * kmag_j ** 4
        d_hat = jnp.stack([jnp.fft.rfftn(dep[nm]) for nm in OPERATOR_NAMES], axis=-1)
        X = (d_hat * T_k[..., None]).reshape(-1, NOP)
        yy = jnp.fft.rfftn(d_target).reshape(-1)
        Xw = X * w[:, None]
        A = jnp.real(jnp.conj(Xw).T @ X)
        Atb = jnp.real(jnp.conj(Xw).T @ yy)
        yWy = jnp.sum(w * jnp.abs(yy) ** 2)
        return A, Atb, yWy

    def log_Z_b(x, c1, c2):
        A, Atb, yWy = pieces(x, c1, c2)
        A_post = A + P_b
        # -2 loglik(b) = b^T A b - 2 b^T Atb + yWy ; complete the square about the POSTERIOR mean
        b_post = jnp.linalg.solve(A_post, Atb)          # mu_p = 0, so P_b mu_p vanishes
        quad = yWy - Atb @ b_post
        _, ld_post = jnp.linalg.slogdet(A_post)
        # log Z = -0.5*yWy + 0.5*Atb^T A_post^-1 Atb - 0.5*logdet(Sigma_b) - 0.5*logdet(A_post)
        #         + (k/2)log(2pi) - (k/2)log(2pi)   [prior norm cancels against the integral]
        return -0.5 * quad - 0.5 * logdet_Sig_b - 0.5 * ld_post

    def log_prior_c(c1, c2):
        return -0.5 * (c1 ** 2 + c2 ** 2) / sigma_c ** 2

    # PRIOR-ONLY MODE, for the correctness gate in `heft_p3_1_sampler_prior_gate.py`. Dropping
    # `log_Z_b` leaves a target that is exactly the whitened prior times an independent
    # `N(0, sigma_c^2)` on each nuisance -- both known in closed form -- so the leapfrog, the mass
    # matrix application, the `rfftn(irfftn(.))` projection, the complex-gradient convention
    # (`jax.grad` returns the CONJUGATE Wirtinger derivative, so descent is `-conj(g)`) and the
    # accept/reject can all be validated end to end, through the REAL code path rather than a
    # reimplementation of it. Every fix made to this sampler so far has been peripheral -- mass
    # matrix, step size, start point -- and none of them would have caught an error in the core.
    prior_only = os.environ.get("JS_PRIOR_ONLY", "0") == "1"

    def U(x, c1, c2):
        if prior_only:
            return -(lpw(x) + log_prior_c(c1, c2))
        return -(lpw(x) + log_Z_b(x, c1, c2) + log_prior_c(c1, c2))

    def b_conditional(x, c1, c2):
        A, Atb, _ = pieces(x, c1, c2)
        A_post = A + P_b
        cov = jnp.linalg.inv(A_post)
        return jnp.linalg.solve(A_post, Atb), jnp.sqrt(jnp.diag(cov))

    return U, b_conditional


def main():
    nbar = float(os.environ.get("JS_NBAR", "3e-4"))
    noise_seed = int(os.environ.get("JS_NOISE_SEED", "0"))
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_leap = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    burn = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    sigma_b = float(os.environ.get("JS_SIGMA_B", "10.0"))
    sigma_c = float(os.environ.get("JS_SIGMA_C", "1.0"))
    # `make_target` reads this too, for its own closure; `main` needs its own binding because the
    # closure's is not in scope here.
    prior_only = os.environ.get("JS_PRIOR_ONLY", "0") == "1"
    start_file = os.environ.get("JS_START_FILE", "")

    dx = BOXSIZE / RES
    print(f"=== A.2 joint (x, c1, c2) sampler, b marginalized: RES={RES}, BOX={BOXSIZE}, "
          f"n_bar={nbar:.1e}, budget_frac={BUDGET_FRAC}, L={n_leap} ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    fwd_dep = make_forward_deposited(cosmo, q_grid, hc.A_INI, hc.A_END)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(int(os.environ.get("HEFT_TRUTH_SEED", "0"))))
    d_clean = jax.lax.stop_gradient(forward(s_true))
    nv = 1.0 / (nbar * dx ** 3)
    d_target = d_clean + jnp.asarray(
        onp.random.default_rng(1000 + noise_seed).normal(scale=onp.sqrt(nv), size=(RES,) * 3))

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    wH = onp.full(kmag.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    inv_var_k = jnp.asarray(wH / (RES ** 3 * nv))
    kj = jnp.asarray(kmag)
    k_edges = onp.geomspace(2 * onp.pi / BOXSIZE, (onp.pi / dx) * 1.001, 6)
    b_true = onp.array([TRUE_BIAS[nm] for nm in OPERATOR_NAMES])

    c0 = (0.0, 0.0)
    U, b_cond = make_target(fwd_dep, x2s, lpw, d_target, kj, inv_var_k, sigma_b, sigma_c)
    Uj = jax.jit(U)
    # ONE gradient call for all three blocks. Calling `grad(argnums=0)` and `grad(argnums=(1,2))`
    # separately -- as the first version did -- runs the whole forward model TWICE per leapfrog
    # step for no reason, since both gradients come from the same backward pass. This is a clean 2x.
    vg_all = jax.jit(jax.value_and_grad(U, argnums=(0, 1, 2)))

    def project(z):
        return jnp.fft.rfftn(jnp.fft.irfftn(z, s=(RES, RES, RES)))

    # START MODES. `recon` is the one J4 motivated: J4 found that the RECONSTRUCTION-initialized
    # basin is the only one of three whose marginalized parameters all land within `1.55 sigma`
    # (the others are `6.35` and `9.33`), so the pipeline's basin-selection step should BE the
    # reconstruction -- and, per HEADLINE 1, without a MAP descent anywhere in it. This builds the
    # start directly from the reconstruction instead of from a saved MAP file.
    #
    # Arm and hyperparameters are NOT re-scanned here; they are the ones the phase scan already
    # selected AT THIS EXACT CONFIG (`RES=64`, `BOXSIZE=200`, `n_bar=3e-4`, per-voxel SNR `0.129`):
    # `WFFULL R=12.5 a=0.6`, which beat the Wiener filter in 5/5 shells. Reusing a different
    # config's winner would repeat this track's own recurring mistake of evaluating a fitted choice
    # outside the regime it was fitted in -- the noiseless scan's winner is `R=6.25`, and the
    # raw-data-sourced arms collapse outright at this noise level.
    start_mode = os.environ.get("JS_START_MODE", "")
    if start_mode == "recon":
        k_f_b, k_nyq_b = 2 * onp.pi / BOXSIZE, onp.pi / dx
        k_edges_cal = onp.geomspace(k_f_b, k_nyq_b * 1.001, 9)
        x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
        d_wf = onp.asarray(jnp.fft.irfftn(x2s(x_wf), s=(RES,) * 3))
        R_rec = float(os.environ.get("JS_RECON_R", "12.5"))
        a_rec = float(os.environ.get("JS_RECON_A", "0.6"))
        psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, R_rec)
        rec = deposit_undisplaced(a_rec * psi_wf, d_wf, BOXSIZE, RES, 3)
        x0 = project(s2x(jnp.fft.rfftn(jnp.asarray(rec))))
        print(f"  start: RECONSTRUCTION (WFFULL R={R_rec:g} a={a_rec:g}), no MAP descent",
              flush=True)
    elif start_mode == "reconmap":
        # J6 showed the reconstruction ALONE is a bad start (1/30 realizations within 2 sigma), and
        # that removing the MAP descent -- which I did on the strength of HEADLINE 1's "don't
        # minimize" -- is what broke it. J4's only good arm was recon -> MAP -> displace, but at
        # N=1. This reproduces that pipeline, with ONE deliberate change: the reconstruction is the
        # same WFFULL arm J6 uses, not J4's raw-data recon. That makes J7 differ from J6 in exactly
        # one step -- the L-BFGS descent -- so the paired difference ISOLATES the MAP step instead
        # of confounding it with a change of reconstruction.
        k_f_b, k_nyq_b = 2 * onp.pi / BOXSIZE, onp.pi / dx
        k_edges_cal = onp.geomspace(k_f_b, k_nyq_b * 1.001, 9)
        x_wf = build_wf_start(forward, draw, s2x, kmag, k_edges_cal, d_target)
        d_wf = onp.asarray(jnp.fft.irfftn(x2s(x_wf), s=(RES,) * 3))
        R_rec = float(os.environ.get("JS_RECON_R", "12.5"))
        a_rec = float(os.environ.get("JS_RECON_A", "0.6"))
        n_map = int(os.environ.get("JS_MAP_ITERS", "120"))
        psi_wf = zeldovich_displacement(d_wf, BOXSIZE, RES, R_rec)
        rec = deposit_undisplaced(a_rec * psi_wf, d_wf, BOXSIZE, RES, 3)
        x_r0 = project(s2x(jnp.fft.rfftn(jnp.asarray(rec))))
        # amplitude scan before descending, as `heft_p3_1_flat_direction` does: the reconstruction's
        # overall scale is arbitrary (its score is rescale-invariant) and L-BFGS started at the
        # wrong scale wastes its first iterations recovering it.
        Uc = lambda xx: float(U(xx, 0.0, 0.0))
        best_c = min(((Uc(c * x_r0), c) for c in onp.geomspace(1e-3, 3.0, 19)))[1]
        x_r0 = best_c * x_r0
        print(f"  start: RECONSTRUCTION (WFFULL R={R_rec:g} a={a_rec:g}) -> L-BFGS MAP "
              f"({n_map} iters); recon scale c={best_c:.5f}", flush=True)
        # `run_map_lbfgs` takes the RAW `jax.value_and_grad` and conjugates internally
        # (`G = jnp.conj(g)`), exactly as `heft_p3_1_flat_direction` calls it. Passing an
        # already-conjugated gradient here would double-conjugate and send it uphill.
        vg_map = jax.jit(jax.value_and_grad(lambda xx: U(xx, 0.0, 0.0)))
        mass_map = build_mass_for_config(lambda xx: -U(xx, 0.0, 0.0) - lpw(xx),
                                         project(s2x(s_true)), kmag, k_edges, RES, BOXSIZE)
        t_map = time.time()
        x0 = run_map_lbfgs(Uc, vg_map, x_r0, mass_map, s_true, x2s, kmag, k_edges, n_map,
                           label="RECONMAP")
        x0 = project(x0)
        print(f"  MAP descent: -lnP {Uc(x_r0):.6e} -> {Uc(x0):.6e}  ({time.time()-t_map:.0f}s)",
              flush=True)
    elif start_file and os.path.exists(start_file):
        x0 = project(jnp.asarray(onp.load(start_file)))
        print(f"  start: file {start_file}", flush=True)
    else:
        x0 = project(s2x(s_true))
        print(f"  start: the TRUTH field", flush=True)

    # TYPICAL-SET TOP-UP. A chain started at a MAP must climb `~d/2` nats to reach the typical set
    # -- measured at 1400 samples getting only 97% of the way and still failing the drift test --
    # and J4 needs SEVERAL equilibrated chains from DIFFERENT basins, so every one of them would
    # pay that climb. The MAP's deficit is specifically MISSING POWER: it is shrunk to the prior
    # mean above the `F(k)=1` ceiling (measured `0.227 -> 0.0003` per dof against the truth's
    # `1.0`). So top each shell up to unit per-dof power with RANDOM phases:
    #     x0 -> x0 + sqrt(max(0, 1 - v_shell)) * prior_draw|shell
    # This starts the chain where the posterior actually lives while PRESERVING basin identity,
    # because which basin a field is in is determined by its constrained low-`k` modes -- exactly
    # the shells where `v_shell ~ 1` already and the top-up adds nothing. It is a start, not an
    # estimator, so the random phases cost nothing.
    # SHELL-SELECTIVE, not isotropic. The isotropic version above needed the low-`k` shells to be
    # perturbed too, and an isotropic displacement large enough to reach the typical set needs
    # `pert ~ 1.0` -- precisely where basin identity was MEASURED to break down, so it would
    # destroy the very thing J4 exists to compare. The power table says which shells actually need
    # it: the MAP is at unit power in the constrained shells and shrunk to the prior mean only
    # ABOVE the `F(k)=1` ceiling. So freeze the constrained shells outright and fill only the
    # prior-dominated ones. This preserves shell-1 phase EXACTLY (by construction -- and it is
    # measured below anyway, because "by construction" has been wrong here before) while still
    # landing at unit per-dof prior power overall.
    #
    # The corner modes matter and are easy to miss: `kmag` reaches `sqrt(3) k_Nyq` at the cube
    # corners while `k_edges` stops at `k_Nyq`, so ~48% of the grid sits above the top shell
    # (`mask_frac = 0.519` is the fraction INSIDE the Nyquist sphere). The operators are sharp-k
    # filtered at `LAM = k_Nyq`, so the likelihood does not constrain those modes AT ALL -- they
    # are pure prior, and leaving them at the MAP's shrunken values would make the prior gate
    # unreachable no matter what the resolved shells do. They get their own bin, and a coverage
    # assertion checks that the bins partition all `RES**3` real dofs, because a shell set that
    # silently covered only half the dofs has already faked a 13,727-nat error once in this track.
    if os.environ.get("JS_TOPUP", "0") in ("1", "shell"):
        n_freeze = int(os.environ.get("JS_FREEZE_SHELLS", "2"))
        # default ON for a reconstruction start (arbitrary amplitude), OFF otherwise
        rescale_frozen = os.environ.get(
            "JS_RESCALE_FROZEN",
            "1" if start_mode in ("recon", "reconmap") else "0") == "1"
        xz = onp.array(onp.asarray(x0))
        # The perturbation must live in the same subspace the chain does, or it injects power that
        # `project` then partly removes. So project the draw.
        pr = onp.asarray(project(s2x(draw(onp.random.default_rng(7777 + noise_seed)))))
        # shell-1 phase BEFORE, to verify the freeze rather than assert it
        m1 = (kmag >= k_edges[0]) & (kmag < k_edges[1])
        ph_before = onp.angle(xz[m1]).copy()
        x1_before = xz[m1].copy()

        # bin 1 starts at 0, not at `k_edges[0]`: `kmag[0,0,0] = 0` sits BELOW the first shell
        # edge, so a bin set keyed on `k_edges` alone leaves the DC mode unaccounted -- the
        # coverage gate caught exactly this (262143 vs 262144). DC belongs in the frozen set
        # anyway: it is the field's mean, the most constrained mode there is, and randomizing it
        # is never what a typical-set displacement wants.
        bins = [(0.0 if i == 0 else k_edges[i], k_edges[i + 1], f"shell {i+1}")
                for i in range(len(k_edges) - 1)]
        bins.append((k_edges[-1], (onp.pi / dx) * onp.sqrt(3) * 1.0001, "corners (>k_Nyq)"))

        # PER-SHELL TARGETS, CALIBRATED -- not 1.0. The `wH`-weighted per-dof power of a PROJECTED
        # field does not read 1.0 even for a perfect typical-set field: `project` replaces each mode
        # on the `kz in {0, Nyq}` planes by its average with the conjugate of its partner, halving
        # that region's power while `wH` still counts the dofs. Measured on projected prior draws
        # the per-shell values come out ~0.95-0.99, not 1.00. Topping up to a hard 1.0 therefore
        # "corrects" a projection artefact and OVERSHOOTS: at a start already AT the typical set
        # (J5 begins at its own truth field) the displaced field read `0.99932` against a projected
        # reference of `0.98444`, a 5.9-sd overshoot, and `0.98266 + sum(a^2) = 0.998` accounts for
        # it exactly. So calibrate the target per shell from projected prior draws.
        n_cal = int(os.environ.get("JS_NCAL", "8"))
        cal = [onp.asarray(project(s2x(draw(onp.random.default_rng(4000 + q)))))
               for q in range(n_cal)]
        v_ref = []
        for (lo, hi, _lab) in bins:
            mm = (kmag >= lo) & (kmag < hi)
            nd = wH[mm].sum()
            v_ref.append(float(onp.mean([(wH[mm] * onp.abs(cc[mm]) ** 2).sum() / max(nd, 1)
                                         for cc in cal])) if nd >= 2 else 1.0)
        print(f"    per-shell targets from {n_cal} projected prior draws (NOT 1.0): "
              + " ".join(f"{v:.4f}" for v in v_ref), flush=True)
        print(f"  shell-selective typical-set displacement "
              f"(freeze shells 1-{n_freeze}, fill the rest):", flush=True)
        dof_seen = 0.0
        for i, (lo, hi, lab) in enumerate(bins):
            m = (kmag >= lo) & (kmag < hi)
            nd = wH[m].sum()
            dof_seen += nd
            if nd < 2:
                continue
            v = float((wH[m] * onp.abs(xz[m]) ** 2).sum() / nd)
            if i < n_freeze:
                # RESCALE, don't randomize. A reconstruction supplies PHASE -- its score is
                # explicitly phase-based and invariant under any positive rescaling -- so its
                # amplitude in the frozen shells is arbitrary and freezing it as-is would start the
                # chain off the typical set in exactly the shells that carry basin identity. A pure
                # rescale fixes the power while leaving every phase bit-identical, which the
                # shell-1 gate below then verifies rather than assumes.
                if rescale_frozen and v > 0:
                    f_res = onp.sqrt(v_ref[i] / v)
                    xz[m] = xz[m] * f_res
                    print(f"    [{lo:7.4f},{hi:7.4f}) {lab:>17}  v={v:7.4f} (tgt {v_ref[i]:6.4f})"
                          f"  FROZEN, rescaled x{f_res:.4f} (ndof {nd:.0f})", flush=True)
                else:
                    print(f"    [{lo:7.4f},{hi:7.4f}) {lab:>17}  v={v:7.4f} (tgt {v_ref[i]:6.4f})"
                          f"  FROZEN (ndof {nd:.0f})", flush=True)
                continue
            # The coefficient must account for the DRAW's own power, not assume it is 1. `pr` is a
            # projected prior draw, so its per-dof power in this shell is `v_pr ~ v_ref ~ 1.75` in
            # this normalization, and `a = sqrt(v_ref - v)` therefore adds `a^2 v_pr =
            # (v_ref - v) v_ref` -- overshooting by a factor of `v_ref`. Measured at a
            # reconstruction start, where `v << v_ref`: shell 3 landed at `2.7844` against a target
            # of `1.7285`, and `v + (v_ref - v) v_ref = 2.891` accounts for it. The error is
            # second-order (and was invisible) at a truth-field start, where `v ~ v_ref` makes `a`
            # tiny. Solving `v + a^2 v_pr = v_ref` with `v_pr` MEASURED needs no assumption at all.
            v_pr = float((wH[m] * onp.abs(pr[m]) ** 2).sum() / nd)
            a = onp.sqrt(max(0.0, (v_ref[i] - v) / max(v_pr, 1e-300)))
            xz[m] = xz[m] + a * pr[m]
            print(f"    [{lo:7.4f},{hi:7.4f}) {lab:>17}  v={v:7.4f} (tgt {v_ref[i]:6.4f})"
                  f" -> add {a:6.4f} -> {float((wH[m]*onp.abs(xz[m])**2).sum()/nd):7.4f}"
                  f"  (ndof {nd:.0f})", flush=True)
        # coverage: the bins must partition every real dof, or the prior gate is meaningless
        print(f"    coverage: {dof_seen:.0f} real dofs binned vs RES^3 = {RES**3} "
              f"({'EXACT' if abs(dof_seen - RES**3) < 0.5 else 'MISMATCH -- gate invalid'})",
              flush=True)
        x0 = project(jnp.asarray(xz))

        # ---- GATE 1: per-dof prior power, against the PROJECTED reference -------------------
        # The obvious target is `1.000`, and that is WRONG here. `project = rfftn(irfftn(.))` is
        # idempotent (checked, `2.8e-15`) but it is NOT the identity: it forces the imaginary parts
        # to zero on the `kz in {0, Nyq}` planes, which removes ~1.6% of the whitened prior's power.
        # The sampler lives entirely on that projected subspace -- `project` is applied at every
        # leapfrog step -- so the subspace's OWN typical per-dof prior power is what a correctly
        # displaced field should read, and that is `0.9844`, not `1.0`. Measured, not assumed:
        # `-2 lpw/RES^3` reads `1.0022` for `s2x(s_true)` and `0.9861` for `project(s2x(s_true))`.
        # A gate hard-coded to `1.000` fails a perfectly good displacement, which is what the first
        # version of this gate did. So calibrate it here, from projected prior draws (cheap -- FFTs
        # and `lpw`, no forward model), and compare against that reference and its own scatter.
        ref = onp.array([-2.0 * float(lpw(project(s2x(draw(onp.random.default_rng(3000 + q))))))
                         / RES ** 3 for q in range(8)])
        pc = -2.0 * float(lpw(x0)) / RES ** 3
        r_mu, r_sd = float(ref.mean()), float(ref.std())
        tol = max(3.0 * r_sd, 3.0 * onp.sqrt(2.0 / RES ** 3))
        print(f"    GATE prior calibration: -2 log_prior/RES^3 = {pc:.5f}  vs projected-prior "
              f"reference {r_mu:.5f} +/- {r_sd:.5f} (8 draws)", flush=True)
        print(f"      deviation {abs(pc - r_mu):.5f} vs tol {tol:.5f} -> "
              f"{'PASS' if abs(pc - r_mu) < tol else 'FAIL'}   "
              f"[unprojected truth reads {-2.0*float(lpw(s2x(s_true)))/RES**3:.5f}, "
              f"projected truth {-2.0*float(lpw(project(s2x(s_true))))/RES**3:.5f}]", flush=True)
        # ---- GATE 1b: the FROZEN shells must sit near their targets, checked per shell ------
        froz_bad = []
        for i in range(min(n_freeze, len(bins))):
            lo, hi, lab = bins[i]
            mm = (kmag >= lo) & (kmag < hi)
            nd = wH[mm].sum()
            if nd < 2:
                continue
            v_now = float((wH[mm] * onp.abs(onp.asarray(x0)[mm]) ** 2).sum() / nd)
            # per-dof power of a chi^2 with `nd` dofs scatters by sqrt(2/nd); allow 4 of those
            tol_s = 4.0 * v_ref[i] * onp.sqrt(2.0 / nd)
            ok_s = abs(v_now - v_ref[i]) < tol_s
            if not ok_s:
                froz_bad.append((lab, v_now, v_ref[i]))
            print(f"    GATE frozen-shell power {lab}: {v_now:.4f} vs target {v_ref[i]:.4f} "
                  f"(tol {tol_s:.4f}) -> {'PASS' if ok_s else 'FAIL'}", flush=True)
        if froz_bad:
            print(f"    >>> {len(froz_bad)} FROZEN shell(s) far from target. The GLOBAL prior gate\n"
                  f"        above cannot catch this -- shells 1-{n_freeze} are ~1.4% of the dofs --\n"
                  f"        and they are the shells that carry basin identity. Set\n"
                  f"        JS_RESCALE_FROZEN=1 or widen the freeze.", flush=True)

        # ---- GATE 2: shell-1 is bit-identical, so basin identity cannot have moved ---------
        xz2 = onp.asarray(x0)
        # WRAPPED phase difference. `onp.angle` returns `(-pi, pi]`, so two numerically identical
        # complex numbers near `+/-pi` can differ by `2 pi` in raw angle -- this gate reported
        # `max|dphase| = 6.283` (exactly `2 pi`) with `max|dx| = 1.3e-15`, i.e. flagged a
        # bit-identical field as FAIL. `angle(new * conj(old))` is wrapped by construction.
        dph = float(onp.max(onp.abs(onp.angle(xz2[m1] * onp.conj(x1_before) + 1e-300))))
        damp = float(onp.max(onp.abs(xz2[m1] - x1_before)))
        # With `rescale_frozen` the amplitude in shell 1 changes ON PURPOSE, so `max|dx|` is not a
        # failure there -- the claim being gated is that the PHASE is untouched, and
        # `angle(new * conj(old))` is invariant under a positive rescale of `new`, so the phase
        # part of the gate remains exactly as strict.
        amp_ok = True if rescale_frozen else damp < 1e-10
        print(f"    GATE shell-1 frozen: max|dphase| = {dph:.3e} rad, max|dx| = {damp:.3e}"
              f"{' (rescale intended)' if rescale_frozen else ''} -> "
              f"{'PASS' if dph < 1e-12 and amp_ok else 'FAIL'}", flush=True)
        # Reference scale: the prior contributes `~d/2` nats at the typical set and the likelihood
        # contributes its own floor, so quote the field's own two pieces rather than a constant.
        # The previous version added a hardcoded `1.3e5`, which is the RES=64 likelihood floor and
        # is simply wrong at any other resolution -- printed beside a real number, that misleads.
        print(f"  -lnP after displacement = {float(Uj(x0, *c0)):.6e}   "
              f"(prior part ~ d/2 = {RES ** 3 / 2:.3e}; "
              f"-lnP at the TRUE field = {float(Uj(project(s2x(s_true)), *c0)):.6e})", flush=True)
    print(f"  -lnP(start) = {float(Uj(x0, *c0)):.6e}", flush=True)

    print("\n--- field-block Fisher mass ---", flush=True)
    # `build_mass_for_config` wants a LOGLIK-like function (it probes `-Hess`), and the
    # likelihood-like part of this target is `log Z_b`. Since `U = -(lpw + log Z_b + log_prior_c)`,
    # that part is `-U - lpw` (`log_prior_c` is constant in `x` and drops out of the Hessian).
    # Writing `-U + lpw` instead would add the prior curvature TWICE and inflate the field mass.
    if prior_only:
        # The prior contributes exactly unit curvature per real dof in whitened coordinates, so
        # the optimal field mass is 1 and probing for it would just measure zero.
        mass_x = jnp.ones_like(kmag)
        print("  [prior-only] field mass set to 1 analytically (whitened prior curvature)",
              flush=True)
    else:
        mass_x = build_mass_for_config(lambda xx: -U(xx, 0.0, 0.0) - lpw(xx),
                                       project(s2x(s_true)), kmag, k_edges, RES, BOXSIZE)

    # ---- the (c1,c2) mass block, measured as a 2x2 rather than assumed diagonal -------------
    print("\n--- (c1,c2) mass block, measured explicitly ---", flush=True)
    eps_c = float(os.environ.get("JS_EPS_C", "1e-3"))
    # Measure at the SAME reference point as the field block (`s2x(s_true)`), not at the chain's
    # start. Two reasons, the second learned the hard way: a mass matrix should describe the
    # posterior's typical curvature, not wherever this particular chain happens to begin -- and at
    # a typical-set start the nuisance Hessian is INDEFINITE (measured eigenvalues
    # `(-117.4, +284.1)`), which is perfectly fine for HMC's target but fatal if it is fed to a
    # mass matrix. The first version shifted the spectrum to make it positive, which drove the
    # smallest eigenvalue to `~1e-8`, made `Mc_inv ~ 1e8`, and rejected every proposal at every
    # step size down to `3.1e-5` -- all three J4 chains aborted on the pilot.
    x_ref = project(s2x(s_true))
    H_c = onp.zeros((2, 2))
    base = onp.array(c0, dtype=float)
    for i in range(2):
        ep = base.copy(); ep[i] += eps_c
        em = base.copy(); em[i] -= eps_c
        gp = onp.array([float(v) for v in vg_all(x_ref, *ep)[1][1:]])
        gm = onp.array([float(v) for v in vg_all(x_ref, *em)[1][1:]])
        H_c[i] = (gp - gm) / (2 * eps_c)
    H_c = 0.5 * (H_c + H_c.T)
    lam, V = onp.linalg.eigh(H_c)
    print(f"  H_c (at the reference field) eigenvalues {lam}", flush=True)
    off = abs(H_c[0, 1]) / onp.sqrt(abs(H_c[0, 0] * H_c[1, 1]))
    print(f"  off-diagonal correlation |H01|/sqrt(|H00 H11|) = {off:.4f}", flush=True)
    # SoftAbs: the mass matrix takes |eigenvalue|, floored at the PRIOR curvature `1/sigma_c^2`.
    # This is positive-definite by construction for an indefinite Hessian, keeps the conditioning
    # bounded, and cannot be flatter than the prior -- which is the right floor because the
    # posterior in a nuisance direction is never less constrained than its prior.
    floor = 1.0 / sigma_c ** 2
    lam_m = onp.maximum(onp.abs(lam), floor)
    M_c = V @ onp.diag(lam_m) @ V.T
    Mc_inv = V @ onp.diag(1.0 / lam_m) @ V.T
    Lc = V @ onp.diag(onp.sqrt(lam_m))
    print(f"  SoftAbs mass eigenvalues {lam_m}  (floor {floor:g}, condition "
          f"{lam_m.max()/lam_m.min():.3e})", flush=True)
    if (lam < 0).any():
        print(f"  NOTE: the nuisance Hessian is INDEFINITE at the reference field "
              f"({int((lam<0).sum())} negative eigenvalue(s)). That is a statement about the "
              f"target, not an error; SoftAbs handles it.", flush=True)

    # ---- joint HMC -------------------------------------------------------------------------
    def kinetic(px, pc):
        return 0.5 * _ip(px, px / mass_x) + 0.5 * float(pc @ Mc_inv @ pc)

    def draw_p(key):
        k1, k2 = jax.random.split(key)
        z = (jax.random.normal(k1, kmag.shape, dtype=jnp.float64)
             + 1j * jax.random.normal(jax.random.fold_in(k1, 1), kmag.shape, dtype=jnp.float64))
        px = project(z * jnp.sqrt(mass_x))
        pc = onp.array(Lc @ onp.asarray(jax.random.normal(k2, (2,), dtype=jnp.float64)))
        return px, pc

    def grads(x, c):
        _, (gx, g1, g2) = vg_all(x, c[0], c[1])
        return project(jnp.conj(gx)), onp.array([float(g1), float(g2)])

    def leapfrog(x, c, px, pc, eps, L):
        Gx, Gc = grads(x, c)
        px = px - 0.5 * eps * Gx
        pc = pc - 0.5 * eps * Gc
        for i in range(L):
            x = project(x + eps * (px / mass_x))
            c = c + eps * (Mc_inv @ pc)
            Gx, Gc = grads(x, c)
            f = eps if i < L - 1 else 0.5 * eps
            px = px - f * Gx
            pc = pc - f * Gc
        return x, c, px, pc

    def step(x, c, eps, key):
        kp, ku = jax.random.split(key)
        px, pc = draw_p(kp)
        H0 = float(Uj(x, c[0], c[1])) + kinetic(px, pc)
        xn, cn, pxn, pcn = leapfrog(x, c, px, pc, eps, n_leap)
        Hn = float(Uj(xn, cn[0], cn[1])) + kinetic(pxn, pcn)
        if not onp.isfinite(Hn):
            return x, c, False
        ok = float(jax.random.uniform(ku)) < onp.exp(min(0.0, H0 - Hn))
        return (xn, cn, True) if ok else (x, c, False)

    key = jax.random.PRNGKey(23 + noise_seed)
    eps = float(os.environ.get("JS_EPS0", "8e-3"))
    print(f"\n--- pilot (seeded at {eps:.1e}, walks both ways, aborts rather than substituting) ---",
          flush=True)

    # `n=5` is too few to decide a rung: the possible outcomes are {0,.2,.4,.6,.8,1}, so at a TRUE
    # acceptance of 0.35 there is still a ~24% chance of measuring >=3/5 and passing. That is not a
    # hypothetical -- the first J4 launch's TRUTHMAP arm measured 0.40 at one rung, then 1.00 at the
    # NEXT (twice as large) rung, which cannot be true monotonically; the ladder walked through the
    # fluke and chose `eps=0.256`, 8x what the two sibling chains chose from the same seed, and the
    # chain then sat at acceptance 0.04 with `(c1,c2)` frozen for hundreds of iterations. `n=20`
    # puts the binomial sd at ~0.10 instead of ~0.21, and the confirmation re-measure below catches
    # a fluke that survives even that.
    N_PILOT = int(os.environ.get("JS_NPILOT", "20"))

    def rate(e, n=N_PILOT):
        k, xx, cc, a = key, x0, onp.array(c0), 0
        for i in range(n):
            k = jax.random.fold_in(k, i)
            xx, cc, ok = step(xx, cc, e, k)
            a += int(ok)
        return a / n

    FLOOR = 0.5
    best = None
    for _ in range(8):
        r = rate(eps)
        print(f"  eps={eps:9.3e} accept={r:.2f}", flush=True)
        if r >= FLOOR:
            best = eps; eps *= 2.0
        else:
            break
    if best is None:
        eps = float(os.environ.get("JS_EPS0", "8e-3"))
        for _ in range(8):
            eps /= 2.0
            r = rate(eps)
            print(f"  (down) eps={eps:9.3e} accept={r:.2f}", flush=True)
            if r >= FLOOR:
                best = eps; break
    if best is None:
        print("  >>> PILOT FAILED, aborting rather than running at an arbitrary step", flush=True)
        return
    # CONFIRMATION. Re-measure the chosen rung on a fresh key stream. A rung that passed only
    # because of an upward fluctuation fails here, and we step down until one genuinely holds --
    # this is what turns "the ladder happened to walk past a dip" into a caught error.
    print(f"  --- confirming eps={best:.4e} on a fresh key stream ---", flush=True)
    for _ in range(6):
        k2, xx, cc, a = jax.random.fold_in(key, 777), x0, onp.array(c0), 0
        for i in range(N_PILOT):
            k2 = jax.random.fold_in(k2, i)
            xx, cc, ok = step(xx, cc, best, k2)
            a += int(ok)
        rc = a / N_PILOT
        print(f"  confirm eps={best:9.3e} accept={rc:.2f}", flush=True)
        if rc >= FLOOR:
            break
        best /= 2.0
        print(f"    (fluke at the rung above -- stepping down to {best:.3e})", flush=True)
    else:
        print("  >>> CONFIRMATION FAILED, aborting", flush=True)
        return
    eps = best
    print(f"  chosen eps={eps:.4e}", flush=True)

    print(f"\n--- joint chain ({n_samples} samples, burn {burn}) ---", flush=True)
    # STEP-SIZE ADAPTATION DURING BURN-IN, frozen before the kept phase begins.
    #
    # A pilot measures acceptance AT THE START POINT, and for a chain that moves that is
    # structurally the wrong question. These chains begin at a displaced start near
    # `-lnP = 2.66e5` and descend toward the typical set at `~2.61e5`, and the curvature changes on
    # the way down. Measured directly: the pilot-only version chose steps giving `0.57/0.71/0.90`
    # acceptance at the start and had collapsed to `0.03/0.29/0.36` by iteration 480, the worst arm
    # effectively frozen. No amount of care in the pilot fixes that -- and the confirmation
    # re-measure added earlier does not either, since it also probes the start.
    #
    # Adapting during burn and FREEZING at `it == burn` is valid: burn samples are discarded and
    # the kept phase runs at one fixed `eps`, so detailed balance holds for exactly the samples the
    # posterior is computed from. Multiplicative Robbins-Monro on `log eps` toward a target
    # acceptance, on a window so the signal is not single-sample noise, with a gain that decays
    # over burn so `eps` settles instead of oscillating.
    target_acc = float(os.environ.get("JS_TARGET_ACC", "0.7"))
    win = int(os.environ.get("JS_ADAPT_WIN", "20"))
    kappa = float(os.environ.get("JS_ADAPT_KAPPA", "0.5"))
    x, c = x0, onp.array(c0)
    t0, nacc, cs, bs, bsds, u_trace = time.time(), 0, [], [], [], []
    win_acc, eps_frozen, nacc_kept = [], None, 0
    shell_masks = [(kmag >= (0.0 if i == 0 else k_edges[i])) & (kmag < k_edges[i + 1])
                   for i in range(len(k_edges) - 1)]
    shell_masks.append((kmag >= k_edges[-1]) & (kmag < (onp.pi / dx) * onp.sqrt(3) * 1.0001))
    shell_nd = [max(wH[mm].sum(), 1.0) for mm in shell_masks]
    shell_trace = []
    for it in range(n_samples):
        key = jax.random.fold_in(key, 5000 + it)
        x, c, ok = step(x, c, eps, key)
        nacc += int(ok)
        win_acc.append(int(ok))
        if it < burn:
            if len(win_acc) >= win:
                a_recent = sum(win_acc) / len(win_acc)
                g = kappa * (1.0 - 0.5 * it / max(burn, 1))
                eps = float(onp.clip(eps * onp.exp(g * (a_recent - target_acc)), 1e-6, 10.0))
                print(f"  [adapt] it={it:4d} recent acc={a_recent:.2f} -> eps={eps:.4e}",
                      flush=True)
                win_acc = []
        else:
            if eps_frozen is None:
                eps_frozen = eps
                print(f"  [adapt] FROZEN at eps={eps:.4e} for the kept phase "
                      f"(burn acceptance {nacc/max(it,1):.3f})", flush=True)
            nacc_kept += int(ok)
            u_trace.append(float(Uj(x, c[0], c[1])))
            cs.append(c.copy())
            xa = onp.asarray(x)
            shell_trace.append([float((wH[mm] * onp.abs(xa[mm]) ** 2).sum() / nd)
                                for mm, nd in zip(shell_masks, shell_nd)])
            if not prior_only:
                bh, bsd = b_cond(x, c[0], c[1])
                bs.append(onp.asarray(bh))
                bsds.append(onp.asarray(bsd))
        if it % 20 == 0 or it == n_samples - 1:
            print(f"  it={it:4d} -lnP={float(Uj(x, c[0], c[1])):.6e} acc={nacc/(it+1):.2f} "
                  f"c=({c[0]:+.4f},{c[1]:+.4f}) eps={eps:.3e} ({time.time()-t0:.0f}s)", flush=True)
    cs = onp.array(cs)
    shell_trace = onp.array(shell_trace)
    if prior_only:
        # b is unconstrained with no likelihood, so there is nothing to report for it. Save the
        # traces the gate needs and stop before the b/phase sections divide by a singular matrix.
        tag_p = os.environ.get("JS_TAG", "") or "prioronly"
        onp.save(os.path.join(LOGD, f"prior_c_{tag_p}.npy"), cs)
        onp.save(os.path.join(LOGD, f"prior_u_{tag_p}.npy"), onp.array(u_trace))
        onp.save(os.path.join(LOGD, f"prior_shell_{tag_p}.npy"), shell_trace)
        print(f"\n[prior-only] saved {len(cs)} kept samples: prior_{{c,u,shell}}_{tag_p}.npy",
              flush=True)
        print(f"  acceptance (kept phase) = {nacc_kept/max(n_samples-burn,1):.3f}   "
              f"frozen eps = {eps:.4e}", flush=True)
        print("DONE", flush=True)
        return
    bs, bsds = onp.array(bs), onp.array(bsds)
    if eps_frozen is not None:
        eps = eps_frozen
    n_kept_it = max(n_samples - burn, 1)
    print(f"\nacceptance = {nacc/n_samples:.3f} (all iters), "
          f"{nacc_kept/n_kept_it:.3f} (KEPT phase, the one that matters)   kept {len(cs)}   "
          f"frozen eps = {eps:.4e}", flush=True)

    # EQUILIBRATION CHECK. A chain started at a MAP climbs toward the typical set, so `-lnP` rises
    # for a while; quoting a posterior before it plateaus reports a transient. The first run of
    # this script rose monotonically `1.249e5 -> 1.974e5` over 200 samples and never levelled, and
    # its J3 "FAIL" was therefore uninterpretable. Compare the first and last thirds of the kept
    # trace: if the drift exceeds its own scatter, refuse to quote.
    tr = onp.array(u_trace)
    n3 = max(1, len(tr) // 3)
    drift = float(tr[-n3:].mean() - tr[:n3].mean())
    scat = float(tr.std())
    equil = abs(drift) < 2.0 * scat
    print(f"  -lnP trace: first third {tr[:n3].mean():.6e}, last third {tr[-n3:].mean():.6e}, "
          f"drift {drift:+.4e}, scatter {scat:.4e}", flush=True)
    print(f"  EQUILIBRATED: {equil}  (|drift| < 2*scatter)", flush=True)
    if not equil:
        print(f"  >>> NOT EQUILIBRATED -- the posterior below is a TRANSIENT and J3 must not be\n"
              f"      quoted from it. Extend the chain (the climb from a MAP start to the typical\n"
              f"      set is ~d/2 in -lnP, i.e. {RES**3/2:.3e} nats at this resolution).",
              flush=True)

    print(f"\n=== J3: the (c1,c2) posterior ===", flush=True)
    for i, nm in enumerate(("c1", "c2")):
        lo, hi = onp.percentile(cs[:, i], [2.5, 97.5])
        rng_lo, rng_hi = cs[:, i].min(), cs[:, i].max()
        inside = lo <= 0.0 <= hi
        interior = rng_lo < 0.0 < rng_hi
        print(f"  {nm}: mean {cs[:, i].mean():+.5f} sd {cs[:, i].std():.5f}  "
              f"95% [{lo:+.5f},{hi:+.5f}]  sampled range [{rng_lo:+.5f},{rng_hi:+.5f}]", flush=True)
        print(f"      contains 0: {inside}   0 is interior to the sampled range: {interior}",
              flush=True)
    j3 = all(onp.percentile(cs[:, i], 2.5) <= 0.0 <= onp.percentile(cs[:, i], 97.5)
             and cs[:, i].min() < 0.0 < cs[:, i].max() for i in range(2))
    print(f"  >>> J3 {'PASS' if j3 else 'FAIL'}", flush=True)

    # THE MARGINAL sd NEEDS BOTH TERMS. `bs[:,i]` is the CONDITIONAL posterior mean of `b_i` at
    # each field sample, so `bs.std()` is only `Var[E[b|x]]` -- the between-sample scatter. The law
    # of total variance says
    #     Var[b] = Var[E[b|x]] + E[Var[b|x]],
    # and the second term is `bsds`, which this script already computed at every sample and (until
    # this fix) discarded. Quoting `bs.std()` alone UNDERSTATES the error bar, and understates it
    # most for the operators whose conditional posterior is widest relative to how much the field
    # moves them -- which is exactly `b_1`, whose 4.36 sigma was an artefact of this and not a
    # systematic in the forward model.
    print(f"\n=== marginalized b posterior (law of total variance, both terms) ===", flush=True)
    sd_betw = bs.std(axis=0)
    sd_cond = onp.sqrt((bsds ** 2).mean(axis=0))
    sd_tot = onp.sqrt(sd_betw ** 2 + sd_cond ** 2)
    print(f"  {'operator':>10} {'mean':>11} {'sd_betw':>9} {'sd_cond':>9} {'sd_TOT':>9} "
          f"{'true':>8} {'n sig':>7} {'(betw only)':>12}", flush=True)
    ns = onp.abs(bs.mean(axis=0) - b_true) / sd_tot
    ns_betw = onp.abs(bs.mean(axis=0) - b_true) / sd_betw
    for i, nm in enumerate(OPERATOR_NAMES):
        print(f"  {nm:>10} {bs[:, i].mean():+11.5f} {sd_betw[i]:9.5f} {sd_cond[i]:9.5f} "
              f"{sd_tot[i]:9.5f} {b_true[i]:+8.3f} {ns[i]:7.2f} {ns_betw[i]:12.2f}", flush=True)
    print(f"  variance split: between-sample fraction "
          f"{' '.join(f'{v:.2f}' for v in sd_betw**2/sd_tot**2)}", flush=True)
    print(f"\n  compare the PROFILED values at this same start (revised-order item 1):", flush=True)
    print(f"    ladder, (0,0) forced: -3.4 / -2.6 / -43.4 / +9.5 / -102.9 sigma", flush=True)
    print(f"    ladder, c free:       -0.4 / +0.7 / -105 / -1.4 / -113 sigma", flush=True)
    rows = decompose(x2s(x), s_true, kmag, k_edges)
    print(f"\n  final-sample phase: " + " ".join(f"{r[5]:.4f}" for r in rows), flush=True)
    # Tag with the TRUTH seed as well: J5 varies both the truth field and the noise, so a filename
    # keyed on `noise_seed` alone would have 30 realizations overwriting each other.
    tseed = int(os.environ.get("HEFT_TRUTH_SEED", "0"))
    # J4's arms all share one truth seed AND one noise seed -- they differ only in which basin they
    # start from -- so a tag built from the seeds alone makes three concurrent chains race on the
    # same output files, and the surviving copy is whichever finished last. `JS_TAG` distinguishes
    # them. J5's realizations already differ in both seeds, so they need no override.
    tag = os.environ.get("JS_TAG", "") or f"t{tseed}_s{noise_seed}"
    onp.save(os.path.join(LOGD, f"joint_c_{tag}.npy"), cs)
    onp.save(os.path.join(LOGD, f"joint_b_{tag}.npy"), bs)
    onp.save(os.path.join(LOGD, f"joint_bsd_{tag}.npy"), bsds)
    # A machine-readable summary, so the J5 aggregator never has to parse a log. `equilibrated` is
    # carried through deliberately: a realization whose chain did not settle must be visible as
    # such in the coverage table rather than silently averaged into it.
    import json
    with open(os.path.join(LOGD, f"joint_summary_{tag}.json"), "w") as fh:
        json.dump(dict(truth_seed=tseed, noise_seed=noise_seed, n_kept=int(len(cs)),
                       n_samples=int(n_samples), burn=int(burn), eps=float(eps),
                       acceptance=float(nacc / n_samples),
                       acceptance_kept=float(nacc_kept / max(n_samples - burn, 1)), equilibrated=bool(equil),
                       drift=float(drift), scatter=float(scat),
                       operators=list(OPERATOR_NAMES),
                       b_mean=[float(v) for v in bs.mean(axis=0)],
                       sd_betw=[float(v) for v in sd_betw],
                       sd_cond=[float(v) for v in sd_cond],
                       sd_tot=[float(v) for v in sd_tot],
                       b_true=[float(v) for v in b_true],
                       c_mean=[float(v) for v in cs.mean(axis=0)],
                       c_sd=[float(v) for v in cs.std(axis=0)],
                       j3=bool(j3)), fh, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
