"""Where does F(k) = 1 fall at REAL DESI tracer noise, rather than at a `noise_frac` placeholder?

This track's central result is that phase retention tracks the likelihood Fisher per real degree of
freedom: `F >> 1` retains phase, `F ~ 1` legitimately shrinks toward the prior mean (RES=128 top
shell `F=63 -> <a>=0.751, r=0.913`; RES=64 top shell `F~1.01 -> <a>=0.295, r=0.577`). Since the
whitened prior contributes exactly unit curvature per real dof, `F(k) = 1` is the crossing where the
likelihood stops dominating the prior -- the phase-recoverability ceiling. Every number in this
track so far was measured at `noise_var = noise_frac * Var(d_target)`, a placeholder with no
tracer attached, so the ceiling has never been placed at a real survey's noise level.

Shot noise, done properly rather than by analogy: for a Poisson tracer of mean density `n_bar`
sampled on a grid of spacing `dx`, the expected count per cell is `N_bar = n_bar*dx^3` and the
density contrast `delta = (N - N_bar)/N_bar` has per-voxel variance

        Var(delta) = 1/N_bar = 1/(n_bar * dx^3)          [dimensionless, per voxel]

which is the real-space diagonal the likelihood actually wants -- equivalently a shot-noise POWER
`P_shot = 1/n_bar` in `(Mpc/h)^3`, related by the same `dx^3` factor that bit this project once
before in the Wiener-filter port (`P/dx^3` vs `P`, a `res^3` units error caught by cross-checking
against ATLAS's PCG). `P_err(k)` (the model's own error power) is added on top when supplied.

Two things are measured, not assumed:
  1. `F(k)` is probed DIRECTLY at each noise level with the same Rademacher/Hutchinson estimator
     used everywhere else in this track, and separately PREDICTED by rescaling a reference level's
     own `F` by the noise ratio (exact at zero residual, where only the Gauss-Newton term survives).
     Agreement between the two is a real check on the "F ∝ 1/noise_var" claim this whole reading
     rests on -- it has never actually been tested across a noise range this wide.
  2. `kappa = max(1+F)/min(1+F)`, the conditioning the optimizer has to fight. If real noise is far
     LOOSER than the placeholder, much of this track's conditioning battle was self-inflicted.
"""
import sys

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_diff_forward import RES, BOXSIZE, build_q_grid, make_forward, make_loglik
from hyppm.inference.heft_prior import build_whitening_heft
from hyppm.inference.heft_p3_1_map import TRUE_BIAS

# n_bar in (h/Mpc)^3. DESI-like targets, plus the loosest/tightest brackets for context.
NBAR_CASES = [
    ("DESI BGS-like",  1.0e-2),
    ("DESI ELG-like",  1.0e-3),
    ("DESI LRG-like",  3.0e-4),
    ("DESI QSO-like",  2.0e-5),
]


def measure_shell_fisher(loglik_x, x_true, kmag_np, k_edges, eps_fd=1e-2, seed=42):
    """Shell-wise `F(k)`: `-v^T Hess(loglik) v` for a Rademacher probe `v` confined to the shell and
    normalized to `|v|=1`, via central FD on the gradient. Same estimator as `build_mass_for_config`
    (deliberately -- so these numbers are directly comparable to every other F in this track), but
    returning the per-shell values instead of a grid-shaped mass."""
    prng = onp.random.default_rng(seed)
    grad_ll = jax.grad(loglik_x)
    out = []
    for i in range(len(k_edges) - 1):
        lo, hi = k_edges[i], k_edges[i + 1]
        mask = (kmag_np >= lo) & (kmag_np < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        v_np = onp.zeros(kmag_np.shape)
        v_np[mask] = prng.choice([-1.0, 1.0], size=n) / onp.sqrt(n)
        v = jnp.asarray(v_np, dtype=jnp.float64)
        gp = grad_ll(x_true + eps_fd * v)
        gm = grad_ll(x_true - eps_fd * v)
        F = -float(jnp.sum(v * jnp.real(gp - gm))) / (2 * eps_fd)
        out.append((lo, hi, n, max(F, 0.0)))
    return out


def main():
    noise_frac_ref = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-1
    p_err = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0   # (Mpc/h)^3, model error power

    dx = BOXSIZE / RES
    print(f"=== F(k)=1 at real tracer noise: RES={RES}, BOXSIZE={BOXSIZE} (dx={dx:.4f}, "
          f"dx^3={dx**3:.4f}) ===", flush=True)
    cosmo = hc.build_cosmo()
    q_grid = build_q_grid(RES, BOXSIZE)
    forward = make_forward(cosmo, q_grid, hc.A_INI, hc.A_END, TRUE_BIAS)
    s2x, x2s, lpw, draw = build_whitening_heft(RES, BOXSIZE, hc.QUIJOTE_COSMO_KWARGS)
    s_true = draw(onp.random.default_rng(0))
    d_target = jax.lax.stop_gradient(forward(s_true))
    var_d = float(jnp.var(d_target))
    x_true = s2x(s_true)

    kv = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                          relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*kv)))
    k_f, k_nyq = 2 * onp.pi / BOXSIZE, onp.pi / dx
    k_edges = onp.geomspace(k_f, k_nyq * 1.001, 6)

    nv_ref = var_d * noise_frac_ref + 1e-12
    print(f"\nVar(d_target) = {var_d:.6e}", flush=True)
    print(f"reference placeholder noise_var = {noise_frac_ref:.1e} * Var(d) = {nv_ref:.6e}",
          flush=True)
    print(f"\n{'tracer':>18} {'n_bar':>10} {'N_per_cell':>11} {'noise_var':>12} "
          f"{'vs placeholder':>15}", flush=True)
    cases = [("placeholder", None, nv_ref)]
    for nm, nb in NBAR_CASES:
        nv = 1.0 / (nb * dx ** 3) + p_err / dx ** 3
        cases.append((nm, nb, nv))
    for nm, nb, nv in cases:
        npc = f"{nb*dx**3:11.4e}" if nb else f"{'--':>11}"
        print(f"{nm:>18} {(f'{nb:.1e}' if nb else '--'):>10} {npc} {nv:12.4e} "
              f"{nv/nv_ref:15.4e}", flush=True)

    print(f"\n--- probing F(k) directly at each noise level ---", flush=True)
    tables = {}
    for nm, nb, nv in cases:
        ll = make_loglik(forward, d_target, nv)
        rows = measure_shell_fisher(lambda x: ll(x2s(x)), x_true, kmag, k_edges)
        tables[nm] = rows
        print(f"  {nm} done", flush=True)

    ref = tables["placeholder"]
    print(f"\n{'shell k range':>22} {'modes':>8} " +
          " ".join(f"{nm[:11]:>12}" for nm, _, _ in cases), flush=True)
    for i in range(len(ref)):
        lo, hi, n, _ = ref[i]
        line = f"  [{lo:8.4f},{hi:8.4f}) {n:8d} "
        line += " ".join(f"{tables[nm][i][3]:12.4e}" for nm, _, _ in cases)
        print(line, flush=True)

    print(f"\n--- is F proportional to 1/noise_var? (measured vs rescaled from the placeholder) ---",
          flush=True)
    print(f"{'shell':>22} " + " ".join(f"{nm[:11]:>12}" for nm, _, _ in cases[1:]), flush=True)
    for i in range(len(ref)):
        lo, hi, n, F0 = ref[i]
        line = f"  [{lo:8.4f},{hi:8.4f}) "
        for nm, nb, nv in cases[1:]:
            pred = F0 * nv_ref / nv
            meas = tables[nm][i][3]
            line += f"{(meas/pred if pred > 0 else float('nan')):12.4f}"
        print(line + "   (ratio measured/predicted; 1.0 = exact)", flush=True)

    print(f"\n--- where does F(k) = 1 fall? (the phase-recoverability ceiling) ---", flush=True)
    for nm, nb, nv in cases:
        rows = tables[nm]
        kc = [onp.sqrt(r[0] * r[1]) for r in rows]
        Fv = [r[3] for r in rows]
        kx = None
        for i in range(len(Fv) - 1):
            if Fv[i] >= 1.0 > Fv[i + 1] and Fv[i] > 0 and Fv[i + 1] > 0:
                lf = onp.log(Fv[i + 1] / Fv[i]) / onp.log(kc[i + 1] / kc[i])
                kx = kc[i] * (1.0 / Fv[i]) ** (1.0 / lf) if lf != 0 else kc[i]
                break
        mass = [1.0 + f for f in Fv]
        kappa = max(mass) / min(mass)
        if Fv[0] < 1.0:
            where = "F<1 in EVERY shell (prior dominates throughout)"
        elif kx is None:
            where = f"F>1 in every shell (>= {kc[-1]:.4f})"
        else:
            where = f"k_cross = {kx:.4f} h/Mpc  ({kx/k_nyq:.3f} k_Nyq)"
        print(f"  {nm:>18}  {where:<48}  kappa(1+F) = {kappa:.4e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
