"""MOVING_MESH_IMPLEMENTATION.md §3.1/§3.3, gates MM1-MM2 -- the mesh triad `A = I + Hess(psi)`
built directly from the deformation POTENTIAL `psi` (a scalar field), via the paper's own stencils
(H-17 diagonal, H-18 cross), NOT by reusing `lpt_mesh_operator.build_Js_K`'s own `grad_c` composed
with itself on a general vector field `Psi_s` -- that would silently reproduce the exact "double-
central-difference is a different, wider stencil than the standard compact one" bug M3 already
caught once on the retired branch (`lpt_mesh_operator.py`'s own docstring). Here `Psi_s` does not
exist; the mesh map is `x(xi)=xi+grad(psi(xi))`, so the correct Hessian must be built with the
COMPACT stencils directly on `psi`, not by differentiating a separately-stored displacement field.

`apply_operator` (the flux-form curvilinear operator, `hyppm`-external, `lpt_mesh_operator.py`) is
reused UNCHANGED -- it only depends on the pointwise `(Js, K)` fields, not on how they were built,
exactly per the brief's own "you already have this and M1 passes at machine precision -- reuse it."
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.operators import apply_laplacian
from lpt_mesh_operator import apply_operator


def _d2_diag(psi, dx, axis):
    """H-17: standard compact second difference, (psi[+a]-2psi+psi[-a])/dx^2."""
    return (jnp.roll(psi, -1, axis=axis) - 2.0 * psi + jnp.roll(psi, 1, axis=axis)) / dx ** 2


def _d2_cross(psi, dx, axis_a, axis_b):
    """H-18: four-point cross stencil, (psi_{+a+b}-psi_{+a-b}-psi_{-a+b}+psi_{-a-b})/(4dx^2)."""
    pp = jnp.roll(jnp.roll(psi, -1, axis=axis_a), -1, axis=axis_b)
    pm = jnp.roll(jnp.roll(psi, -1, axis=axis_a), 1, axis=axis_b)
    mp = jnp.roll(jnp.roll(psi, 1, axis=axis_a), -1, axis=axis_b)
    mm = jnp.roll(jnp.roll(psi, 1, axis=axis_a), 1, axis=axis_b)
    return (pp - pm - mp + mm) / (4.0 * dx ** 2)


def build_triad(psi, dx):
    """psi: (res,res,res) scalar deformation potential.
    Returns A (res,res,res,3,3) -- the SYMMETRIC Hessian-plus-identity triad, `I + Hess(psi)`."""
    res = psi.shape[0]
    H = [[None] * 3 for _ in range(3)]
    for a in range(3):
        H[a][a] = _d2_diag(psi, dx, a)
    for a in range(3):
        for b in range(a + 1, 3):
            c = _d2_cross(psi, dx, a, b)
            H[a][b] = c
            H[b][a] = c
    A = jnp.stack([jnp.stack([H[a][b] + (1.0 if a == b else 0.0) for b in range(3)], axis=-1)
                  for a in range(3)], axis=-2)
    return A


def triad_to_Js_K(A):
    """Js=det(A) (Cramer's rule, elementwise -- avoids the cuSolver batched-linalg failure this
    project has already hit twice on (res,res,res,3,3)-shaped arrays), K = A^-1 A^-T = g^-1."""
    A00, A01, A02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    A10, A11, A12 = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    A20, A21, A22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]

    Js = (A00 * (A11 * A22 - A12 * A21) - A01 * (A10 * A22 - A12 * A20)
         + A02 * (A10 * A21 - A11 * A20))
    Js_safe = jnp.where(Js != 0, Js, 1.0)

    adjT = [
        [A11 * A22 - A12 * A21, -(A01 * A22 - A02 * A21), A01 * A12 - A02 * A11],
        [-(A10 * A22 - A12 * A20), A00 * A22 - A02 * A20, -(A00 * A12 - A02 * A10)],
        [A10 * A21 - A11 * A20, -(A00 * A21 - A01 * A20), A00 * A11 - A01 * A10],
    ]
    Ainv = [[adjT[i][a] / Js_safe for a in range(3)] for i in range(3)]
    K = [[sum(Ainv[a][i] * Ainv[b][i] for i in range(3)) for b in range(3)] for a in range(3)]
    K_arr = jnp.stack([jnp.stack([K[a][b] for b in range(3)], axis=-1) for a in range(3)], axis=-2)
    return Js, K_arr


def gershgorin_lambda_min_lb(A):
    """(H-41): lambda_min_lb = min_alpha( A_aa - sum_{b!=a} |A_ab| ) -- cheap one-sided guarantee,
    replacing the jnp.linalg.eigh cuSolver failure with a per-cell closed-form bound."""
    diag = jnp.stack([A[..., a, a] for a in range(3)], axis=-1)
    offdiag_abs_sum = jnp.stack(
        [sum(jnp.abs(A[..., a, b]) for b in range(3) if b != a) for a in range(3)], axis=-1)
    return jnp.min(diag - offdiag_abs_sum, axis=-1)


def gershgorin_lambda_max_ub(A):
    """Companion upper bound (same Gershgorin disc, other side): lambda_max_ub = max_alpha(A_aa +
    sum_{b!=a}|A_ab|). Not in the paper's own eq (C1) (which only gives the one-sided lambda_min
    bound it needs), but the natural analogue -- used here (session-specific engineering fix, per
    user critique) to let the source-side limiter (C2/C3) ALSO guard against anisotropy, not just
    compression, so the state C5 receives is admissible by construction rather than relying on C5
    alone to catch an already-violating triad."""
    diag = jnp.stack([A[..., a, a] for a in range(3)], axis=-1)
    offdiag_abs_sum = jnp.stack(
        [sum(jnp.abs(A[..., a, b]) for b in range(3) if b != a) for a in range(3)], axis=-1)
    return jnp.max(diag + offdiag_abs_sum, axis=-1)


def mm1_undeformed_limit(res, dx, seed=0):
    """MM1: psi=0 -> A=I, Js=1, K=I identically -> apply_operator(phi,Js,K,dx) must equal
    apply_laplacian(phi,dx) to 1e-16 (bit-exact, not just small)."""
    key = jax.random.PRNGKey(seed)
    phi = jax.random.normal(key, (res, res, res), dtype=jnp.float64)
    psi = jnp.zeros((res, res, res), dtype=jnp.float64)

    A = build_triad(psi, dx)
    Js, K = triad_to_Js_K(A)

    max_A_dev = float(jnp.max(jnp.abs(A - jnp.eye(3))))
    max_Js_dev = float(jnp.max(jnp.abs(Js - 1.0)))
    max_K_dev = float(jnp.max(jnp.abs(K - jnp.eye(3))))

    lhs = apply_operator(phi, Js, K, dx)
    rhs = apply_laplacian(phi, dx)
    max_abs_diff = float(jnp.max(jnp.abs(lhs - rhs)))
    rel_diff = max_abs_diff / float(jnp.max(jnp.abs(rhs)))
    return dict(max_A_dev=max_A_dev, max_Js_dev=max_Js_dev, max_K_dev=max_K_dev,
               max_abs_diff=max_abs_diff, rel_diff=rel_diff)


def mm2_operator_symmetry(res, psi, dx):
    """MM2: dense-assemble apply_operator at a small res, check ||A_op - A_op^T||_inf < 1e-14 and
    negative-(semi)definiteness (the K-analogue of Gate A/M1 on the branch log)."""
    A = build_triad(psi, dx)
    Js, K = triad_to_Js_K(A)
    n = res ** 3
    Aop = onp.zeros((n, n), dtype=onp.float64)
    e = onp.zeros((res, res, res), dtype=onp.float64)
    for idx in range(n):
        e[:] = 0.0
        i, j, k = onp.unravel_index(idx, (res, res, res))
        e[i, j, k] = 1.0
        col = onp.asarray(apply_operator(jnp.asarray(e), Js, K, dx))
        Aop[:, idx] = col.ravel()
    asym = float(onp.max(onp.abs(Aop - Aop.T)))
    eigvals = onp.linalg.eigvalsh(0.5 * (Aop + Aop.T))
    cond = float(eigvals.max() / eigvals.min()) if eigvals.min() != 0 else float("inf")
    lam_min_lb = float(jnp.min(gershgorin_lambda_min_lb(A)))
    return dict(asym=asym, eig_max=float(eigvals.max()), eig_min=float(eigvals.min()),
               cond=cond, gershgorin_lambda_min_lb=lam_min_lb)


def main():
    print("=== MM1: undeformed limit (psi=0), res=32 ===", flush=True)
    r1 = mm1_undeformed_limit(res=32, dx=1.0)
    for k, v in r1.items():
        print(f"  {k} = {v:.3e}", flush=True)
    status = "PASS" if r1["rel_diff"] < 1e-14 else "FAIL"
    print(f"  --> {status} (rel_diff < 1e-14 required)", flush=True)

    print("\n=== MM2: operator symmetry, small deformed psi, res=16 ===", flush=True)
    key = jax.random.PRNGKey(1)
    idx = onp.arange(16)
    xx, yy, zz = onp.meshgrid(idx, idx, idx, indexing="ij")
    dx = 1.0
    psi_smooth = 0.05 * (jnp.sin(2 * onp.pi * xx / 16) * jnp.cos(2 * onp.pi * yy / 16)
                        + jnp.sin(2 * onp.pi * zz / 16))
    r2 = mm2_operator_symmetry(res=16, psi=jnp.asarray(psi_smooth), dx=dx)
    for k, v in r2.items():
        print(f"  {k} = {v:.6e}", flush=True)
    status2 = "PASS" if (r2["asym"] < 1e-14 and r2["eig_max"] <= 1e-12) else "FAIL"
    print(f"  --> {status2} (||A-A^T||_inf<1e-14, negative-semidefinite required)", flush=True)
    return r1, r2


if __name__ == "__main__":
    main()
