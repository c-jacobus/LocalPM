"""SMOOTHED_LPT_MESH.md Phase 1 -- variable-coefficient Poisson solve, periodic box. Build ONLY
the solve (no dynamics, no chunking, no particles moving), per the design brief's own scoping.

Scoped down from the brief's full ambition given the time budget (stated honestly in
LPT_MESH_RESULTS.md, not hidden): `J_s*K^ab` coefficients are evaluated CELL-CENTERED, not
face-centered -- the design brief explicitly names "evaluated at cell centres instead of faces"
as the standard way M1 (symmetry) fails, so this is a real gate, not a formality; if it fails,
that is the informative result, not a bug to silently patch around.

`K^ab = (F^-1)^a_i (F^-1)^b_i` (the mesh metric's inverse, symmetric by construction: K=G^-1 where
G=F^T F is the usual pullback metric... actually (F^-1)(F^-1)^T is manifestly symmetric regardless
of F's own symmetry, since (AB^T)^T = B A^T with A=B=F^-1 here). Operator (flux form, 2nd-order
central differences twice, standard anisotropic-diffusion stencil with cross terms):

    L[phi] = sum_a d_a( Js*K^ab d_b[phi] )
           = sum_a d_a-central( Js*K^aa * d_a-central[phi] )        [diagonal, per-axis]
           + sum_{a!=b} d_a-central( Js*K^ab * d_b-central[phi] )   [cross terms]

Both derivatives 2nd-order central (matching `operators.gradient`'s own convention exactly), so
at `Js=1, K=I` this reduces EXACTLY to `sum_a d_a-central(d_a-central(phi))` -- NOT quite
`operators.apply_laplacian` (which uses the standard 3-point-per-axis `(f[i+1]-2f[i]+f[i-1])/dx^2`
stencil, i.e. ONE central second difference, not two APPLICATIONS of the first-difference
operator) -- these are mathematically different discretizations of d^2/dx^2 in general (though
same order of accuracy) and M3 must be checked NUMERICALLY, not assumed equal, per this project's
own standing rule.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.operators import apply_laplacian


def grad_c(field, dx, axis):
    """2nd-order central difference, periodic -- identical convention to `operators.gradient`."""
    return (jnp.roll(field, -1, axis=axis) - jnp.roll(field, 1, axis=axis)) / (2.0 * dx)


def build_Js_K(Psi_s, dx):
    """Psi_s: (res,res,res,3) smoothed mesh displacement (already scaled by D_ref/E_ref).
    Returns Js (res,res,res) and K (res,res,res,3,3), both cell-centered."""
    res = Psi_s.shape[0]
    F = [[(1.0 if i == a else 0.0) + grad_c(Psi_s[..., i], dx, a) for a in range(3)]
        for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F

    Js = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
         + F02 * (F10 * F21 - F11 * F20))
    Js_safe = jnp.where(Js != 0, Js, 1.0)

    # F^-1 via the adjugate/det (Cramer's rule), then K = Finv @ Finv^T.
    adjT = [  # transpose-of-cofactor = adjugate; Finv = adj/det
        [F11 * F22 - F12 * F21, -(F01 * F22 - F02 * F21), F01 * F12 - F02 * F11],
        [-(F10 * F22 - F12 * F20), F00 * F22 - F02 * F20, -(F00 * F12 - F02 * F10)],
        [F10 * F21 - F11 * F20, -(F00 * F21 - F01 * F20), F00 * F11 - F01 * F10],
    ]
    Finv = [[adjT[i][a] / Js_safe for a in range(3)] for i in range(3)]  # Finv[row][col]
    # K^ab = sum_i Finv[a][i] * Finv[b][i]  (Finv @ Finv^T, indices a,b are the ROW index of Finv)
    K = [[sum(Finv[a][i] * Finv[b][i] for i in range(3)) for b in range(3)] for a in range(3)]
    K_arr = jnp.stack([jnp.stack([K[a][b] for b in range(3)], axis=-1) for a in range(3)], axis=-2)
    return Js, K_arr


def apply_operator(phi, Js, K, dx):
    """L[phi] = sum_a d_a( Js*K^ab d_b[phi] ).

    DIAGONAL terms (a=b): proper face-centered flux form -- `D=Js*K^aa` averaged onto the TWO
    faces bounding cell i along axis a, giving `[D(i+1/2)(phi[i+1]-phi[i]) -
    D(i-1/2)(phi[i]-phi[i-1])]/dx^2`. This is the fix for a real bug caught by the M3 gate: an
    earlier version applied the central-difference operator TWICE (`d_a(d_a(phi))` via `grad_c`
    composed with itself), which is a WIDER, checkerboard-decoupling stencil
    (`[phi[i+2]-2phi[i]+phi[i-2]]/(4dx^2)`, NOT `[phi[i+1]-2phi[i]+phi[i-1]]/dx^2`) -- measured
    directly, `M3 rel_diff=0.80` (nowhere near a discretization-order-only difference). The
    face-centered form here reduces EXACTLY to the compact 3-point stencil at `D=1` (verified by
    `m3_flat_mesh_check`, see LPT_MESH_RESULTS.md).

    OFF-DIAGONAL terms (a!=b): no analogous "single perpendicular flux" concept exists for a
    cross-derivative, so these use the standard cell-centered central-difference-of-central-
    difference form (a conventional anisotropic-diffusion cross-term discretization) -- this
    does NOT affect M3 (off-diagonal K vanishes identically at the flat-mesh limit, K=I).
    """
    dphi = [grad_c(phi, dx, b) for b in range(3)]
    out = jnp.zeros_like(phi)
    for a in range(3):
        D_aa = Js * K[..., a, a]
        face_plus = 0.5 * (jnp.roll(D_aa, -1, axis=a) + D_aa)
        face_minus = 0.5 * (D_aa + jnp.roll(D_aa, 1, axis=a))
        diag_term = (face_plus * (jnp.roll(phi, -1, axis=a) - phi)
                    - face_minus * (phi - jnp.roll(phi, 1, axis=a))) / dx ** 2
        cross_flux = sum(Js * K[..., a, b] * dphi[b] for b in range(3) if b != a)
        cross_term = grad_c(cross_flux, dx, a) if isinstance(cross_flux, jnp.ndarray) else 0.0
        out = out + diag_term + cross_term
    return out


def m3_flat_mesh_check(res, dx, seed=0):
    """M3: at Psi_s=0 (Js=1, K=I identically), does apply_operator reduce to apply_laplacian?
    NOT assumed -- these are different discretizations of d^2/dx^2 (double-central-difference vs
    the standard 3-point stencil) so this is a real, informative numerical check, not a formality."""
    key = jax.random.PRNGKey(seed)
    phi = jax.random.normal(key, (res, res, res), dtype=jnp.float64)
    Js = jnp.ones((res, res, res), dtype=jnp.float64)
    K = jnp.zeros((res, res, res, 3, 3), dtype=jnp.float64)
    for i in range(3):
        K = K.at[..., i, i].set(1.0)
    lhs = apply_operator(phi, Js, K, dx)
    rhs = apply_laplacian(phi, dx)
    rel_diff = float(jnp.max(jnp.abs(lhs - rhs)) / jnp.max(jnp.abs(rhs)))
    return rel_diff, onp.asarray(lhs), onp.asarray(rhs)


def m1_symmetry_check(res, Js, K, dx):
    """Dense-assemble the operator at a SMALL res (e.g. 16) and check ||A-A^T||_inf and the sign
    of its eigenvalues (should be negative-semidefinite, the K-analogue of Gate A)."""
    n = res ** 3
    A = onp.zeros((n, n), dtype=onp.float64)
    e = onp.zeros((res, res, res), dtype=onp.float64)
    for idx in range(n):
        e[:] = 0.0
        i, j, k = onp.unravel_index(idx, (res, res, res))
        e[i, j, k] = 1.0
        col = onp.asarray(apply_operator(jnp.asarray(e), Js, K, dx))
        A[:, idx] = col.ravel()
    asym = float(onp.max(onp.abs(A - A.T)))
    eigvals = onp.linalg.eigvalsh(0.5 * (A + A.T))
    return asym, float(eigvals.max()), float(eigvals.min())


def solve_cg(Js, K, dx, source, tol=1e-10, maxiter=2000):
    """Matrix-free CG for L[phi]=source (L is negative-(semi)definite by construction if M1
    passes -- solve for -L[phi]=-source, a positive-(semi)definite system, the standard trick)."""
    def matvec(phi_flat):
        phi = phi_flat.reshape(source.shape)
        return (-apply_operator(phi, Js, K, dx)).ravel()

    from jax.scipy.sparse.linalg import cg
    phi0 = jnp.zeros(source.size, dtype=jnp.float64)
    phi_flat, info = cg(matvec, (-source).ravel(), x0=phi0, tol=tol, maxiter=maxiter)
    return phi_flat.reshape(source.shape), info
