"""Task (user's motivating question about a RAMSES-style staggered/face-centered force vector
field g, as opposed to the already-ruled-OUT co-located g=gradient(phi) reformulation -- see
RESULTS.md's new "Staggered (MAC-grid) vector-field force" session for the full account).

Step 1 of that task: derive the staggered forward/backward difference operators explicitly and
verify their adjoint relationship NUMERICALLY on a small dense Gate-A-sized grid (n<=16), exactly
the same discipline `operators.assemble_dense` uses for the Laplacian and
`higher_order_mass_assignment.py` used for PCS's own transpose flag. Do NOT assume symmetry.

Convention (MAC/Yee grid, 1D first, then checked in 3D via separability):
  D_fwd(phi)[i] = (phi[i+1] - phi[i]) / dx      -- lives at the face between cell i and i+1
  D_bwd(phi)[i] = (phi[i]   - phi[i-1]) / dx    -- lives at the face between cell i-1 and i
Both formulas use the SAME array-index convention as the source field (periodic wrap).

By hand (integration by parts / periodic telescoping, confirmed here numerically): D_fwd and
D_bwd represent the SAME physical set of faces under a one-index relabeling (D_bwd(phi)[i] =
D_fwd(phi)[i-1]), so they are NOT literally equal, and D_fwd is NOT symmetric or antisymmetric on
its own. Its true transpose is `-D_bwd`, not `D_fwd` itself and not `+D_bwd` -- this is exactly
the "eleventh session" lesson (RESULTS.md) applied here: a staggered forward-difference operator's
own adjoint needs an EXPLICIT construction (sign flip AND the backward-difference form), a naive
reuse of the forward formula (assuming self-adjointness, `D_fwd^T ?= D_fwd`) is wrong, and even
reusing the backward-difference FORMULA without the sign flip (`D_fwd^T ?= +D_bwd`) is ALSO wrong.
"""
import numpy as onp

__all__ = ["dense_D_fwd", "dense_D_bwd", "dense_apply_laplacian_1d"]


def dense_D_fwd(n, dx):
    """Dense (n, n) circulant matrix for D_fwd (cell-centered input -> face-centered output,
    face i between cell i and i+1)."""
    D = onp.zeros((n, n), dtype=onp.float64)
    for i in range(n):
        D[i, i] += -1.0 / dx
        D[i, (i + 1) % n] += 1.0 / dx
    return D


def dense_D_bwd(n, dx):
    """Dense (n, n) circulant matrix for D_bwd (face-centered/cell-centered input -> output
    registered at cell i, using faces i-1 and i)."""
    D = onp.zeros((n, n), dtype=onp.float64)
    for i in range(n):
        D[i, i] += 1.0 / dx
        D[i, (i - 1) % n] += -1.0 / dx
    return D


def dense_apply_laplacian_1d(n, dx):
    """Dense (n, n) standard 3-point periodic second-difference Laplacian, for comparison."""
    L = onp.zeros((n, n), dtype=onp.float64)
    for i in range(n):
        L[i, i] += -2.0 / dx ** 2
        L[i, (i + 1) % n] += 1.0 / dx ** 2
        L[i, (i - 1) % n] += 1.0 / dx ** 2
    return L


def main():
    n, dx = 8, 1.7
    D_fwd = dense_D_fwd(n, dx)
    D_bwd = dense_D_bwd(n, dx)
    L = dense_apply_laplacian_1d(n, dx)

    print(f"n={n}, dx={dx}")
    print("\nD_fwd:\n", D_fwd)
    print("\nD_bwd:\n", D_bwd)

    # (a) Is D_fwd symmetric or antisymmetric on its own? (it should be NEITHER)
    sym_err = onp.abs(D_fwd - D_fwd.T).max()
    antisym_err = onp.abs(D_fwd + D_fwd.T).max()
    print(f"\n|D_fwd - D_fwd^T|_max = {sym_err:.6e}  (nonzero => not symmetric)")
    print(f"|D_fwd + D_fwd^T|_max = {antisym_err:.6e}  (nonzero => not antisymmetric)")

    # (b) The WRONG naive guesses, quantified (this is the likely eleventh-session bug class):
    wrong_self_adjoint = onp.abs(D_fwd.T - D_fwd).max()
    wrong_plain_bwd = onp.abs(D_fwd.T - D_bwd).max()
    print(f"\n[wrong guess 1] |D_fwd^T - D_fwd|_max      = {wrong_self_adjoint:.6e}  (naive self-adjoint reuse)")
    print(f"[wrong guess 2] |D_fwd^T - (+D_bwd)|_max    = {wrong_plain_bwd:.6e}  (backward formula, no sign flip)")

    # (c) The CORRECT relationship: D_fwd^T = -D_bwd (derive by hand, verify to machine precision)
    correct_err = onp.abs(D_fwd.T - (-D_bwd)).max()
    print(f"[CORRECT]       |D_fwd^T - (-D_bwd)|_max    = {correct_err:.3e}  (should be ~0)")
    assert correct_err < 1e-12, "D_fwd^T should equal exactly -D_bwd"

    # (d) Composition check: does D_bwd(D_fwd(.)) (cell->face->cell) reduce EXACTLY to the
    # standard second-difference Laplacian, and does D_fwd(D_bwd(.)) (face->cell->face, i.e. the
    # natural self-map for a face-registered field g's own recursion) have the SAME stencil
    # coefficients (just applied to an array with a different physical registration)?
    comp_cell = D_bwd @ D_fwd
    comp_face = D_fwd @ D_bwd
    err_cell_vs_L = onp.abs(comp_cell - L).max()
    err_face_vs_L = onp.abs(comp_face - L).max()
    print(f"\n|D_bwd@D_fwd - L|_max (cell->face->cell vs standard Laplacian) = {err_cell_vs_L:.3e}")
    print(f"|D_fwd@D_bwd - L|_max (face->cell->face vs standard Laplacian) = {err_face_vs_L:.3e}")
    assert err_cell_vs_L < 1e-12
    assert err_face_vs_L < 1e-12
    print("\n==> Both compositions equal the SAME matrix L exactly (n=8 dense check). This "
          "confirms: L'(g) := D_fwd(D_bwd(g)) (the natural self-map for a face-registered field) "
          "is ALGEBRAICALLY IDENTICAL, coefficient-for-coefficient, to `operators.apply_laplacian` "
          "-- no new stencil is needed, only the SAME jnp.roll-based stencil applied to the "
          "face-registered array. Its Fourier eigenvalue is lambda_disc(k,dx), unchanged by the "
          "half-cell physical offset (a circulant matrix's spectrum doesn't know where its own "
          "array's 'origin' physically sits).")

    # (e) Sanity: L itself is symmetric (needed later for the momentum-conservation argument)
    print(f"\n|L - L^T|_max = {onp.abs(L - L.T).max():.3e}  (should be ~0, L symmetric)")
    # (f) D_fwd @ L^{-1} (restricted to the range orthogonal to the constant null mode) -- is this
    # antisymmetric, the way D1 @ L^{-1} is in the co-located case (CLAUDE.md's "naive co-located
    # idea" argument: symmetric-circulant times antisymmetric-circulant, in either order since
    # circulants commute, is always antisymmetric)? D_fwd itself is NOT antisymmetric (per (a)),
    # so this is expected to FAIL -- check explicitly rather than assume.
    # Use pseudo-inverse since L has a 1D null space (constant mode).
    Linv = onp.linalg.pinv(L)
    A = D_fwd @ Linv
    antisym_check = onp.abs(A + A.T).max()
    rel_scale = onp.abs(A).max()
    print(f"\n|D_fwd @ L^+ + (D_fwd @ L^+)^T|_max = {antisym_check:.3e}  (scale ~{rel_scale:.3e})")
    print("(nonzero relative to scale => D_fwd@L^-1 is NOT antisymmetric on its own, unlike "
          "D1@L^-1 in the co-located case -- this is the ALGEBRAIC reason a naive "
          "gather-at-unshifted-position force built this way would NOT conserve momentum exactly; "
          "see staggered_field_solver.py / staggered_momentum_check.py for the numerical test of "
          "the ACTUAL construction used (which gathers at a correctly shifted position instead).")


if __name__ == "__main__":
    main()
