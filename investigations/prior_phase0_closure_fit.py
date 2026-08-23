"""LOCAL_PRIOR_PHASE0_CLOSURE.md sec 4: the joint fit. One LP across all three levels'
coefficients simultaneously -- Q_diag(k) = sum_l M_l(k) * Q_l(s(k,dx_l)) is LINEAR in every
level's coefficients at once, so there is no stitching scheme and no per-level extrapolation
domain problem (every level's own monomial basis is evaluated at the SAME (k,n_hat) sample the
others see -- this is what retires the round-8 block-triangular staging and its axis-ray-can't-
reach-mu<1/3 divergence).

Q = B^2 is RETIRED (sec 1): fit Q directly, linear in c. Positivity is now explicit LP rows, not a
parametrization trick (a squared B forced semi-definiteness -- B(k0)=0 => Q(k0)=0 => infinite
prior variance there; an explicit `Q >= eps_pos*target` row rules this out by construction).

Continuum, product-form sampling (sec 4.2): radial (Chebyshev nodes in s_ref=sin^2(k*dx_fine/2)
across [k_split,k_Nyq(fine)]) times angular (octant-wedge quadrature n1>=n2>=n3>=0, PLUS the
designated axis/face-diagonal/body-diagonal rays -- the loci where every previous round's worst
point sat). This is NOT a tensor grid in s with rejection (round 7/8's own approach) -- sampling
(|k|,n_hat) directly means every row is automatically in-band and there is no wasted/rejected
fraction.

LP (sec 4.3): minimize t subject to, per sample row:
  accuracy (two-sided):  | Q_diag(k)/target(k) - 1 | <= t * tol(k)/tol_min
  positivity:             Q_diag(k) >= eps_pos * target(k)
  bounding:               Q_diag(k)/target(k) <= C_max
t<=1 at the optimum means every row meets its OWN graduated tolerance simultaneously; t>1 means
"off by a factor of t uniformly across every band" -- directly the language of the closure spec's
own decision rule (sec 8, "P3 within a few x").
"""
import time

import numpy as onp
from scipy.optimize import linprog

import prior_symbol_fit as P
from prior_phase0_closure_filter import H3D

K_SPLIT = 0.04
TOL_MIN = 1e-3
EPS_POS = 1e-3
C_MAX = 10.0

LEVELS = [
    ("fine", 1, None),      # (name, F, half_width) -- fine has no restriction filter
    ("medium", 2, 12),
    ("coarse", 4, 56),
]


def band_tol(kmag):
    return onp.where(kmag <= 0.3, 1e-3, onp.where(kmag <= 0.6, 1e-2, 1e-1))


def enumerate_monomials(d_max):
    """All (a,b,c), a,b,c>=0, with a+2b+3c<=d_max -- includes pure e1^a (b=c=0), unlike
    prior_symbol_fit_invariants.angular_monomials (which excluded those, assuming a separate
    radial basis already existed). Here there is no separate radial basis -- one basis per level,
    period."""
    monos = []
    for c in range(0, d_max // 3 + 1):
        for b in range(0, (d_max - 3 * c) // 2 + 1):
            for a in range(0, d_max - 3 * c - 2 * b + 1):
                monos.append((a, b, c))
    return monos


def cheb_nodes(a, b, n):
    j = onp.arange(1, n + 1)
    x = onp.cos((2 * j - 1) * onp.pi / (2 * n))
    return 0.5 * (a + b) + 0.5 * (b - a) * x


def fibonacci_sphere(n):
    """n points, roughly uniform on the FULL sphere -- golden-angle spiral construction."""
    i = onp.arange(n)
    phi = onp.arccos(1 - 2 * (i + 0.5) / n)
    golden = onp.pi * (1 + 5 ** 0.5)
    theta = golden * i
    x = onp.sin(phi) * onp.cos(theta)
    y = onp.sin(phi) * onp.sin(theta)
    z = onp.cos(phi)
    return onp.stack([x, y, z], axis=1)


def wedge_directions(n_points=100):
    """Fold a roughly-uniform full-sphere sample into the octant wedge n1>=n2>=n3>=0 (abs, then
    sort descending) -- folding is generically injective, so this gives comparably uniform
    coverage of the wedge (1/48 of the sphere by the octahedral group's orbit size). PLUS the
    three designated rays (axis, face-diagonal, body-diagonal) explicitly -- the exact loci where
    every previous round's worst point sat (round 6: axis; round 7: axis/generic near band edges;
    this spec sec 4.2's own explicit instruction)."""
    pts = fibonacci_sphere(n_points)
    pts = onp.abs(pts)
    pts = onp.sort(pts, axis=1)[:, ::-1]  # descending: n1>=n2>=n3
    designated = onp.array([
        [1.0, 0.0, 0.0],
        [1 / onp.sqrt(2), 1 / onp.sqrt(2), 0.0],
        [1 / onp.sqrt(3), 1 / onp.sqrt(3), 1 / onp.sqrt(3)],
    ])
    return onp.concatenate([designated, pts], axis=0)


def build_sample(n_radial=60, n_angular=100):
    """Product-form continuum sample: radial Chebyshev nodes x angular wedge directions."""
    dx_fine = P.DX
    s_lo = onp.sin(K_SPLIT * dx_fine / 2.0) ** 2
    s_hi = onp.sin(P.K_NYQ_FINE * dx_fine / 2.0) ** 2
    s_rad = cheb_nodes(s_lo, s_hi, n_radial)
    kmags = (2.0 / dx_fine) * onp.arcsin(onp.sqrt(onp.clip(s_rad, 0.0, 1.0)))

    n_hat = wedge_directions(n_angular)
    KM, ND = onp.meshgrid(kmags, onp.arange(n_hat.shape[0]), indexing="ij")
    kx = KM.reshape(-1) * n_hat[ND.reshape(-1), 0]
    ky = KM.reshape(-1) * n_hat[ND.reshape(-1), 1]
    kz = KM.reshape(-1) * n_hat[ND.reshape(-1), 2]
    kmag = onp.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    inband = (kmag >= K_SPLIT) & (kmag <= P.K_NYQ_FINE)
    return kx[inband], ky[inband], kz[inband], kmag[inband]


def level_design(kx, ky, kz, dx_l, monos):
    ux, uy, uz = onp.abs(kx) * dx_l / 2.0, onp.abs(ky) * dx_l / 2.0, onp.abs(kz) * dx_l / 2.0
    s1, s2, s3 = onp.sin(ux) ** 2, onp.sin(uy) ** 2, onp.sin(uz) ** 2
    e1, e2, e3 = s1 + s2 + s3, s1 * s2 + s1 * s3 + s2 * s3, s1 * s2 * s3
    cols = []
    for a, b, c in monos:
        m = onp.ones_like(e1)
        if a: m = m * e1 ** a
        if b: m = m * e2 ** b
        if c: m = m * e3 ** c
        cols.append(m)
    return onp.stack(cols, axis=1), (e1, e2, e3)


def build_joint_design(kx, ky, kz, kmag, degrees, monomial_fn=None):
    """Column block per level: M_l(k) * monomial_design_l(k). Returns design, monomial counts,
    per-level (e1,e2,e3) for diagnostics, and the level-column-slice map. `monomial_fn` defaults to
    `enumerate_monomials` (full (e1,e2,e3) basis); pass a different one (e.g. e1-only) explicitly
    -- NOT via monkey-patching the module attribute, which silently does not affect names already
    bound by `from module import enumerate_monomials` elsewhere (a real bug caught here)."""
    if monomial_fn is None:
        monomial_fn = enumerate_monomials
    dx_fine = P.DX
    blocks = []
    slices = {}
    off = 0
    feats = {}
    for (name, F, hw), d_l in zip(LEVELS, degrees):
        dx_l = F * dx_fine
        monos = monomial_fn(d_l)
        design_l, (e1, e2, e3) = level_design(kx, ky, kz, dx_l, monos)
        if F == 1:
            M_l = onp.ones_like(kmag)
        else:
            M_l = H3D(kx, ky, kz, F, hw, dx_fine) ** 2
        block = design_l * M_l[:, None]
        blocks.append(block)
        slices[name] = (off, off + len(monos), monos)
        feats[name] = (e1, e2, e3, M_l)
        off += len(monos)
    design = onp.concatenate(blocks, axis=1)
    return design, slices, feats


def solve_joint_lp(design, target, tol, slices=None, c_max_level=5.0, l1_lambda=0.0):
    """min t s.t. accuracy (two-sided, tol-scaled), positivity, bounding -- all rows, per sec 4.3.
    SVD-orthonormalized, column-equilibrated basis for conditioning (project's own standing rule).

    Per-level bounding rows (P11's own prescribed fix, "add box bounds on c or an L1 penalty --
    still an LP"): without them, the LP is free to let two levels develop enormous, near-exactly-
    cancelling contributions that fit the discrete sample points well but blow up (and can go
    negative) BETWEEN them -- confirmed directly (first fit attempt: max|M_l*Q_l|/|Q_diag| up to
    7.7e6, off-sample Q as negative as -0.05). `slices` (the {name: (lo,hi,monos)} map from
    build_joint_design) lets each level's own RAW contribution `M_l(k)*Q_l(k)` (already what
    design[:,lo:hi]@c[lo:hi] computes, since build_joint_design bakes M_l into that column block)
    be expressed as a linear function of the LP variable `y` and bounded directly:
    `design[:,lo:hi]@c[lo:hi] = Deq_l @ Vt_r_l.T @ (y/S_r) = W_l_eff @ y`, `W_l_eff = (Deq_l @
    Vt_r_l.T) / S_r[None,:]` -- a fixed matrix, so `|W_l_eff @ y| <= c_max_level*target` is a
    genuine LP row, not an approximation."""
    col_scale = onp.sqrt(onp.mean(design ** 2, axis=0))
    col_scale = onp.where(col_scale > 0, col_scale, 1.0)
    Deq = design / col_scale[None, :]
    # SVD-orthonormalize: work in the column space's own orthonormal basis (U), c = V @ (S^-1 @ y)
    U, S, Vt = onp.linalg.svd(Deq, full_matrices=False)
    rank = int(onp.sum(S / S[0] > 1e-10))
    U_r, S_r, Vt_r = U[:, :rank], S[:rank], Vt[:rank, :]
    n, p = U_r.shape

    tol_ratio = tol / TOL_MIN  # per-row slack multiplier
    rhs = target.copy()

    # variables: y (p, coefficients in the orthonormal basis) + t (1) [+ v (p), L1 slack, if
    # l1_lambda>0]. L1 penalty on y (not on the raw, wildly-different-scale c) directly discourages
    # the large-cancelling-coefficient exploit found empirically: per-level pointwise bounding
    # rows alone only constrain the fit AT the sample points (confirmed: P11 still failed at
    # 8379x on a held-out validate sample even with c_max_level=5 enforced on every TRAIN row) --
    # an L1 penalty in the objective discourages large |y_i| everywhere, not just at sample points.
    n_v = p if l1_lambda > 0 else 0
    c_obj = onp.zeros(p + 1 + n_v)
    c_obj[p] = 1.0
    if l1_lambda > 0:
        c_obj[p + 1:] = l1_lambda

    def pad(row_p, row_t, row_v=None):
        if n_v == 0:
            return onp.concatenate([row_p, row_t], axis=1)
        if row_v is None:
            row_v = onp.zeros((row_p.shape[0], n_v))
        return onp.concatenate([row_p, row_t, row_v], axis=1)

    rows_A, rows_b = [], []
    # accuracy: |U_r@y - target|/target <= t*tol_ratio  =>  (U_r@y)/target - t*tol_ratio <= 1
    #           and -(U_r@y)/target - t*tol_ratio <= -1
    Ut = U_r / rhs[:, None]
    rows_A.append(pad(Ut, -tol_ratio[:, None])); rows_b.append(onp.ones(n))
    rows_A.append(pad(-Ut, -tol_ratio[:, None])); rows_b.append(-onp.ones(n))
    # positivity: Q >= eps_pos*target  =>  -(U_r@y) <= -eps_pos*target
    rows_A.append(pad(-U_r, onp.zeros((n, 1))))
    rows_b.append(-EPS_POS * rhs)
    # bounding: Q/target <= C_max  =>  (U_r@y)/target <= C_max
    rows_A.append(pad(Ut, onp.zeros((n, 1))))
    rows_b.append(onp.full(n, C_MAX))

    if slices is not None:
        for name, (lo, hi, monos) in slices.items():
            Deq_l = Deq[:, lo:hi]
            Vt_r_l = Vt_r[:, lo:hi]
            W_l_eff = (Deq_l @ Vt_r_l.T) / S_r[None, :]
            Wt = W_l_eff / rhs[:, None]
            rows_A.append(pad(Wt, onp.zeros((n, 1))))
            rows_b.append(onp.full(n, c_max_level))
            rows_A.append(pad(-Wt, onp.zeros((n, 1))))
            rows_b.append(onp.full(n, c_max_level))

    if n_v > 0:
        # |y_i| <= v_i  =>  y_i - v_i <= 0  and  -y_i - v_i <= 0
        I = onp.eye(p)
        rows_A.append(onp.concatenate([I, onp.zeros((p, 1)), -I], axis=1))
        rows_b.append(onp.zeros(p))
        rows_A.append(onp.concatenate([-I, onp.zeros((p, 1)), -I], axis=1))
        rows_b.append(onp.zeros(p))

    A_ub = onp.concatenate(rows_A, axis=0)
    b_ub = onp.concatenate(rows_b, axis=0)
    bounds = [(None, None)] * p + [(0, None)] + [(0, None)] * n_v
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ipm")
    if not res.success:
        return None, res, rank, S
    y = res.x[:p]
    t = res.x[p]
    # Deq @ c_eq must equal U_r @ y (what the LP rows actually encode): since
    # Deq ~= U_r @ diag(S_r) @ Vt_r, that requires c_eq = Vt_r.T @ (y / S_r), NOT Vt_r.T @ y --
    # the missing 1/S_r was a real bug (verified: it reproduced the LP's own optimal t=0.0297
    # only in the U_r@y basis, not in design@c, giving a t off by ~3e5x before this fix).
    c_eq = Vt_r.T @ (y / S_r)
    c = c_eq / col_scale
    return c, res, rank, S


def evaluate(design, c):
    return design @ c


def main():
    t0 = time.time()
    p_target_fn = P.build_p_target_fn()
    kx, ky, kz, kmag = build_sample(n_radial=60, n_angular=100)
    print(f"sample built: n_rows={kmag.size}, {time.time() - t0:.1f}s", flush=True)

    target = 1.0 / p_target_fn(kmag)
    tol = band_tol(kmag)

    d_l = 14  # sec 4.1's own example: monomials with a+2b+3c<=14 number 147 per level
    design, slices, feats = build_joint_design(kx, ky, kz, kmag, [d_l, d_l, d_l])
    n_params = design.shape[1]
    print(f"design built: n_params={n_params} (d_l={d_l} each level), {time.time() - t0:.1f}s",
         flush=True)

    c, res, rank, S = solve_joint_lp(design, target, tol)
    cond = S[0] / S[rank - 1] if rank > 0 else float("inf")
    print(f"LP status={res.status} success={res.success} rank={rank}/{n_params} cond={cond:.3e} "
         f"t={time.time() - t0:.1f}s", flush=True)
    if c is None:
        print("LP FAILED:", res.message)
        return

    Q = evaluate(design, c)
    ratio = Q / target
    t_val = onp.max(onp.abs(ratio - 1.0) / (tol / TOL_MIN))
    print(f"achieved minimax t = {t_val:.4f}  (t<=1 means graduated budget met everywhere)",
         flush=True)

    bands = [("k<=0.3", kmag <= 0.3), ("0.3<k<=0.6", (kmag > 0.3) & (kmag <= 0.6)),
            ("0.6<k<=Nyq", kmag > 0.6)]
    for name, m in bands:
        r = onp.abs(ratio[m] - 1.0)
        print(f"  {name}: max|resid|={r.max():.4e}  tol={band_tol(kmag[m][:1])[0] if m.sum() else onp.nan:.1e}",
             flush=True)
    print(f"  Q range=[{Q.min():.4e},{Q.max():.4e}]  "
         f"Q/target range=[{(Q / target).min():.4e},{(Q / target).max():.4e}]", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return {"c": c, "design": design, "kx": kx, "ky": ky, "kz": kz, "kmag": kmag,
           "target": target, "tol": tol, "slices": slices, "t": t_val}


if __name__ == "__main__":
    main()
