"""Local (FFT-free) HEFT bias operators + the FoG mixture kernel -- the `LH_TRACER=heft` option of the production
lightcone / snapshot forward (REALISTIC_HALO_MODEL.md 7.20-7.22).

The Fourier HEFT basis (`hyppm.inference.heft_operators_jax`) needs a sharp-k filter and an inverse Laplacian, neither
of which exists on an open chunk. This version uses only what a chunk already holds and only local stencils:

  * smoothing: the collapse ladder's own three-tap cascade to a Gaussian scale `rs` (`halo_surrogate.smooth_to_sigma`),
    default `rs = 1/Lambda` with `Lambda = k_Nyq/2` (the Fourier basis's cut, abacus_tracer_validation.py);
  * O_1 = 1, O_delta = d_s, O_delta2 = d_s^2, O_lap = lap_7pt(d_s);
  * O_s2 = sum_ij (T_ij - delta_ij tr T / 3)^2 with the tidal tensor T_ij = -(d_j psi1_i + d_i psi1_j)/2 from central
    differences of the smoothed Zel'dovich displacement (psi1 = -grad lap^-1 delta_L, so T_ij = d_i d_j lap^-1 d_s);
    the chunk carries psi1 already (FFT-free ICs).

All five are returned at UNIT growth; a particle observed at growth g = D/D(1) takes (1, g, g^2, g^2, g) -- exactly the
operators of delta_L g. O_delta2 is NOT mean-subtracted (O_1's coefficient absorbs the constant; calibration and
production share this function, so the definition cannot drift). Rolls are periodic: on a chunk the wrap only touches
the buffer (reach rs + 1 cell << B), never the owned core.

FoG mixture (7.20): each operator's deposit is (1 - f_s) at the redshift-space position + f_s over the 3-node
Gauss-Hermite LOS kernel of width sigma(a) = sigma_1 E(a)^(alpha_v - 1)/a (the S3 epoch factor; sigma_1 the width at
a = 1). K(k_par) = (1 - f_s) + f_s exp(-k_par^2 sigma^2/2): K(0) = 1, 1 - f_s <= K <= 1, IC-independent.
"""
import numpy as onp
import jax.numpy as jnp

from hyppm.tracer import halo_surrogate as hs

NAMES = ("O_1", "O_delta", "O_delta2", "O_s2", "O_lap")
GROWTH_POW = (0, 1, 2, 2, 1)
GH = ((0.0, 2.0 / 3.0), (3.0 ** 0.5, 1.0 / 6.0), (-(3.0 ** 0.5), 1.0 / 6.0))


def default_rs(dx):
    return 2.0 * dx / onp.pi                      # 1 / Lambda, Lambda = k_Nyq / 2 = pi / (2 dx)


def operators(dL, psi1, dx, rs=None, ortho=None):
    """(5, L, L, L) unit-growth operator fields from delta_L (L, L, L) and psi1 (L, L, L, 3).

    ortho (REALISTIC_HALO_MODEL.md 7.24): a dict of COSMOLOGY constants (`ortho_constants`, never measured on the field
    under test) giving the Lagrangian-orthogonalised basis
        O_delta2 -> d^2 - <d^2>,   O_s2 -> s^2 - <s^2> - k_sd (d^2 - <d^2>),   O_lap -> lap - r_ld d
    (<.> over Gaussian ICs at unit growth). Each moment scales with the operator's own growth power, so the shift is exact
    at every epoch. It decorrelates c_1 from the quadratic terms and c_delta from the derivative term."""
    rs = default_rs(dx) if rs is None else rs
    ds = hs.smooth_to_sigma(dL, rs, dx)
    ps = [hs.smooth_to_sigma(psi1[..., i], rs, dx) for i in range(3)]
    D = lambda f, ax: hs._central_diff(f, dx, ax)
    T = {}
    for i in range(3):
        for j in range(i, 3):
            T[(i, j)] = -0.5 * (D(ps[i], j) + D(ps[j], i))
    tr = (T[(0, 0)] + T[(1, 1)] + T[(2, 2)]) / 3.0
    s2 = sum((T[(i, i)] - tr) ** 2 for i in range(3)) + 2.0 * (T[(0, 1)] ** 2 + T[(0, 2)] ** 2 + T[(1, 2)] ** 2)
    lap = sum(jnp.roll(ds, 1, a) + jnp.roll(ds, -1, a) for a in range(3)) - 6.0 * ds
    d2, lap = ds * ds, lap / dx ** 2
    if ortho is not None:
        d2 = d2 - ortho["m_d2"]
        s2 = s2 - ortho["m_s2"] - ortho["k_sd"] * d2
        lap = lap - ortho["r_ld"] * ds
    return jnp.stack([jnp.ones_like(ds), ds, d2, s2, lap])


def ortho_constants(p_lin, dx, rs=None, res=256, seed=0):
    """the orthogonalisation constants for `operators(..., ortho=)` from the LINEAR POWER SPECTRUM alone: a Gaussian draw
    of delta_L with P_lin(k) (callable, unit growth) on a periodic res^3 box at this dx, its Zel'dovich psi1, the same
    local operators, then <d^2>, <s^2>, k_sd = cov(s^2, d^2)/var(d^2), r_ld = <lap d>/<d^2>. Host-side numpy; the
    sample error at res = 256 is ~1e-3 relative."""
    import numpy as onp
    k1 = 2 * onp.pi * onp.fft.fftfreq(res, dx); kz = 2 * onp.pi * onp.fft.rfftfreq(res, dx)
    kv = (k1[:, None, None], k1[None, :, None], kz[None, None, :])
    k2 = kv[0] ** 2 + kv[1] ** 2 + kv[2] ** 2
    km = onp.sqrt(k2)
    P = onp.where(km > 0, p_lin(onp.where(km > 0, km, 1.0)), 0.0)
    wk = onp.fft.rfftn(onp.random.default_rng(seed).standard_normal((res,) * 3)) * onp.sqrt(P / dx ** 3)
    dL = onp.fft.irfftn(wk, s=(res,) * 3)
    psi = onp.stack([onp.fft.irfftn(1j * kv[i] / onp.where(k2 > 0, k2, 1.0) * wk, s=(res,) * 3) for i in range(3)], -1)
    O = onp.asarray(operators(jnp.asarray(dL), jnp.asarray(psi), dx, rs))
    d, d2, s2, lap = O[1], O[2], O[3], O[4]
    m_d2, m_s2 = float(d2.mean()), float(s2.mean())
    k_sd = float(((s2 - m_s2) * (d2 - m_d2)).mean() / ((d2 - m_d2) ** 2).mean())
    r_ld = float((lap * d).mean() / (d * d).mean())
    return dict(m_d2=m_d2, m_s2=m_s2, k_sd=k_sd, r_ld=r_ld, dx=float(dx), rs=float(default_rs(dx) if rs is None else rs),
                res=int(res), seed=int(seed), sigma_d=float(d.std()))


def raw_to_ortho(c, ortho, g):
    """coefficients of the RAW basis -> the orthogonalised basis giving the SAME galaxy field at growth g (all particles
    at one epoch, e.g. a snapshot): c1' = c1 + g^2 (c_d2 <d^2> + c_s2 <s^2>), c_d' = c_d + c_lap r_ld,
    c_d2' = c_d2 + c_s2 k_sd, c_s2' = c_s2, c_lap' = c_lap."""
    c1, cd, cd2, cs2, cl = [float(v) for v in c]
    return [c1 + g * g * (cd2 * ortho["m_d2"] + cs2 * ortho["m_s2"]), cd + cl * ortho["r_ld"], cd2 + cs2 * ortho["k_sd"], cs2, cl]


def growth_weights(g):
    """per-particle multipliers (5, n) for operators observed at growth g (n,)."""
    return jnp.stack([g ** p for p in GROWTH_POW])


def fog_kernel_k(kpar, f_s, sigma):
    """the mixture kernel in Fourier (validation / calibration in a periodic box)."""
    return (1.0 - f_s) + f_s * jnp.exp(-0.5 * (kpar * sigma) ** 2)


# ----------------------------------------------------------------------------------------------------------------------------------------
# 2026-11-06 (SAMPLING_RESULTS 9.88, user: "try the calibration of the cubic terms ... Also try a bin-free collapse indicator option"):
# OPTIONAL extra HEFT channels, all local stencils (no FFT), returned at the growth the caller supplies (pass delta_L, psi1 at growth g and
# psi2 at g^2: the cubic operators then carry g^3 exactly).
#   d3   = d_s^3                        ds2 = d_s s^2                    s3t = tr(s s s)       (cubic in the linear field, Lagrangian)
#   gst  = s_ij t_ij, t = the traceless tidal tensor of the second-order displacement psi2 (the Gamma_3-type nonlocal cubic term)
#   coll = 7.52's 3-axis collapse indicator of the EVOLVED deformation A = I + d psi_ev / d q at the lattice scale:
#          sig(-tr A / w) sig(I2(A) / w) sig(-det A / w), w = 0.3 -- one continuous number per particle, no mass bins, no barrier
#   ncol = a bin-free COUNT of collapsed axes: sum_k sig(-lambda_k(sym A) / w) in [0, 3] (sheet 1, filament 2, knot 3), continuous
EXTRA_NAMES = ("d3", "ds2", "s3t", "gst", "coll", "ncol")
EXTRA_GROWTH = {"d3": 3, "ds2": 3, "s3t": 3, "gst": 3, "coll": 0, "ncol": 0}


def _tidal(ps, dx):
    D = lambda f, ax: hs._central_diff(f, dx, ax)
    T = {}
    for i in range(3):
        for j in range(i, 3):
            T[(i, j)] = T[(j, i)] = -0.5 * (D(ps[i], j) + D(ps[j], i))
    tr = (T[(0, 0)] + T[(1, 1)] + T[(2, 2)]) / 3.0
    return {k: (v - tr if k[0] == k[1] else v) for k, v in T.items()}          # traceless


def extra_operators(names, dL, psi1, psi2, psi_ev, dx, rs=None, w=0.3):
    """(len(names), L, L, L) extra operator fields; psi_ev (L, L, L, 3) = the evolved displacement x(q) - q (minimum image) on the
    Lagrangian lattice, only needed for coll / ncol."""
    rs = default_rs(dx) if rs is None else rs
    out = []
    need_lin = any(n in names for n in ("d3", "ds2", "s3t", "gst"))
    if need_lin:
        ds = hs.smooth_to_sigma(dL, rs, dx)
        S = _tidal([hs.smooth_to_sigma(psi1[..., i], rs, dx) for i in range(3)], dx)
        s2 = sum(S[(i, j)] ** 2 for i in range(3) for j in range(3))
    if "gst" in names:
        Tt = _tidal([hs.smooth_to_sigma(psi2[..., i], rs, dx) for i in range(3)], dx)
    if any(n in names for n in ("coll", "ncol")):
        F = [[hs._central_diff(psi_ev[..., i], dx, j) for j in range(3)] for i in range(3)]       # F_ij = d psi_i / d q_j
        A = [[F[i][j] + (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
        sig = lambda z: 1.0 / (1.0 + jnp.exp(-z))
    for n in names:
        if n == "d3":
            out.append(ds ** 3)
        elif n == "ds2":
            out.append(ds * s2)
        elif n == "s3t":
            out.append(sum(S[(i, j)] * S[(j, k)] * S[(k, i)] for i in range(3) for j in range(3) for k in range(3)))
        elif n == "gst":
            out.append(sum(S[(i, j)] * Tt[(i, j)] for i in range(3) for j in range(3)))
        elif n == "coll":
            I1 = A[0][0] + A[1][1] + A[2][2]
            I2 = A[0][0] * A[1][1] + A[1][1] * A[2][2] + A[0][0] * A[2][2] - A[0][1] * A[1][0] - A[1][2] * A[2][1] - A[0][2] * A[2][0]
            det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                   + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
            out.append(sig(-I1 / w) * sig(I2 / w) * sig(-det / w))
        elif n == "ncol":
            # closed-form eigenvalues of the symmetric part (trigonometric method; batched cuSolver eigvalsh rejects 16.7M 3x3 problems),
            # regularised (eps) so the degenerate case keeps a finite gradient
            Sy = [[0.5 * (A[i][j] + A[j][i]) for j in range(3)] for i in range(3)]; eps = 1e-12
            q = (Sy[0][0] + Sy[1][1] + Sy[2][2]) / 3.0; p1 = Sy[0][1] ** 2 + Sy[0][2] ** 2 + Sy[1][2] ** 2
            p = jnp.sqrt(((Sy[0][0] - q) ** 2 + (Sy[1][1] - q) ** 2 + (Sy[2][2] - q) ** 2 + 2.0 * p1) / 6.0 + eps)
            B = [[(Sy[i][j] - (q if i == j else 0.0)) / p for j in range(3)] for i in range(3)]
            detB = (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0])
                    + B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]))
            phi = jnp.arccos(jnp.clip(0.5 * detB, -1.0 + 1e-9, 1.0 - 1e-9)) / 3.0
            l1 = q + 2.0 * p * jnp.cos(phi); l3 = q + 2.0 * p * jnp.cos(phi + 2.0 * onp.pi / 3.0); l2 = 3.0 * q - l1 - l3
            out.append(sig(-l1 / w) + sig(-l2 / w) + sig(-l3 / w))
        else:
            raise ValueError(n)
    return jnp.stack(out)
