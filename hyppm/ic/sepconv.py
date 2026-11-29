"""Separable Gaussian / derivative-of-Gaussian synthesis of the fine-level IC fields
(FFT_FREE_IC_LPT.md secs 2.4, Appendix A). No FFT anywhere.

    delta  = sum_m c^d_m  (G_m (x) G_m (x) G_m) * eps
    Psi_i  = sum_m c^p_m  (DoG_m along i, G_m along the other two) * eps

One code path for a periodic box and for a haloed chunk: every 1D pass is a VALID convolution
(the array shrinks by 2J along that axis), and each sigma's contribution is centre-cropped to the
common output shape `eps.shape - 2*halo`. For a periodic box, wrap-pad eps by `halo` first
(`periodic_pad`). For a chunk, hand in eps on core + halo. With `halo >= max_m J_m` the chunk's core
is identical (to roundoff) to the periodic synthesis restricted to it; with a smaller halo the
missing kernel tails see zeros (zero-pad the chunk's eps) or are cut (`truncated`); see G3.

Pass sharing per sigma (Appendix A), convolution convention (w * f)(x) = sum_j w_j f(x - j h):
    A = G_z eps;  B = G_y A;  delta += c^d G_x B;  Psi_x += c^p D_x B
    C = D_y A;                Psi_y += c^p G_x C
    Dz = D_z eps; E = G_y Dz; Psi_z += c^p G_x E
9 passes for a sigma both fields use, 3 for delta only, 8 for Psi only. Linear in eps; the
adjoint is `jax.linear_transpose` (G8).
"""
from __future__ import annotations

from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
from dataclasses import dataclass
import numpy as onp
import jax
import jax.numpy as jnp

from . import gauss_fit as gf


@dataclass(frozen=True)
class FineSpec:
    """Frozen, hashable description of the fine operator: per sigma, (sigma, c_delta, c_phi) and
    the stencils. Built on the host once; coefficients enter the traced function as constants."""
    h: float
    sigmas: tuple
    c_delta: tuple
    c_phi: tuple
    g_taps: tuple            # per sigma: tuple of Gaussian weights, offsets -J..J
    d_taps: tuple            # per sigma: tuple of DoG weights (convention above), or () if unused

    @property
    def halo(self):
        return max((len(t) - 1) // 2 for t in self.g_taps + tuple(t for t in self.d_taps if t))

    @property
    def n_passes(self):
        return sum((3 if cd else 0) + (8 if cp else 0) - (2 if cd and cp else 0)
                   for cd, cp in zip(self.c_delta, self.c_phi))


def make_spec(fit_delta: gf.FitResult, fit_phi: gf.FitResult) -> FineSpec:
    """Merge the two fits onto the union of their sigmas (a sigma absent from one fit gets 0)."""
    assert fit_delta.h == fit_phi.h and fit_delta.trunc == fit_phi.trunc
    assert fit_delta.kband == fit_phi.kband
    h, tr, kb = fit_delta.h, fit_delta.trunc, fit_delta.kband
    allsig = sorted(set(onp.round(fit_delta.sigmas, 12)) | set(onp.round(fit_phi.sigmas, 12)))
    cd = {round(s, 12): c for s, c in zip(fit_delta.sigmas, fit_delta.coeffs)}
    cp = {round(s, 12): c for s, c in zip(fit_phi.sigmas, fit_phi.coeffs)}
    g_taps, d_taps, c_d, c_p = [], [], [], []
    for s in allsig:
        g_taps.append(tuple(gf.gauss_stencil(s, h, tr, kb)[1].tolist()))
        c_p.append(float(cp.get(s, 0.0)))
        c_d.append(float(cd.get(s, 0.0)))
        d_taps.append(tuple(gf.dog_stencil(s, h, tr, kb)[1].tolist()) if c_p[-1] else ())
    return FineSpec(h, tuple(float(s) for s in allsig), tuple(c_d), tuple(c_p), tuple(g_taps),
                    tuple(d_taps))


def truncated(spec: FineSpec, halo: int) -> FineSpec:
    """The same operator with every stencil cut to |j| <= halo and NOT renormalised: exactly what a
    chunk with a `halo`-cell buffer and zero-filled exterior computes (G3)."""
    def cut(t):
        if not t:
            return t
        J = (len(t) - 1) // 2
        if J <= halo:
            return t
        return tuple(t[J - halo:J + halo + 1])
    return FineSpec(spec.h, spec.sigmas, spec.c_delta, spec.c_phi,
                    tuple(cut(t) for t in spec.g_taps), tuple(cut(t) for t in spec.d_taps))


# ----------------------------------------------------------------------------- 1D pass
TRANSPOSE_MIN_J = 5   # wider stencils on axis 1 are applied after moving that axis last
BANDED_MIN_J = int(ENV.get("SEPCONV_BANDED_MIN_J", 11))  # axis 0: banded matmul (crossover J~11)
BANDED_BLOCK = 64


def _banded_axis0(x, taps, B=BANDED_BLOCK):
    """VALID 1D convolution along axis 0 as a block-banded (Toeplitz) matmul on the (n0, n1*n2)
    view: output rows are cut into blocks of B, each block reads its B + 2J input rows once and
    multiplies by the same B x (B + 2J) Toeplitz matrix (cuBLAS, precision HIGHEST -- never TF32).
    G9: the slice-sum along axis 0 re-reads HBM once per tap (59 taps: 28 ms at 570^3 f32, = 59
    x the input at 1.5 TB/s); this reads it ~(B+2J)/B times: 7.9 ms, identical to roundoff."""
    J = (len(taps) - 1) // 2
    n0 = x.shape[0]
    m = n0 - 2 * J
    nb = -(-m // B)
    X = x.reshape(n0, -1)
    pad = nb * B + 2 * J - n0
    if pad > 0:
        X = jnp.pad(X, ((0, pad), (0, 0)))
    w = onp.asarray(taps)
    T = onp.zeros((B, B + 2 * J))
    for i in range(B):
        T[i, i:i + 2 * J + 1] = w[::-1]           # out[i] = sum_jj w[jj+J] x[i + J - jj]
    idx = onp.arange(nb)[:, None] * B + onp.arange(B + 2 * J)[None, :]
    Y = jnp.einsum("ij,bjm->bim", jnp.asarray(T, x.dtype), X[idx],
                   precision=jax.lax.Precision.HIGHEST).reshape(nb * B, -1)[:m]
    return Y.reshape((m,) + x.shape[1:])


def conv1d_valid(x, taps, axis, impl="slices"):
    """VALID 1D convolution of a 3D array along `axis` with (w * f)(x) = sum_j w_j f(x - j h),
    offsets -J..J; output length along `axis` shrinks by 2J.

    impl="slices" (default): an explicit sum of 2J+1 shifted slices, which XLA fuses into one
    elementwise kernel -- no library call, bit-reproducible, exact to roundoff on every backend.
    impl="xla_conv": `lax.conv_general_dilated`. Kept only for the G9 benchmark: on GPU cuDNN picks
    its own algorithm per shape, and for the DoG chains that algorithm is measurably not a direct
    convolution (3e-9 relative against the exact symbol at float64, vs 6e-16 on CPU and for the
    slices path) -- consistent with cuDNN's FFT-based algorithms, which the plan's no-FFT rule and
    the determinism hazard H6 both exclude."""
    J = (len(taps) - 1) // 2
    if impl == "xla_conv":
        w = jnp.asarray(taps[::-1], dtype=x.dtype)
        xm = jnp.moveaxis(x, axis, -1)
        shp = xm.shape
        y = jax.lax.conv_general_dilated(
            xm.reshape(-1, 1, shp[-1]), w.reshape(1, 1, -1), window_strides=(1,),
            padding="VALID", dimension_numbers=("NCH", "OIH", "NCH"),
            precision=jax.lax.Precision.HIGHEST)
        return jnp.moveaxis(y.reshape(shp[:-1] + (y.shape[-1],)), -1, axis)
    if impl == "slices" and x.ndim == 3 and axis == 0 and J >= BANDED_MIN_J:
        return _banded_axis0(x, taps)
    if impl == "slices" and x.ndim == 3 and axis != 2 and J >= TRANSPOSE_MIN_J:
        # G9: XLA's fused slice-sum along a major axis re-reads HBM per tap (28 ms for 59 taps at
        # 570^3 f32, vs 2.4 ms along the minor axis). Going through a row-major 2D transposed copy
        # fixes axis 1 (27.6 -> 4.6 ms) and takes the fine chunk 555 -> 383 ms; axis 0 stays at
        # 28 ms because XLA's layout assignment folds the output transpose back into the fusion
        # (a rotated-layout rewrite of synthesize_fine made it WORSE, 509 ms). The remaining fix is
        # a hand-written kernel with a fixed layout, not attempted.
        # optimization_barrier forces the transposed copy to materialise; without it XLA folds
        # the transposes into the slice fusion and nothing changes.
        if axis == 0:
            n0 = x.shape[0]
            x2 = jax.lax.optimization_barrier(x.reshape(n0, -1).T)       # (n1 n2, n0), row-major
            y2 = jax.lax.optimization_barrier(conv1d_valid(x2, taps, 1, impl))
            return y2.T.reshape((y2.shape[1],) + x.shape[1:])
        xt = jnp.moveaxis(x, axis, -1)
        shp = xt.shape
        x2 = jax.lax.optimization_barrier(xt.reshape(-1, shp[-1]))      # 2D, row-major
        y2 = jax.lax.optimization_barrier(conv1d_valid(x2, taps, 1, impl))
        return jnp.moveaxis(y2.reshape(shp[:-1] + (y2.shape[-1],)), -1, axis)
    n = x.shape[axis]
    m = n - 2 * J
    acc = None
    for jj, w in zip(range(-J, J + 1), taps):
        if w == 0.0:
            continue
        # out[i] (i = 0..m-1, input index i + J) needs x[i + J - jj]
        term = w * jax.lax.slice_in_dim(x, J - jj, J - jj + m, axis=axis)
        acc = term if acc is None else acc + term
    return acc


def conv1d_fast(x, taps, axis):
    """conv1d_valid, with the two MAJOR axes by the hand-written Pallas/Triton pass (hyppm/gravity/split/pallas_conv.py) when
    SEPCONV_PALLAS=1 or its scope list holds "ic" (2026-10-24, opt-in; scopes 2026-11-21, see pallas_on): no transposed copies / banded
    matmul. Same arithmetic (each output a sum of 2J + 1 weighted reads) up to float32 summation order. The minor axis stays XLA's (at
    the bandwidth floor). No autodiff rule: use it only where the caller supplies the transpose (fftfree_ic_chunked.fine_linear does)."""
    return conv1d_scoped(x, taps, axis, "ic")


def pallas_on(scope):
    """SEPCONV_PALLAS: "auto" (default since 2026-11-21) = "1" on GPU; "1" = the Pallas pass everywhere conv1d_fast is used; else a comma list of scopes (2026-11-21):
    "ic" (the IC synthesis forward), "icT" (its explicit transposes), "pgd" (the band potential of hyppm/gravity/pgd.py: PGD and the HEFT
    potential FoG, forward and VJP). Measured at C = 512 (1x / 8, HEFT): the Pallas pass is FASTER for pgd (paint fwd + VJP) and for the IC
    transposes, SLOWER for the IC forward in the tile (pass 2 0.50 -> 0.74 s, though faster on an isolated slab)."""
    v = ENV.get("SEPCONV_PALLAS", "auto")
    if v == "auto":                                      # DEFAULT since 2026-11-21 (user): = "1" on a GPU backend, off elsewhere (Triton)
        import jax
        v = "1" if jax.default_backend() == "gpu" else "0"
    return v == "1" or scope in v.split(",")


def _pallas_pass(x, taps, axis):
    from ..gravity.split import pallas_conv as _pc
    J = (len(taps) - 1) // 2
    out = tuple(n - 2 * J if a == axis else n for a, n in enumerate(x.shape))
    return _pc.conv_pass(x, tuple(taps[::-1]), axis, out, (0, 0, 0))     # out[i] = sum_j w[j + J] x[i + J - j]


def _pallas_ok(x, axis):
    return x.ndim == 3 and axis in (0, 1) and x.dtype == jnp.float32


def conv1d_scoped(x, taps, axis, scope):
    """conv1d_valid, by the Pallas pass on the major axes when pallas_on(scope)."""
    if pallas_on(scope) and _pallas_ok(x, axis):
        return _pallas_pass(x, taps, axis)
    return conv1d_valid(x, taps, axis)


def conv1d_fast_T(x, taps, axis):
    """conv1d_fast for the IC's explicit transposes (sepconv_cascade.transpose): scope "icT"."""
    return conv1d_scoped(x, taps, axis, "icT")


def conv1d_fast_pgd(x, taps, axis):
    """conv1d_fast for the band potential of hyppm/gravity/pgd.py (PGD, HEFT potential FoG): scope "pgd"."""
    return conv1d_scoped(x, taps, axis, "pgd")


def _crop_to(x, shape):
    sl = []
    for n, m in zip(x.shape, shape):
        o = (n - m) // 2
        assert (n - m) % 2 == 0 and o >= 0, (x.shape, shape)
        sl.append(slice(o, o + m))
    return x[tuple(sl)]


# ----------------------------------------------------------------------------- synthesis
# DEFAULT "1" since 2026-11-15 (user: "run the gates on the IC cascade and promote to default if it passes"; G6 / G7 / G8 / G10 /
# G11 arm d re-run on it, results/ic_gates.json *_cascade): ~half the convolution passes, the C = 512 chunk's peak memory 64.8 -> 48 GiB.
# Lightcone runs pin it (pm_order.json `ic_cascade`, lightcone_hmc_mosaic.pin_run): a run made before keeps "0".
CASCADE = ENV.get("IC_CASCADE", "1")


def synthesize_fine(eps, spec: FineSpec, halo: int, fields=("delta", "psi")):
    """eps on core + halo (every axis) -> dict with 'delta' (core shape) and/or 'psi'
    (3, *core shape). Requires halo >= spec.halo.
    CASCADE (module switch, env IC_CASCADE; sepconv_cascade.py): "1" = the cascade / factored-derivative form of the same operator
    with every pass a valid convolution inside the halo (default candidate 2026-11-15), "zf" = its zero-filled variant, "0" = the
    original pass list below."""
    assert halo >= spec.halo, (halo, spec.halo)
    if CASCADE != "0" and eps.ndim == 3:
        from . import sepconv_cascade as _scc
        return _scc.forward(eps, _scc.program(spec, halo, tuple(fields), exact=(CASCADE != "zf")))
    out_shape = tuple(n - 2 * halo for n in eps.shape)
    want_d, want_p = "delta" in fields, "psi" in fields
    delta = jnp.zeros(out_shape, eps.dtype) if want_d else None
    psi = [jnp.zeros(out_shape, eps.dtype) for _ in range(3)] if want_p else None
    for g, d, cd, cp in zip(spec.g_taps, spec.d_taps, spec.c_delta, spec.c_phi):
        cd = cd if want_d else 0.0
        cp = cp if want_p else 0.0
        if not cd and not cp:
            continue
        A = conv1d_fast(eps, g, 2)
        B = conv1d_fast(A, g, 1)
        if cd:
            delta = delta + cd * _crop_to(conv1d_fast(B, g, 0), out_shape)
        if cp:
            psi[0] = psi[0] + cp * _crop_to(conv1d_fast(B, d, 0), out_shape)
            C = conv1d_fast(A, d, 1)
            psi[1] = psi[1] + cp * _crop_to(conv1d_fast(C, g, 0), out_shape)
            E = conv1d_fast(conv1d_fast(eps, d, 2), g, 1)
            psi[2] = psi[2] + cp * _crop_to(conv1d_fast(E, g, 0), out_shape)
    out = {}
    if want_d:
        out["delta"] = delta
    if want_p:
        out["psi"] = jnp.stack(psi)
    return out


def periodic_pad(eps, halo):
    return jnp.pad(eps, halo, mode="wrap")


def synthesize_periodic(eps, spec: FineSpec, fields=("delta", "psi")):
    """Whole periodic box: wrap-pad by the operator's own halo, synthesize, return box-shaped."""
    return synthesize_fine(periodic_pad(eps, spec.halo), spec, spec.halo, fields)


# ----------------------------------------------------------------------------- FFT reference
def fft_reference_fine(eps, spec: FineSpec):
    """TEST-ONLY reference: apply the exact discrete 3D symbol of `spec` by FFT (periodic).
    Uses the same stencils' symbols, so it must agree with `synthesize_periodic` to roundoff."""
    n = eps.shape[0]
    h = spec.h
    k1 = 2 * onp.pi * onp.fft.fftfreq(n, d=h)
    kz = 2 * onp.pi * onp.fft.rfftfreq(n, d=h)

    def sym(taps, k, odd):
        J = (len(taps) - 1) // 2
        j = onp.arange(-J, J + 1)
        t = onp.asarray(taps)
        return (-1j * (onp.sin(onp.outer(k, j * h)) @ t) if odd
                else (onp.cos(onp.outer(k, j * h)) @ t))

    fe = onp.fft.rfftn(onp.asarray(eps))
    Sd = onp.zeros(fe.shape, complex)
    Sp = [onp.zeros(fe.shape, complex) for _ in range(3)]
    for g, d, cd, cp in zip(spec.g_taps, spec.d_taps, spec.c_delta, spec.c_phi):
        gx, gy, gz = sym(g, k1, 0)[:, None, None], sym(g, k1, 0)[None, :, None], sym(g, kz, 0)[None, None, :]
        if cd:
            Sd += cd * gx * gy * gz
        if cp:
            dx, dy, dz = sym(d, k1, 1)[:, None, None], sym(d, k1, 1)[None, :, None], sym(d, kz, 1)[None, None, :]
            Sp[0] += cp * dx * gy * gz
            Sp[1] += cp * gx * dy * gz
            Sp[2] += cp * gx * gy * dz
    return dict(delta=onp.fft.irfftn(Sd * fe, s=eps.shape),
                psi=onp.stack([onp.fft.irfftn(S * fe, s=eps.shape) for S in Sp]))
