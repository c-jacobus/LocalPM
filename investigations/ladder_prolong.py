"""DESIGN_ladder_and_painting.md sec 3.2: exact Fourier prolongation between ladder rungs.

The state variable is the WHITENED white-noise field in Fourier space, so the coarse solution
space is a linear SUBSPACE of the fine one -- prolongation is zero-padding, not interpolation,
and restriction is its adjoint (truncation).

The design states the invariant as "|s_fine|^2 after prolongation equals |s_coarse|^2 mode-for-
mode" and "scale by (N_fine/N_coarse)^3 if the FFT convention is unnormalized". Both are true,
of DIFFERENT variables, and conflating them is the trap:

  * in the WHITENED variable `x_hat` (`heft_prior.build_whitening_heft`), prolongation is the
    IDENTITY on matching modes -- no scale factor at all. Reason: `x_hat_k = s_hat_k *
    sqrt(weight/(P_lin(k) * res^6/L^3))`, and for one physical field `s_hat` (an UNNORMALIZED
    `rfftn`) grows as `res^3`, so the two `res^3` factors cancel exactly. This is what makes the
    whitened prior mode-for-mode identical at both resolutions, which is the property sec 3.2
    actually needs.
  * in any UNNORMALIZED rfft of a physical field (`s_hat`, or a deposited density), the
    `(N_f/N_c)^3` factor IS required. `prolong_field_rfft` carries it; `prolong_whitened` does not.

Both traps in sec 3.2 are handled: the coarse Nyquist planes (axes 0/1 index `Nc/2`, axis 2 index
`Nc/2`) are DROPPED, never embedded -- they are real-valued folded pairs of fine-grid modes and
embedding them injects a mode with the wrong phase -- and newly-introduced fine modes are left at
ZERO, which is the conditional mode given the coarse solution and the correct warm start.
"""
import numpy as onp
import jax.numpy as jnp


def _blocks(nc, nf):
    """Index blocks of the coarse rfft array that survive, and where they land on the fine grid.

    Frequencies kept: `f_x, f_y in (-Nc/2, Nc/2)` and `f_z in [0, Nc/2)` -- i.e. everything
    except the coarse Nyquist planes. The kept set is closed under `k -> -k`, so a
    Hermitian-valid coarse array prolongs to a Hermitian-valid fine one."""
    h = nc // 2
    lo = slice(0, h)                 # frequencies 0 .. h-1
    hi_c = slice(h + 1, nc)          # frequencies -(h-1) .. -1, coarse indexing
    hi_f = slice(nf - h + 1, nf)     # the same frequencies, fine indexing
    return h, lo, hi_c, hi_f


def prolong_whitened(x_c, nf):
    """Coarse whitened rfft -> fine whitened rfft. Identity on shared modes, zeros elsewhere."""
    nc = x_c.shape[0]
    if nc == nf:
        return x_c
    h, lo, hi_c, hi_f = _blocks(nc, nf)
    x_f = jnp.zeros((nf, nf, nf // 2 + 1), dtype=x_c.dtype)
    for (a_f, a_c) in ((lo, lo), (hi_f, hi_c)):
        for (b_f, b_c) in ((lo, lo), (hi_f, hi_c)):
            x_f = x_f.at[a_f, b_f, :h].set(x_c[a_c, b_c, :h])
    return x_f


def restrict_whitened(x_f, nc):
    """Fine -> coarse. Truncation, the exact adjoint of `prolong_whitened`."""
    nf = x_f.shape[0]
    if nc == nf:
        return x_f
    h, lo, hi_c, hi_f = _blocks(nc, nf)
    x_c = jnp.zeros((nc, nc, nc // 2 + 1), dtype=x_f.dtype)
    for (a_f, a_c) in ((lo, lo), (hi_f, hi_c)):
        for (b_f, b_c) in ((lo, lo), (hi_f, hi_c)):
            x_c = x_c.at[a_c, b_c, :h].set(x_f[a_f, b_f, :h])
    return x_c


def prolong_field_rfft(d_c, nf):
    """Unnormalized rfft of a PHYSICAL field, coarse -> fine. Carries `(N_f/N_c)^3`."""
    nc = d_c.shape[0]
    return prolong_whitened(d_c, nf) * (float(nf) / float(nc)) ** 3


def restrict_field_rfft(d_f, nc):
    """Unnormalized rfft of a PHYSICAL field, fine -> coarse. Carries `(N_c/N_f)^3`."""
    nf = d_f.shape[0]
    return restrict_whitened(d_f, nc) * (float(nc) / float(nf)) ** 3


def upsample_slice(img, n_out):
    """Display-only: band-limited 2D upsample of a coarse slice, for side-by-side rendering.
    NOT used anywhere in the inference -- the animation deliberately shows native coarse pixels."""
    n = img.shape[0]
    f = onp.fft.rfft2(img)
    out = onp.zeros((n_out, n_out // 2 + 1), dtype=complex)
    h = n // 2
    out[:h, :h] = f[:h, :h]
    out[n_out - h + 1:, :h] = f[h + 1:, :h]
    return onp.fft.irfft2(out, s=(n_out, n_out)) * (n_out / n) ** 2
