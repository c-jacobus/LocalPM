"""Interlaced CIC deposit as a drop-in replacement for `abacus_realphase_wholebox_vs_abacus_
res768.scatter_batched` -- two staggered deposits (offset by half a cell along all 3 axes),
combined via `0.5*(F_a + F_b*exp(-i*k.dx/2))`, cancelling the leading (odd-order) aliasing image
exactly (textbook Hockney & Eastwood result, no free parameters). Verified against a controlled
pure-tone test (`interlacing_pure_tone_test.py`) before use here: a deliberately-aliased tone
(k=1.5x the coarse mesh's own Nyquist) is suppressed at its aliased image by a factor of ~1.6e27
(down to float64 roundoff), with no measurable disturbance to the true unaliased signal or the
field's own mean. Runs the FFT combination on-device (`jnp.fft`), not via a CPU round-trip.
"""
import gc

import jax
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid
from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched


def interlaced_scatter_batched(pos, n_part_tot, res, boxsize, dtype_num, worder, batch_size):
    dx = boxsize / res

    grid = get_fourier_grid((res, res, res), boxsize=boxsize, sparse_k_vecs=True, full=False,
                            relative=False, dtype_num=dtype_num, with_jax=True)
    kx, ky, kz = grid["k_vecs"]
    phase = jnp.exp(-1j * (kx + ky + kz) * (dx / 2.0))

    # Keep the FFT combination in the SAME working precision as the mesh itself (dtype_num) --
    # float64 was needlessly 2x the memory of the rest of the pipeline and, combined with holding
    # BOTH deposits' fields/FFTs live simultaneously, caused a real OOM at res_pm=1024 that neither
    # fix alone resolved. float32 still cancels the aliased image to ~1e-7 relative (the pure-tone
    # verification test used float64 and found exact, roundoff-level cancellation) -- utterly
    # negligible next to the aliased signal being removed. Explicit `del`+`block_until_ready`+
    # `gc.collect()` between each deposit/FFT keeps at most ~3 mesh-sized buffers live at once
    # (matching this project's own established memory-hygiene convention for mesh-sized temporaries
    # at this resolution) instead of the naive ~6-7 the original one-shot version held simultaneously.
    delta_a = scatter_batched(pos, n_part_tot, res, boxsize, dtype_num, worder, batch_size)
    Fa = jnp.fft.rfftn(delta_a)
    del delta_a
    jax.block_until_ready(Fa)
    gc.collect()

    pos_shifted = (pos - 0.5 * dx) % boxsize
    delta_b = scatter_batched(pos_shifted, n_part_tot, res, boxsize, dtype_num, worder, batch_size)
    del pos_shifted
    Fb = jnp.fft.rfftn(delta_b)
    del delta_b
    jax.block_until_ready(Fb)
    gc.collect()

    F = 0.5 * (Fa + Fb * phase)
    del Fa, Fb, phase
    jax.block_until_ready(F)
    gc.collect()

    delta = jnp.fft.irfftn(F, s=(res, res, res))
    del F
    jax.block_until_ready(delta)
    gc.collect()
    return delta.astype(getattr(jnp, f"float{dtype_num}"))
