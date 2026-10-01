"""D5 (Phase 2, flagged but never run per §7's own honest scoping) -- per direct critique: "the
cheapest decisive test in the whole branch." Measures deposit + offset-gather wall time and BYTES
against `scatter`/`gather` at a MATCHED configuration (same res, same n_part, same underlying
`discodj.core.scatter_and_gather` functions), at res=48 where §7 already showed max|eta|/dx=0.842
(the D1 gate's own established config: k_s_frac=0.30, fiducial cosmology, z=0).

The design brief's own case for a cost saving (sec 3.2) is that the V1 deposit's own displacement
`eta` is SMALL and co-indexed (`|eta|<<dx`), unlike a normal particle's own large, arbitrary
displacement -- the hoped-for saving is a "fixed, co-indexed, narrow stencil -- no search, no sort,
no atomics, coalesced access" that could in principle be cheaper than scattering/gathering at an
ARBITRARY continuous position. This test checks whether that hope is realized by the EXISTING,
general-purpose `discodj.scatter`/`gather` (the same functions this whole branch already reuses
unmodified) -- i.e. does depositing/gathering at a SMALL offset `s=q+eta` cost measurably less than
depositing/gathering at a LARGE, arbitrary displacement (matching what production's own particles
actually do), when both go through the IDENTICAL underlying CIC kernel/implementation?

Wall time: warm (JIT-compiled, repeated calls, first call discarded). Bytes: `jax.jit(fn).lower().
compile().memory_analysis()`, this project's own already-established profiling technique
(CLAUDE.md's own "twenty-sixth session" and others).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter as discodj_scatter, gather as discodj_gather

from hyppm.ic.local_2lpt import fft_2lpt
from hyppm import forcesplit

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, build_delta_ini_fiducial, lowpass_filter
from lpt_mesh_deposit import build_eta_vector, K_S_FRAC_TARGET
from discodj.core.grids import get_fourier_grid

RES = 48
BOXSIZE = RES * (1000.0 / 48.0)  # matches DX_TARGET convention from lpt_mesh_deposit.py
DX = BOXSIZE / RES


def bytes_of(fn, *args):
    lowered = jax.jit(fn).lower(*args)
    compiled = lowered.compile()
    analysis = compiled.memory_analysis()
    return analysis


def time_warm(fn, *args, n_repeat=10):
    out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(n_repeat):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.time() - t0) / n_repeat


def main():
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=0)
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    D_end = float(forcesplit.growth_D(dj_cosmo.cosmo, 1.0))
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, 1.0))

    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    k_vecs = get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    kmag = jnp.asarray(onp.sqrt(sum(k ** 2 for k in onp.broadcast_arrays(*k_vecs))))
    k_nyq = onp.pi / DX
    k_s = K_S_FRAC_TARGET * k_nyq

    eta, Psi_s, Js = build_eta_vector(psi_1, psi_2_ex, D_end, E_end, k_s, DX, kmag, RES)
    Psi_full = D_end * psi_1 + E_end * psi_2_ex

    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q_grid = jnp.asarray(onp.stack([qx, qy, qz], axis=-1))
    n_part = RES ** 3

    s_pos_small = jnp.mod(q_grid + eta, BOXSIZE).reshape(-1, 3)      # THIS branch's V1 offset (small eta)
    s_pos_large = jnp.mod(q_grid + Psi_full, BOXSIZE).reshape(-1, 3)  # production-like (large, arbitrary displacement)
    print(f"max|eta|/dx = {float(jnp.max(jnp.linalg.norm(eta, axis=-1))/DX):.4f}  "
         f"max|Psi_full|/dx = {float(jnp.max(jnp.linalg.norm(Psi_full.reshape(-1,3), axis=-1)))/DX:.4f}",
         flush=True)

    ones_w = jnp.ones((n_part, 1))

    def scatter_fn(pos):
        mesh0 = jnp.zeros((RES, RES, RES), dtype=jnp.float64)
        return discodj_scatter(mesh0, pos, n_part, RES, BOXSIZE, dtype_num=64, weight=ones_w, worder=2)

    field_component = jnp.asarray(onp.random.default_rng(0).normal(size=(RES, RES, RES)))

    def gather_fn(pos):
        return jnp.stack([discodj_gather(field_component, pos, n_part_tot=n_part, res=RES,
                                        boxsize=BOXSIZE, dtype_num=64, worder=2) for _ in range(3)], axis=-1)

    print("\n=== Wall time (warm, 10-call average) ===", flush=True)
    t_scatter_small = time_warm(scatter_fn, s_pos_small)
    t_scatter_large = time_warm(scatter_fn, s_pos_large)
    t_gather_small = time_warm(gather_fn, s_pos_small)
    t_gather_large = time_warm(gather_fn, s_pos_large)
    print(f"  scatter (small eta, V1):    {t_scatter_small*1e3:.4f} ms", flush=True)
    print(f"  scatter (large disp, prod): {t_scatter_large*1e3:.4f} ms", flush=True)
    print(f"  gather  (small eta, V1):    {t_gather_small*1e3:.4f} ms", flush=True)
    print(f"  gather  (large disp, prod): {t_gather_large*1e3:.4f} ms", flush=True)
    print(f"  ratio scatter (small/large): {t_scatter_small/t_scatter_large:.4f}", flush=True)
    print(f"  ratio gather  (small/large): {t_gather_small/t_gather_large:.4f}", flush=True)

    print("\n=== Compiled memory footprint (jax memory_analysis) ===", flush=True)
    an_scatter_small = bytes_of(scatter_fn, s_pos_small)
    an_scatter_large = bytes_of(scatter_fn, s_pos_large)
    an_gather_small = bytes_of(gather_fn, s_pos_small)
    an_gather_large = bytes_of(gather_fn, s_pos_large)
    for label, an in [("scatter small-eta", an_scatter_small), ("scatter large-disp", an_scatter_large),
                      ("gather small-eta", an_gather_small), ("gather large-disp", an_gather_large)]:
        print(f"  {label}: temp_size_in_bytes={an.temp_size_in_bytes/1e6:.3f} MB  "
             f"argument_size_in_bytes={an.argument_size_in_bytes/1e6:.3f} MB  "
             f"output_size_in_bytes={an.output_size_in_bytes/1e6:.3f} MB", flush=True)


if __name__ == "__main__":
    main()
