"""Item 6 (Turn 3 ordering): roofline the field_subcycle inner substep kernel at res_pm=512, the
resolution that actually matters for production. Per user critique: "63.7 s over roughly 8100
substeps is ~7.8 ms/substep; minimum traffic for three 512^3 arrays is 1.6-3.2 GB... i.e. 1-2 ms on
an A100. So the inner kernel is 4-8x off roofline." This script measures both sides directly rather
than trusting the back-of-envelope: (1) actual warm ms/substep via a dedicated jit'd loop isolating
ONLY `hyperbolic.step_no_projection` (no scatter/gather/Poisson-solve in the timed region, matching
`profile_no_split_components.py`'s own established ablation technique); (2) the EXACT byte count
moved by one `step_no_projection` call, counted directly from its own array reads/writes (not
guessed), vs the A100-SXM4-40GB's actual peak HBM bandwidth (1555 GB/s, NVIDIA datasheet).
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import hyperbolic

RES_PM = 512
BOXSIZE = 1000.0
DX = BOXSIZE / RES_PM
CS = 1.0
TAU = 2.0 * CS * (2 * 3.141592653589793 / BOXSIZE)
DETA = 1e-4  # arbitrary fixed value -- timing is deta-independent (same FLOPs/bytes regardless)
N_WARMUP = 50
N_TIMED = 2000  # matches the production m_n magnitude at res_pm=512 (900-2600 range)

A100_PEAK_BW_GBPS = 1555.0  # NVIDIA A100-SXM4-40GB datasheet HBM2e peak bandwidth


def build_loop(unroll):
    def body(carry, _):
        phi, phi_prev = carry
        return hyperbolic.step_no_projection(phi, phi_prev, delta_res_projected, DX, DETA, CS, TAU), None

    def loop(phi0, phi_prev0, n):
        (phi, phi_prev), _ = jax.lax.scan(body, (phi0, phi_prev0), None, length=n, unroll=unroll)
        return phi, phi_prev

    return jax.jit(loop, static_argnums=(2,))


def main():
    global delta_res_projected
    key = jax.random.PRNGKey(0)
    shape = (RES_PM,) * 3
    phi0 = jax.random.normal(key, shape, dtype=jnp.float64) * 1e-3
    phi_prev0 = phi0 + jax.random.normal(jax.random.PRNGKey(1), shape, dtype=jnp.float64) * 1e-5
    delta_res_raw = jax.random.normal(jax.random.PRNGKey(2), shape, dtype=jnp.float64) * 0.1
    delta_res_projected = delta_res_raw - jnp.mean(delta_res_raw)

    print(f"=== Roofline: field_subcycle inner kernel (step_no_projection) at res_pm={RES_PM} ===",
         flush=True)
    print(f"array shape {shape}, float64, one-array bytes = "
         f"{RES_PM**3 * 8 / 1e9:.4f} GB", flush=True)

    # Exact byte count for ONE step_no_projection call, counted from its own definition:
    #   lphi = apply_laplacian(phi, dx) - mu^2*phi         reads: phi (1 array, mu=0 here anyway)
    #   num  = 2*phi - (..)*phi_prev + cs^2*deta^2*(lphi - delta_res_projected)
    #                                                        reads: phi, phi_prev, delta_res_projected
    #   phi_next = num / (..)                               writes: phi_next (1 array)
    # In a PERFECTLY FUSED kernel, phi is read once (reused across lphi+num), phi_prev read once,
    # delta_res_projected read once, phi_next written once: 3 reads + 1 write = 4 distinct arrays'
    # worth of unavoidable HBM traffic per substep (delta_res_projected is scan-invariant and could
    # in principle stay resident across the WHOLE scan in a fused kernel -- but XLA's lax.scan
    # re-reads it from HBM every iteration unless something like a custom Pallas kernel keeps it
    # pinned; charge it once per substep here as the conservative/actual-XLA-behavior estimate).
    one_array_bytes = RES_PM ** 3 * 8
    bytes_per_substep_fused = 4 * one_array_bytes
    print(f"exact minimum bytes/substep (3 reads + 1 write, perfectly fused, delta_res charged "
         f"every substep) = {bytes_per_substep_fused / 1e9:.4f} GB", flush=True)
    roofline_ms = bytes_per_substep_fused / (A100_PEAK_BW_GBPS * 1e9) * 1e3
    print(f"roofline time/substep at {A100_PEAK_BW_GBPS} GB/s peak = {roofline_ms:.4f} ms", flush=True)

    for unroll in (1, 8):
        loop = build_loop(unroll)
        phi, phi_prev = loop(phi0, phi_prev0, N_WARMUP)
        phi.block_until_ready()

        t0 = time.time()
        phi, phi_prev = loop(phi0, phi_prev0, N_TIMED)
        phi.block_until_ready()
        t1 = time.time()
        ms_per_substep = (t1 - t0) / N_TIMED * 1e3
        achieved_bw = bytes_per_substep_fused / ((t1 - t0) / N_TIMED) / 1e9
        frac_peak = achieved_bw / A100_PEAK_BW_GBPS
        print(f"\nunroll={unroll}: {N_TIMED} substeps in {t1 - t0:.4f}s -> "
             f"{ms_per_substep:.4f} ms/substep", flush=True)
        print(f"  vs roofline {roofline_ms:.4f} ms/substep: "
             f"{ms_per_substep / roofline_ms:.2f}x off roofline", flush=True)
        print(f"  achieved bandwidth = {achieved_bw:.1f} GB/s "
             f"({100 * frac_peak:.1f}% of A100 peak)", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
