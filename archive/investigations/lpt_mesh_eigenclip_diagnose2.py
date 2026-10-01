"""Follow-up to lpt_mesh_eigenclip_diagnose.py: the hand-derived closed-form transfer function
(Psi_clipped = Psi_parallel + 0.5*Psi_perp, predicted rel_change=1.4%) did NOT match the actual
eigenclip_project's own zero-clip output (57.18%, matching sec 4.8 exactly) -- the two aren't just
different in magnitude, `diff_pred_vs_actual` (57.2%) is as large as `rel_change` itself, meaning
the prediction is essentially uncorrelated with the actual transfer, not just quantitatively off.
Isolates WHERE the derivation and the code diverge: (1) build H directly from grad_axis (skip eigh
entirely) and push it through the SAME div+matched-Poisson-solve code the real pipeline uses --
does that alone reproduce ~57%, or does it match my 1.4% closed form? (2) separately, check
H_prime (post reconstruction, zero clip) against literal H directly, to see whether eigh's own
round-trip is itself the extra, undiagnosed effect.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.grids import get_fourier_grid

from lpt_mesh_eigenclip import grad_axis
from lpt_mesh_eigenclip_diagnose import build_step6_light_field


def main():
    Psi_s, dx, boxsize, res = build_step6_light_field()

    # --- (1) raw H (no eigh at all), pushed through the exact same div+solve code -------------
    M = jnp.stack([jnp.stack([grad_axis(Psi_s[..., i], dx, a) for a in range(3)], axis=-1)
                  for i in range(3)], axis=-2)  # M[...,i,a]
    H = 0.5 * (M + jnp.swapaxes(M, -1, -2))

    source = jnp.zeros((res, res, res, 3), dtype=jnp.float64)
    for i in range(3):
        div_i = sum(grad_axis(H[..., i, j], dx, j) for j in range(3))
        source = source.at[..., i].set(div_i)

    k_vecs = get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=False)["k_vecs"]
    lambda_matched = -(1.0 / dx ** 2) * onp.asarray(sum(onp.sin(kv * dx) ** 2 for kv in k_vecs))
    eps = 1e-8 * float(onp.max(onp.abs(lambda_matched)))
    small_mode = onp.abs(lambda_matched) < eps
    lambda_safe = onp.where(small_mode, 1.0, lambda_matched)

    comps = []
    for i in range(3):
        fsource = jnp.fft.rfftn(source[..., i])
        fpsi = jnp.where(jnp.asarray(small_mode), 0.0, fsource * (1.0 / lambda_safe))
        fpsi = fpsi.at[0, 0, 0].set(0.0)
        comps.append(jnp.fft.irfftn(fpsi, s=(res, res, res)))
    Psi_raw_pipeline = jnp.stack(comps, axis=-1)

    rel_change_raw = float(jnp.linalg.norm(Psi_raw_pipeline - Psi_s) / jnp.linalg.norm(Psi_s))
    print(f"raw-H (no eigh) pipeline vs Psi_s: rel_change_RMS = {rel_change_raw:.4f}  "
         f"(compare: actual eigenclip_project zero-clip = 0.5718; my closed-form pred = 0.0142)",
         flush=True)

    # --- (2) does eigh reconstruct H exactly at zero clip? --------------------------------------
    H_np = onp.asarray(H)
    w, v = onp.linalg.eigh(H_np)
    print(f"eigenvalue range: [{w.min():.4f}, {w.max():.4f}]", flush=True)
    H_prime = onp.einsum("...ki,...k,...kj->...ij", v, w, v)  # NO clipping at all -- w unmodified
    rel_H_diff = float(onp.linalg.norm(H_prime - H_np) / onp.linalg.norm(H_np))
    print(f"H_prime (eigh reconstruction, zero clip) vs literal H: rel_diff = {rel_H_diff:.2e}  "
         f"(should be ~1e-14 if eigh round-trips H exactly)", flush=True)

    # --- (3) is my closed-form (s_parallel/s_perp) formula even self-consistent with (1)? -------
    from lpt_mesh_eigenclip_diagnose import predicted_transfer
    Psi_pred, frac_perp = predicted_transfer(Psi_s, dx, boxsize)
    rel_pred_vs_raw = float(jnp.linalg.norm(Psi_pred - Psi_raw_pipeline) / jnp.linalg.norm(Psi_s))
    print(f"closed-form prediction vs raw-H (no-eigh) pipeline output: rel_diff = {rel_pred_vs_raw:.2e}  "
         f"(should be ~machine precision if the hand derivation is correct)", flush=True)


if __name__ == "__main__":
    main()
