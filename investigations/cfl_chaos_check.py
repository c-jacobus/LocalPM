"""Test whether the monolithic reference's cross-process divergence is generic N-body chaos
(user's argument: the damped-telegraph field solver is provably contractive, |g|^2 =
(1-tau*deta/2)/(1+tau*deta/2) < 1, so it cannot be the amplifier of floating-point noise -- the
amplification must be genuine nonlinear gravitational chaos, universal to any N-body code) rather
than a CFL-margin artifact specific to this architecture (RESULTS.md/CLAUDE.md's prior, likely
mis-attributed, characterization).

Test: run the monolithic reference TWICE in FRESH, SEPARATE processes (same seed, same code --
this script is invoked twice via separate `python3` calls, not twice within one process, since
same-process repeatability was already shown to be ~1e-14/deterministic). If the divergence here
is the same order of magnitude as what was seen when comparing the original vs checkpointed-
refactored tiled pipeline (~1e-5 to 1e-7 absolute, depending on run), that supports "this is
generic chaos," not a field-solver stability defect.
"""
import sys
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
import buffer_width_test as bwt


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    pos_super = onp.asarray(pos_super)
    onp.save(f"/scratch/users/jacobus/hyppm_runs/cfl_chaos_check_{tag}.npy", pos_super)
    print(f"[{tag}] saved pos_super: shape={pos_super.shape} std={pos_super.std():.6f} "
          f"max={onp.max(onp.abs(pos_super)):.6f}")


if __name__ == "__main__":
    main()
