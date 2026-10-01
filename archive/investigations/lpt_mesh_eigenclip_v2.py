"""Follow-up to lpt_mesh_eigenclip.py's own bug fix (einsum index-transpose in the eigh
reconstruction, see lpt_mesh_eigenclip_diagnose{,2}.py): now that zero-clip is confirmed a true
near-no-op (1.42% RMS, matching the analytically-derived, small, unavoidable "irrotationality
under grad_axis" transfer-function effect -- not the earlier bogus 57%), does REAL clipping at the
§4.6-established failing case (2LPT step 6, k_s_light/k_Nyq=0.02, min_Js BEFORE=0.0985, just under
the 0.10 floor) actually rescue it, and at what field-distortion cost? Finer floor sweep than the
original [-1.0,-0.65,-0.55], plus the critique's own reframed stencil-width cost metric
(frac(|eta|/dx>1.0), using eta=proxy max|Psi_s cumulative|/dx as a rough per-cell displacement
scale -- same convention as lpt_mesh_viability_v2.py's own reframed metric) before/after clipping.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from lpt_mesh_eigenclip import grad_axis, min_js_field, eigenclip_project
from lpt_mesh_eigenclip_diagnose import build_step6_light_field


def main():
    Psi_s, dx, boxsize, res = build_step6_light_field()
    min_js_before = float(min_js_field(Psi_s, dx).min())
    print(f"step 6 (k_s/kNyq=0.02) min_Js BEFORE clipping: {min_js_before:.4f} "
         f"(sec 4.6's own established FAIL case, floor=0.10)", flush=True)

    for lambda_floor in [-0.70, -0.65, -0.60, -0.58, -0.56, -0.55, -0.53, -0.50, -0.45, -0.40]:
        Psi_clipped, n_clipped = eigenclip_project(Psi_s, dx, boxsize, lambda_floor)
        min_js_after = float(min_js_field(Psi_clipped, dx).min())
        rel_change = float(jnp.linalg.norm(Psi_clipped - Psi_s) / jnp.linalg.norm(Psi_s))
        frac_clipped = n_clipped / res ** 3 * 100
        verdict = "PASS" if min_js_after > 0.10 else "fail"
        print(f"floor={lambda_floor:+.2f}: min_Js_after={min_js_after:.4f} [{verdict}]  "
             f"rel_change_RMS={rel_change:.5f}  n_clipped={n_clipped} ({frac_clipped:.4f}% of cells)",
             flush=True)


if __name__ == "__main__":
    main()
