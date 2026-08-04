"""Gate A -- operator spectrum (DESIGN.md sec 6).

Assemble L densely at 8^3 and 16^3. Assert ||L - L^T||_inf < 1e-12 and
max lambda(L) <= 1e-12. Verify lambda_min ~= -12/dx^2.

Expected: passes trivially -- this gate exists to catch an indexing or wrap
bug, not because the mathematics is in doubt. If it fails, the stencil is
wrong. Do not proceed to Gate B until this is a committed PASS.
"""
import json
import os
from pathlib import Path

import numpy as onp
import pytest

from hyppm.operators import assemble_dense, lambda_max

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))
DX = 1000.0 / 130  # fiducial mesh spacing (DESIGN.md sec 5: boxsize 1000 h^-1 Mpc, N_phi ~ 130)


@pytest.mark.parametrize("n", [8, 16])
def test_operator_spectrum(n):
    L = assemble_dense(n, DX, dim=3)

    asymmetry = onp.max(onp.abs(L - L.T))
    eigvals = onp.linalg.eigvalsh(L)
    lam_max = eigvals.max()
    lam_min = eigvals.min()
    lam_max_analytic = lambda_max(DX)

    result = {
        "gate": "A", "n": n, "dx": DX,
        "asymmetry_inf_norm": float(asymmetry),
        "lambda_max": float(lam_max),
        "lambda_min": float(lam_min),
        "lambda_max_analytic": float(lam_max_analytic),
        "lambda_min_analytic": float(-lam_max_analytic),
    }

    passed = (asymmetry < 1e-12) and (lam_max <= 1e-12) and onp.isclose(lam_min, -lam_max_analytic, rtol=1e-6)
    result["pass"] = bool(passed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"gate_a_n{n}.json", "w") as f:
        json.dump(result, f, indent=2)

    assert asymmetry < 1e-12, f"L is not symmetric: max|L-L^T| = {asymmetry}"
    assert lam_max <= 1e-12, f"L has a positive eigenvalue: max lambda = {lam_max}"
    assert onp.isclose(lam_min, -lam_max_analytic, rtol=1e-6), (
        f"lambda_min = {lam_min}, expected ~= {-lam_max_analytic} (=-12/dx^2)")
