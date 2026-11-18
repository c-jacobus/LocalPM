"""The field RESPONSE to a large-scale perturbation of the noise, per long-range mode (2026-10-15). The smooth-direction FD
check (gate_lc_grad_fd_smooth.py) showed the lptbc and global models' directional derivatives differ by ~6% while their
forward fields agree to 1e-4. Measure dg = [g(eps + h v) - g(eps - h v)] / 2h (galaxy) and dm (matter) for each mode
(same eps, v, h as that check's direction 0), saved per mode; `compare` contrasts the two per k shell.
    LH_LR=global python lptbc_response_check.py run ; LH_LR=lptbc python lptbc_response_check.py run ;
    python lptbc_response_check.py compare -> results/lptbc_response_check.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp

OUT = Path("/pscratch/sd/c/cjacobus/hyppm_runs/speed_gate")
R_S, H = 30.0, 0.1
DX = 1000.0 / 512


def smooth_natural(seed, shape):
    x = onp.random.default_rng(seed).standard_normal(shape)
    k = [2 * onp.pi * onp.fft.fftfreq(n, DX) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], DX)]
    K2 = k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2
    return onp.fft.irfftn(onp.fft.rfftn(x) * onp.exp(-0.5 * K2 * R_S ** 2), s=shape).astype(onp.float32)


if sys.argv[1] == "run":
    from hyppm.lightcone import lightcone_hmc_mosaic as LH
    import jax
    import jax.numpy as jnp
    Mdl = LH.build(int(os.environ.get("GATE_C", 256)), 32)
    shape = Mdl["shape"]
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
    v = jnp.asarray(smooth_natural(10, shape))
    gp, mp = (onp.asarray(a, onp.float64) for a in Mdl["forward"](eps + H * v))
    gm, mm = (onp.asarray(a, onp.float64) for a in Mdl["forward"](eps - H * v))
    onp.savez(OUT / f"response_{LH.LR_MODE}.npz", dg=((gp - gm) / (2 * H)).astype(onp.float32),
              dm=((mp - mm) / (2 * H)).astype(onp.float32), g0=(0.5 * (gp + gm)).astype(onp.float32))
    print("saved", LH.LR_MODE, flush=True)
else:
    A, Bz = (onp.load(OUT / f"response_{m}.npz") for m in ("lptbc", "global"))
    shape = A["dg"].shape
    k = [2 * onp.pi * onp.fft.fftfreq(n, DX) for n in shape[:-1]] + [2 * onp.pi * onp.fft.rfftfreq(shape[-1], DX)]
    K = onp.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1.0; wH[..., -1] = 1.0
    edges = [0.0, 0.0126, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
    rec = {}
    for f in ("dg", "dm", "g0"):
        a, b = onp.fft.rfftn(A[f].astype(onp.float64)), onp.fft.rfftn(Bz[f].astype(onp.float64))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (K >= lo) & (K < hi)
            Pa, Pb, X = (wH * abs(a) ** 2)[s].sum(), (wH * abs(b) ** 2)[s].sum(), (wH * (a * b.conj()).real)[s].sum()
            rows.append(dict(k_lo=lo, k_hi=hi, n_modes=int(s.sum()), P_ratio_minus_1=float(Pa / Pb - 1),
                             one_minus_r=float(1 - X / onp.sqrt(Pa * Pb)), frac_of_total_power=float(Pb / (wH * abs(b) ** 2).sum())))
        rec[f] = rows
        print(f, " ".join(f"[{r['k_lo']:.3f}-{r['k_hi']:.2f} n{r['n_modes']}] P-1 {r['P_ratio_minus_1']:+.2e} 1-r {r['one_minus_r']:.1e} "
                          f"(share {r['frac_of_total_power']:.2f})" for r in rows), flush=True)
    (Path(__file__).resolve().parents[1] / "results" / "lptbc_response_check.json").write_text(json.dumps(rec, indent=1))
