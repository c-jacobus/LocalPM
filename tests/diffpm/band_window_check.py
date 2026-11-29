"""DIFFPM_DESIGN.md section 14 step 1b, the design number: can the IC's coarse BAND level be computed PER TILE?

With the IR level on (HYPPM_IC_IR=1) the coarse operator on the F = 4 grid is the band refit (13 poles screened 5 .. 100 Mpc/h) + the
tabulated compact kernel + the BAO kernels (51^3). Here the PRODUCTION operator (multilevel.apply_coarse_shared + baolevel.apply, Tucker
rank 12, 12 cycles) is applied (a) once on the whole periodic coarse box and (b) tile by tile: each tile's noise window = its core + a
margin of M coarse cells on every side, the operator applied PERIODICALLY ON THAT WINDOW, the core kept. The assembled fields are compared
with (a) over the WHOLE box, per k shell (power aggregated first), for delta (cd) and for the displacement (the gradient of cp), and as an
rms relative to the TOTAL field's rms (IR4's measure: 1.97 for delta, 10.2 Mpc/h for |Psi|). Also the time of one tile's window.

    HYPPM_PHYSICS=diffpm HYPPM_IC_IR=1 JAX_ENABLE_X64=1 python tests/diffpm/band_window_check.py      -> results/gate_band_window_<tag>.json
    BW_N (coarse cells per side of the box, 256 = 2 Gpc/h at the 512 tier), BW_C (tile core, 128), BW_M (margins, "16,32,48")
"""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as onp
import jax
import jax.numpy as jnp
from hyppm import physics as PH
from hyppm.ic import fftfree_ic_chunked as FIC, multilevel as ml, baolevel as bl

DX = float(os.environ.get("CH_DX", 1000.0 / 512))
N, C = int(os.environ.get("BW_N", 256)), int(os.environ.get("BW_C", 128))
MS = [int(v) for v in os.environ.get("BW_M", "16,32,48").split(",")]
F = FIC.load_fits(DX)
assert F.get("ir") is not None, "run with HYPPM_IC_IR=1 | 2 (the band-refit coarse level)"
B = F.get("bao")
assert B is not None and int(B["levels"]) == 2, "written for the 512 tier (the BAO lattice = the coarse grid)"
h_lo = 4 * DX
dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def op(y):
    cd, cp = ml.apply_coarse_shared(y, (F["cd"], F["cp"]), 12, kernel_rank=12)
    return cd + bl.apply(y, B["d"], 12), cp + bl.apply(y, B["p"], 12)


opj = jax.jit(op)
x = jnp.asarray(onp.random.default_rng(11).standard_normal((N, N, N)), dt)
t0 = time.time()
rd, rp = (onp.asarray(v, onp.float64) for v in opj(x))
t_glob = time.time() - t0
grad = lambda p: onp.stack([(onp.roll(p, -1, a) - onp.roll(p, 1, a)) / (2 * h_lo) for a in range(3)])
rpsi = grad(rp)
k1 = 2 * onp.pi * onp.fft.fftfreq(N, h_lo)
K = onp.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + (2 * onp.pi * onp.fft.rfftfreq(N, h_lo))[None, None, :] ** 2)
edges = onp.r_[onp.geomspace(2 * onp.pi / (N * h_lo) * 0.999, 0.1, 7), [0.15, 0.2, 0.3, onp.pi / h_lo]]


def shells(a, b):
    """a, b: (ncomp, N, N, N); power and cross-power summed over components and modes per shell, then the ratios."""
    fa, fb = [onp.fft.rfftn(v) for v in a], [onp.fft.rfftn(v) for v in b]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (K >= lo) & (K < hi)
        pa = sum((abs(u[s]) ** 2).sum() for u in fa); pb = sum((abs(u[s]) ** 2).sum() for u in fb)
        xc = sum((u[s] * v[s].conj()).real.sum() for u, v in zip(fa, fb))
        pe = sum((abs(u[s] - v[s]) ** 2).sum() for u, v in zip(fa, fb))
        out.append(dict(k_lo=float(lo), k_hi=float(hi), P_ratio_minus_1=float(pa / pb - 1), one_minus_r=float(1 - xc / onp.sqrt(pa * pb)), err_power=float(pe)))
    tot = sum(o["err_power"] for o in out) or 1.0
    for o in out:
        o["err_share"] = o.pop("err_power") / tot                 # this shell's share of the ERROR power (absolute, not a ratio to the band)
    return out


rec = dict(dx=DX, h_lo=h_lo, box_coarse=N, core=C, dtype=str(dt.__name__ if hasattr(dt, "__name__") else dt), spectrum=PH.spectrum_tag(DX),
           poles=int(len(F["cd"].poles)), global_first_call_s=t_glob, std_band=dict(delta=float(rd.std()), psi_rms=float(onp.sqrt((rpsi ** 2).sum(0).mean()))),
           total_rms=dict(delta=1.97, psi=10.2), margins={})
print(f"[bandwin] coarse box {N}^3 at {h_lo:.3f} Mpc/h, tiles of {C}^3; band field std delta {rd.std():.4f}, |psi| rms {rec['std_band']['psi_rms']:.3f} Mpc/h "
      f"(total: 1.97, 10.2)", flush=True)
nt = N // C
for M in MS:
    W = C + 2 * M
    ad, ap = onp.zeros((N, N, N)), onp.zeros((N, N, N))
    ts = []
    for i in range(nt):
        for j in range(nt):
            for k in range(nt):
                ix = [(onp.arange(W) + o * C - M) % N for o in (i, j, k)]
                xw = x[ix[0][:, None, None], ix[1][None, :, None], ix[2][None, None, :]]
                t0 = time.perf_counter()
                wd, wp = opj(xw)
                jax.block_until_ready((wd, wp))
                ts.append(time.perf_counter() - t0)
                sl = (slice(i * C, (i + 1) * C), slice(j * C, (j + 1) * C), slice(k * C, (k + 1) * C))
                ad[sl] = onp.asarray(wd)[M:M + C, M:M + C, M:M + C]
                ap[sl] = onp.asarray(wp)[M:M + C, M:M + C, M:M + C]
    apsi = grad(ap)
    sd, sp = shells(ad[None], rd[None]), shells(apsi, rpsi)
    e_d = float(onp.sqrt(((ad - rd) ** 2).mean())); e_p = float(onp.sqrt(((apsi - rpsi) ** 2).sum(0).mean()))
    rec["margins"][str(M)] = dict(window=W, margin_mpc=M * h_lo, time_per_window_s=float(onp.median(ts[1:]) if len(ts) > 1 else ts[0]),
                                  rms_over_total=dict(delta=e_d / 1.97, psi=e_p / 10.2), rms_over_band=dict(delta=e_d / rd.std(), psi=e_p / rec["std_band"]["psi_rms"]),
                                  delta_shells=sd, psi_shells=sp)
    print(f"[bandwin] margin {M} cells ({M * h_lo:.0f} Mpc/h), window {W}^3, {rec['margins'][str(M)]['time_per_window_s']:.3f} s per window: "
          f"error / TOTAL rms delta {e_d / 1.97:.2e}, psi {e_p / 10.2:.2e}; psi shells (k_lo: share of the error power | P-1): "
          + " ".join(f"{s['k_lo']:.3f}:{s['err_share']:.2f}|{s['P_ratio_minus_1']:+.0e}" for s in sp), flush=True)
tag = os.environ.get("BW_TAG", f"n{int(round(1000 / DX))}_N{N}_C{C}_{rec['dtype']}_ir{PH.ic_ir()}")
(REPO / "results" / f"gate_band_window_{tag}.json").write_text(json.dumps(rec, indent=1))
