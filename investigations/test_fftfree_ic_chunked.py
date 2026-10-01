"""Gate for the chunked FFT-free ICs (fftfree_ic_chunked.py) inside the mosaic model, small mock:
 (1) forward vs the global FFT synthesis on the SAME noise: per-shell 1-r and P ratio of delta_L (chunk
     cores assembled), and window-level relative rms of delta, psi1, psi2 against the FFT windows;
 (2) adjoint vs central finite differences of L = sum_groups <t, (psi1, psi2, delta) windows> along a random
     noise direction -- the IC map is QUADRATIC (S2), so the central difference is exact up to roundoff.
 python test_fftfree_ic_chunked.py C B     (LH_NCH chunks per axis; writes results/fftfree_ic_chunked_gate.json)
"""
import os, sys, json
from pathlib import Path
import numpy as onp
os.environ["LH_IC"] = "fftfree"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax, jax.numpy as jnp


def main(C, B):
    M = LH.build(C, B)
    jax.config.update("jax_default_device", jax.devices("cpu")[0])
    shape, K = M["shape"], onp.asarray(M["G"]["K"])
    eps = jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT)
    res = dict(C=C, B=B, shape=list(shape))
    # ---- (1) forward vs the global FFT ICs
    dL_ff = onp.asarray(M["ics"](eps)[0], onp.float64)
    with jax.default_device(jax.devices()[0] if False else jax.devices("gpu")[0]):
        d_fft, p1_fft, p2_fft = (onp.asarray(v, onp.float64) for v in jax.jit(M["G"]["ics"])(jax.device_put(eps, jax.devices("gpu")[0])))
    a, b = onp.fft.rfftn(dL_ff), onp.fft.rfftn(d_fft)
    wH = onp.full(K.shape, 2.0); wH[..., 0] = 1; wH[..., -1] = 1
    rows = []
    for lo, hi in [(0, 0.025), (0.025, 0.058), (0.058, 0.133), (0.133, 0.305), (0.305, 0.701), (0.701, 1.2), (1.2, 3)]:
        mk = (K >= lo) & (K < hi) & (K > 0)
        if not mk.any():
            continue
        Pa, Pb, X = (wH * abs(a) ** 2)[mk].sum(), (wH * abs(b) ** 2)[mk].sum(), (wH * (a * b.conj()).real)[mk].sum()
        rows.append(dict(k=[lo, hi], one_minus_r=float(1 - X / onp.sqrt(Pa * Pb)), P_ratio=float(Pa / Pb)))
        print(f"  delta_L k [{lo}, {hi}): 1-r {rows[-1]['one_minus_r']:.2e}  P_ff/P_fft {rows[-1]['P_ratio']:.5f}", flush=True)
    res["delta_shells"] = rows
    # window level: first group's chunk 0 window vs the FFT field cut at the same cells
    Wg, icc = M["ic_groups"](eps)
    P1, P2, DLw = (onp.asarray(v, onp.float64) for v in Wg[0])
    L = DLw.shape[-1]
    c = (0, 0, 0)
    idx = [(c[a_] * C - B + onp.arange(L)) % shape[a_] for a_ in range(3)]
    cut = lambda f: f[..., idx[0], :, :][..., :, idx[1], :][..., :, :, idx[2]]
    ref_d = cut(d_fft)
    ref_1 = onp.moveaxis(cut(p1_fft), 0, -1).reshape(-1, 3)
    ref_2 = onp.moveaxis(cut(p2_fft), 0, -1).reshape(-1, 3)
    rel = lambda x, y: float(onp.sqrt(((x - y) ** 2).mean() / (y ** 2).mean()))
    res["window_rel_rms"] = dict(delta=rel(DLw[0], ref_d), psi1=rel(P1[0], ref_1), psi2=rel(P2[0], ref_2))
    print("  window rel rms vs FFT:", res["window_rel_rms"], flush=True)
    # k-resolved psi1 / psi2: assemble the chunk cores into global fields and compare per shell (the window
    # rms above is a real-space scalar dominated by the near-Nyquist band where the FFT-free fits end)
    groups = [[(i, j, 0) for i in range(shape[0] // C) for j in range(shape[1] // C)][g:g + 4]
              for g in range(0, (shape[0] // C) * (shape[1] // C), 4)]
    grp_all = [c for g in groups for c in g]
    glob = {1: onp.zeros((3,) + shape), 2: onp.zeros((3,) + shape)}
    ci = 0
    for (P1g, P2g, _) in Wg:
        for i in range(4):
            cx, cy, _ = grp_all[ci]; ci += 1
            for key, Pg in ((1, P1g), (2, P2g)):
                w = onp.moveaxis(onp.asarray(Pg[i]).reshape(L, L, L, 3), -1, 0)
                glob[key][:, cx * C:(cx + 1) * C, cy * C:(cy + 1) * C, :] = w[:, B:B + C, B:B + C, B:B + C]
    res["psi_shells"] = {}
    for key, ref in ((1, p1_fft), (2, p2_fft)):
        A_ = [onp.fft.rfftn(glob[key][i]) for i in range(3)]
        R_ = [onp.fft.rfftn(ref[i]) for i in range(3)]
        rr = []
        for lo, hi in [(0, 0.058), (0.058, 0.133), (0.133, 0.305), (0.305, 0.701), (0.701, 1.2), (1.2, 3)]:
            mk = (K >= lo) & (K < hi) & (K > 0)
            Pa = sum((wH * abs(x) ** 2)[mk].sum() for x in A_); Pb = sum((wH * abs(x) ** 2)[mk].sum() for x in R_)
            X = sum((wH * (x * y.conj()).real)[mk].sum() for x, y in zip(A_, R_))
            rr.append(dict(k=[lo, hi], one_minus_r=float(1 - X / onp.sqrt(Pa * Pb)), P_ratio=float(Pa / Pb)))
            print(f"  psi{key} k [{lo}, {hi}): 1-r {rr[-1]['one_minus_r']:.2e}  P_ff/P_fft {rr[-1]['P_ratio']:.5f}", flush=True)
        res["psi_shells"][f"psi{key}"] = rr
    # ---- (2) adjoint vs central FD
    keys = jax.random.split(jax.random.PRNGKey(7), 3 * len(Wg) + 1)
    T = [tuple(jax.random.normal(keys[3 * i + j], onp.shape(Wg[i][j]), LH.DT) for j in range(3)) for i in range(len(Wg))]
    loss = lambda e: sum(float(jnp.sum(jnp.asarray(w[j]) * t[j], dtype=jnp.float64)) for w, t in zip(M["ic_groups"](e)[0], T) for j in range(3))
    ge = M["ic_adjoint"](eps, [list(t) for t in T], icc)
    v = jax.random.normal(keys[-1], shape, LH.DT)
    an = float(jnp.sum(ge * v, dtype=jnp.float64))
    res["fd"] = []
    for h in (1e-1, 3e-2, 1e-2):
        fd = (loss(eps + h * v) - loss(eps - h * v)) / (2 * h)
        res["fd"].append(dict(h=h, fd=fd, adjoint=an, rel=abs(fd - an) / abs(fd)))
        print(f"  IC adjoint: FD (h={h}) {fd:.6e}  adjoint {an:.6e}  rel {abs(fd - an) / abs(fd):.2e}", flush=True)
    out = Path(__file__).resolve().parent.parent / "results" / "fftfree_ic_chunked_gate.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
