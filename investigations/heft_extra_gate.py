"""SAMPLING_RESULTS 9.88 gate: (1) OM_HEFT_EXTRA unset reproduces the five channels; set, the first five channels are unchanged and the
extras are finite; (2) ABSOLUTE statistics of each extra operator at the truth on ph3001 (mean, rms, the collapsed fractions) -> the
coefficient prior widths; (3) a quick in-sample check: the field residual power / data at k 0.1-0.3 with and without the extras
(coefficients by weighted least squares, noise white). One process per configuration (env decides)."""
import os, sys, json, time
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "import"]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmo3 as C3
import jax, jax.numpy as jnp
M = C3.M; t0 = time.time(); T3 = C3.Theta3(); M.make_model(M.pack(M.OM_TRUE))
R = Path("/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm"); PH = "3001"
s = jnp.asarray(onp.load(R / f"s_ph{PH}_cb.npz")["s"]); th0 = T3.theta_of(M.OM_TRUE); Sv, vf, tb = T3.pack(jnp.asarray(th0))
G = onp.asarray(M.GALAXY_CH(s, Sv, vf, tb)); ex = os.environ.get("OM_HEFT_EXTRA", "")
out = dict(extra=ex, nch=int(G.shape[0]), finite=bool(onp.isfinite(G).all()))
ref = R.parent / "heft_virial" / f"heftx_gate_base_ph{PH}.npy"
if not ex:
    onp.save(ref, G[:5].astype(onp.float32))
elif ref.exists():
    b = onp.load(ref); out["first5_vs_base_maxrel"] = float(onp.abs(G[:5] - b).max() / onp.abs(b).max())
# absolute operator statistics at the particles (re-run the op construction outside the painting)
if ex:
    import hyppm.tracer.heft_local as HL
    dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=M.SHAPE); p1, p2 = M._SPLIT["fns"][1](dL); x, pi = M._SPLIT["fns"][0](p1, p2, tb); gz = tb["ini"][3]
    pev = x - M.lattice_q(x); pev = (pev - M.BOX * jnp.round(pev / M.BOX)).reshape(M.SHAPE + (3,))
    E = onp.asarray(HL.extra_operators(ex.split(","), dL * gz, p1.reshape(M.SHAPE + (3,)) * gz, p2.reshape(M.SHAPE + (3,)) * gz ** 2, pev, M.DX))
    out["ops"] = {n: dict(mean=float(e.mean()), rms=float(e.std()), p99=float(onp.percentile(e[::7], 99)), frac_gt_half=float((e > 0.5).mean())) for n, e in zip(ex.split(","), E)}
# in-sample residual: data vs sum c_i G_i, least squares over 0 < k <= 0.3 (white), c_1 fixed by nothing (all free here: a capacity check)
data = onp.load(Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_heft_fixed_a1.0177") / f"data_ph{PH}_sat_camb.npz")["data"]
km = M.kgrid(); sel = (km > 0.1) & (km <= 0.3); W = onp.full(km.shape, 2.0); W[..., 0] = 1; W[..., -1] = 1; w = W[sel]
F = onp.stack([onp.fft.rfftn(g)[sel] for g in G]); d = onp.fft.rfftn(data - data.mean())[sel]
A = onp.real(F.conj() @ (F * w).T); b = onp.real(F.conj() @ (d * w)); c = onp.linalg.solve(A, b); r = d - c @ F
out["resid_over_data_k0.1_0.3"] = float((w * abs(r) ** 2).sum() / (w * abs(d) ** 2).sum()); out["c"] = c.tolist()
print(json.dumps(out, indent=1)); json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"heft_extra_gate_{ex.replace(',', '-') or 'base'}.json", "w"), indent=1)
print(f"({time.time() - t0:.0f}s)")
