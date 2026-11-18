"""SAMPLING_RESULTS 9.82: field-level redshift-space slices, HEFT with the deep-well LOS width vs the FoG kernels, ph3001 (a TEST box) at the true
theta and its own true phases, 9.74's corrected forward (heft_virial_env.sh). Every model is painted exactly as heft_virial_profile.py paints it
(same state, same random numbers) with the HEFT coefficients of its FIELD-LEVEL fit (results/heft_virial_grid_k0.3.json: the analytic posterior
mean on the 7 test boxes at the truth, noise from the 5 train boxes).
    python heft_virial_slices.py   -> $RUN/slices_ph3001.npz, then plot_heft_virial_slices.py"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "import"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import heft_virial_profile as HV                       # noqa: E402
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
from hyppm.paint import deposit_plain                  # noqa: E402
t0 = time.time(); PH = "3001"; RES, BOX = HV.RES, HV.BOX; MF_ = os.environ.get("OM_MF"); assert MF_ in ("1", "2"), "set OM_MF explicitly"
G_ = json.load(open(Path(__file__).resolve().parents[1] / "results" / "heft_virial_grid_k0.3.json"))["variants"]
VARS = ["none", "mix_s10_f0.2", "k951_suite", "thr_d90_a0.6"]
import os; os.environ["HV_ALLV"] = "1"; VA = dict(HV.variants()); s = jnp.asarray(onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/data_ph{PH}_cbmf2.npz")["s"].astype(onp.float64))
th = jnp.asarray([HV.OMT * HV.HT ** 2, float(HV.T3.lnA_at_sigma8(HV.OMT, HV.S8T, HV.HT)), HV.HT]); St = HV.state(s, th)
key = jax.random.PRNGKey(int(PH)); k1_, k2_ = jax.random.split(key); n = St["pL"].shape[0]
zz = jax.random.normal(k1_, (n,), jnp.float64); uu = jax.random.uniform(k2_, (n,), jnp.float64)
T = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/abacus_tracer_val/ph{PH}.npz")["T_sat"].astype(onp.float64)
Tr = onp.load(HV.RUN / f"realT_ph{PH}.npz")["T_real"].astype(onp.float64)
out = dict(data=(T / T.mean()).astype(onp.float32), data_real=(Tr / Tr.mean()).astype(onp.float32))
dep = lambda pos, w: deposit_plain(pos, w.reshape(-1, 1), RES, BOX, worder=2, chunk_size=HV.CH)
cnt = dep(jnp.mod(St["spos"], BOX), jnp.ones(n))
for vn in VARS:
    sig, fr, sp = HV.sigma_of(VA[vn], St); mask = (uu < fr).astype(jnp.float64); u = sig * zz * mask
    if vn.startswith("thr_"):                         # the smooth threshold of the cost benchmark (softplus width 5 Mpc^2): same field, finite gradient
        _, d0, a0 = VA[vn]; sig = jnp.minimum(a0 * jnp.sqrt(5.0 * jax.nn.softplus((St["D"][1] - d0) / 5.0) / 3.0), 15.0); u = sig * zz * mask
    pos = jnp.mod(sp.at[:, 2].add(u), BOX); G = jax.lax.map(lambda w: dep(pos, w), St["ops"]); m = onp.asarray(jnp.mean(G, axis=(1, 2, 3)))
    # coefficients: the field-level least-squares fit on THIS box's modes 0 < k <= 0.3 (mean-1 form, white noise), at the mesh actually used
    Fk = onp.fft.rfftn(onp.asarray(G), axes=(1, 2, 3)); Fd = onp.fft.rfftn(T / T.mean() - 1.0); sel = (HV.KM > 0) & (HV.KM <= 0.3); w = HV.WR[sel]
    B0 = Fk[0][sel] / m[0]; H = onp.stack([Fk[i][sel] - m[i] / m[0] * Fk[0][sel] for i in range(1, 5)], 1); r0 = Fd[sel] - B0
    A_ = onp.real(H.conj().T @ (H * w[:, None])); b_ = onp.real(H.conj().T @ (r0 * w)); x = onp.linalg.solve(A_, b_)
    c = onp.r_[(1.0 - m[1:] @ x) / m[0], x]; g = onp.asarray(jnp.einsum("i,i...->...", jnp.asarray(c), G)); del Fk
    sm = dep(jnp.mod(sp, BOX), (sig * mask) ** 2); out[f"g_{vn}"] = g.astype(onp.float32)
    out[f"sigrms_{vn}"] = onp.asarray(jnp.sqrt(sm / jnp.maximum(cnt, 1e-9))).astype(onp.float32)        # rms LOS width of the particles in each (real-space-ish) cell
    fr_moved = float(jnp.mean((sig * mask) > 0)); print(f"[sl] {vn}: c {onp.round(c, 3)}; field mean {g.mean():.4f}; ABSOLUTE sigma(g-1) {g.std():.3f} vs data {(T / T.mean()).std():.3f}; "
                                                       f"particles moved {fr_moved:.3f}, rms width of the moved {float(jnp.sqrt(jnp.sum((sig * mask) ** 2) / jnp.maximum(jnp.sum((sig * mask) > 0), 1))):.2f} Mpc/h", flush=True)
    out[f"c_{vn}"] = c
onp.savez(HV.RUN / f"slices_ph{PH}_mf{MF_}.npz", **out); print(f"[sl] MF {MF_} -> {HV.RUN / f'slices_ph{PH}_mf{MF_}.npz'} ({time.time() - t0:.0f}s)")
