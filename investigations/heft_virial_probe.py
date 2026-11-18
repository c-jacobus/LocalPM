"""9.83 probe: (1) the default forward is unchanged by the OM_PGDL port (the 'none' model field vs slices_ph3001_mf1.npz); (2) ABSOLUTE evolved
matter statistics and P_fwd / P_Abacus with and without in-loop PGD; (3) the depth candidates at the particles: percentiles, correlations,
Gaussian-sum vs FFT. One forward configuration per process (env decides OM_PGDL)."""
import os, sys, json
from pathlib import Path
import numpy as onp
sys.argv = [sys.argv[0], "import"]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import heft_virial_profile as HV
import jax, jax.numpy as jnp
from hyppm.paint import deposit_plain
PH = "3001"; RES, BOX = HV.RES, HV.BOX; tag = os.environ.get("OM_PGDL", "") or "base"
s = jnp.asarray(onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/data_ph{PH}_cbmf2.npz")["s"].astype(onp.float64))
th = jnp.asarray([HV.OMT * HV.HT ** 2, float(HV.T3.lnA_at_sigma8(HV.OMT, HV.S8T, HV.HT)), HV.HT]); St = HV.state(s, th)
out = dict(forward=tag, mf=os.environ["OM_MF"], pgdl_a=os.environ.get("OM_PGDL_A"))
if tag == "base":
    G = jax.lax.map(lambda w: deposit_plain(jnp.mod(St["spos"], BOX), w.reshape(-1, 1), RES, BOX, worder=2, chunk_size=HV.CH), St["ops"])
    old = onp.load(HV.RUN.parent / "heft_virial" / f"slices_ph{PH}_mf1.npz"); c = old["c_none"]; g = onp.asarray(jnp.einsum("i,i...->...", jnp.asarray(c), G))
    out["gate_default_unchanged_maxrel"] = float(onp.abs(g - old["g_none"]).max() / onp.abs(old["g_none"]).max())
# matter: the real-space CIC density of the forward's particles vs Abacus's matter subsample (cosmo3_dm data_ph*_cbmf2.npz 'abacus')
Sv, vf, tb = HV.T3.pack(th); dL = jnp.fft.irfftn(jnp.fft.rfftn(s) * Sv, s=(RES,) * 3); x, _ = HV.nbody(*HV.lpt2(dL), tb)
m = onp.asarray(deposit_plain(jnp.mod(x, BOX), jnp.ones((RES ** 3, 1)), RES, BOX, worder=2, chunk_size=HV.CH)); d = m / m.mean() - 1
A = onp.load(f"/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm/data_ph{PH}_cbmf2.npz")["abacus"]; da = A / A.mean() - 1 if A.mean() > 0.5 else A
out["ABSOLUTE_matter"] = dict(sigma=float(d.std()), skew=float(((d - d.mean()) ** 3).mean() / d.std() ** 3), max=float(d.max()), frac10=float((d > 10).mean()))
out["ABSOLUTE_abacus"] = dict(sigma=float(da.std()), skew=float(((da - da.mean()) ** 3).mean() / da.std() ** 3), max=float(da.max()))
F = onp.abs(onp.fft.rfftn(d)) ** 2; Fa = onp.abs(onp.fft.rfftn(da)) ** 2; X = (onp.fft.rfftn(d) * onp.conj(onp.fft.rfftn(da))).real
out["P_ratio_r"] = {}
for lo, hi in ((0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.75)):
    sel = (HV.KM > lo) & (HV.KM <= hi); w = HV.WR[sel]
    P, Pa, Xx = (w * F[sel]).sum(), (w * Fa[sel]).sum(), (w * X[sel]).sum(); out["P_ratio_r"][f"{lo}-{hi}"] = [float(P / Pa), float(Xx / onp.sqrt(P * Pa))]
# depths
D = {"D_2": St["D"][0], "D_4": St["D"][1], "D_8": St["D"][2], "D_split_fft": St["Dsplit"], "D_split_gs": St["Dsplit_gs"], "band_fft": St["band0"], "band_gs": St["band_gs"]}
sub = slice(None, None, 61); Dn = {k: onp.asarray(v[sub]) for k, v in D.items()}
out["depth_percentiles_p50_p90_p99_p999"] = {k: [float(q) for q in onp.percentile(v, [50, 90, 99, 99.9])] for k, v in Dn.items()}
out["corr_with_D_4"] = {k: float(onp.corrcoef(v, Dn["D_4"])[0, 1]) for k, v in Dn.items()}
top = Dn["D_4"] > onp.percentile(Dn["D_4"], 90)
out["corr_with_D_4_in_top10pct"] = {k: float(onp.corrcoef(v[top], Dn["D_4"][top])[0, 1]) for k, v in Dn.items()}
out["gs_vs_fft_rel_rms"] = dict(split=float(onp.sqrt(((Dn["D_split_gs"] - Dn["D_split_fft"]) ** 2).mean() / (Dn["D_split_fft"] ** 2).mean())),
                                band=float(onp.sqrt(((Dn["band_gs"] - Dn["band_fft"]) ** 2).mean() / (Dn["band_fft"] ** 2).mean())))
print(json.dumps(out, indent=1)); json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"heft_virial_probe_{tag}_mf1.json", "w"), indent=1)
