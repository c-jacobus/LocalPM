"""User's "one thing to fix regardless": `sampler_premise_forward.COSMO_KWARGS` (hardcoded
default, Eisenstein-Hu) is never patched to the real Abacus cosmology `hmc_chunked_no_bias.py`'s
own forward model actually uses -- `build_p_target_grid` reads `spf.COSMO_KWARGS` live (already
fixed for a DIFFERENT by-value-import bug), but nothing ever WRITES the real cosmology into it for
this pipeline. Per the critique: use the embedded `CLASS_power_spectrum` table in
`ic_dens_N576.asdf` directly (the REAL linear P(k) for the REAL Abacus cosmology, at
CLASS_Redshift=1.0) instead of an Eisenstein-Hu fit at a mismatched cosmology, rather than just
patching COSMO_KWARGS (E-H is itself only an approximation to a real CLASS transfer function, so
using the embedded table directly is a strictly better fix, not merely a cosmology-parameter
correction).

Rescales the z=1 table to z=0 using this SAME cosmology's OWN growth factor (`forcesplit.
growth_D`, already used by `build_forward_model` for the D_i rescale), then compares directly
against (a) the CURRENTLY-USED default-cosmology Eisenstein-Hu P_target(k) `build_p_target_grid`
uses today, and (b) `delta_ini_true_bare`'s OWN measured power (already measured directly in
`diagnose_likelihood_magnitude.py`) to see how much of the log_prior(s_true)-vs--d/2 excess this
closes."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdf

from discodj import DiscoDJ

from hyppm import forcesplit
from abacus_matched_ic_500mpc import DENS_PATH, COSMO_KWARGS as ABACUS_COSMO_KWARGS
from hyppm.inference.sampler_premise_forward import COSMO_KWARGS as DEFAULT_COSMO_KWARGS

print("=== cosmology comparison: default (used by build_p_target_grid today) vs real Abacus ===",
     flush=True)
for k in sorted(set(DEFAULT_COSMO_KWARGS) | set(ABACUS_COSMO_KWARGS)):
    dv, av = DEFAULT_COSMO_KWARGS.get(k), ABACUS_COSMO_KWARGS.get(k)
    pct = f"{100*(av-dv)/dv:+.2f}%" if isinstance(dv, (int, float)) and isinstance(av, (int, float)) \
        and dv else ""
    print(f"  {k:20s} default={dv!r:>14}  abacus={av!r:>14}  {pct}", flush=True)

with asdf.open(DENS_PATH, lazy_load=True) as af:
    tbl = af.tree["CLASS_power_spectrum"]
    k_class = onp.asarray(tbl["k (h/Mpc)"], dtype=onp.float64)
    p_class_z1 = onp.asarray(tbl["P (Mpc/h)^3"], dtype=onp.float64)
    z_class = float(af.tree["header"]["CLASS_Redshift"])
print(f"\nembedded CLASS table: {len(k_class)} points, k in [{k_class.min():.3e}, "
     f"{k_class.max():.3e}], at z={z_class}", flush=True)

cosmo = (DiscoDJ(dim=3, res=4, boxsize=2000.0, cosmo=ABACUS_COSMO_KWARGS, precision="double")
        .with_timetables().cosmo)
a_class = 1.0 / (1.0 + z_class)
D_class = float(forcesplit.growth_D(cosmo, a_class))
D_0 = float(forcesplit.growth_D(cosmo, 1.0))
growth_ratio_sq = (D_0 / D_class) ** 2
print(f"D(a={a_class:.4f}, z={z_class})={D_class:.6e}  D(a=1,z=0)={D_0:.6e}  "
     f"(D0/Dclass)^2={growth_ratio_sq:.6f}", flush=True)
p_class_z0 = p_class_z1 * growth_ratio_sq

dj_default = (DiscoDJ(dim=3, res=4, boxsize=2000.0, cosmo=DEFAULT_COSMO_KWARGS, precision="double")
             .with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu"))
p_eh_default_at_kclass = onp.asarray(dj_default.evaluate_linear_ps(1.0, jnp.asarray(k_class)))

print("\n=== P(k) at z=0: CLASS-real-Abacus vs Eisenstein-Hu-at-default-cosmology (the template "
     "build_p_target_grid uses TODAY) ===", flush=True)
mask = (k_class >= 0.005) & (k_class <= 1.0)
idx = onp.where(mask)[0][::max(1, mask.sum() // 20)]
print(f"{'k':>10} {'P_CLASS(Abacus,z=0)':>20} {'P_EH(default,z=0)':>20} {'ratio(EH/CLASS)':>16}",
     flush=True)
for i in idx:
    r = p_eh_default_at_kclass[i] / p_class_z0[i]
    print(f"{k_class[i]:10.4f} {p_class_z0[i]:20.6e} {p_eh_default_at_kclass[i]:20.6e} {r:16.4f}",
         flush=True)

# Directly-measured P(k) of delta_ini_true_bare from diagnose_likelihood_magnitude.py's own run
# (hardcoded from that script's printed table, RES_LOCAL=204, boxsize_local=708.333... Mpc/h) --
# reused here rather than re-deriving, to see which template it agrees with better.
k_meas = onp.array([0.0203, 0.0747, 0.1307, 0.1863, 0.2425, 0.2982, 0.3542, 0.4102, 0.4663, 0.5224,
                   0.5783, 0.6343, 0.6902, 0.7463, 0.8022, 0.8582])
p_meas = onp.array([1.9029e4, 9.0265e3, 3.9513e3, 2.1944e3, 1.3305e3, 9.0889e2, 6.4927e2, 4.8390e2,
                   3.7256e2, 2.9205e2, 2.3678e2, 1.9348e2, 1.5964e2, 1.3497e2, 1.1492e2, 9.9160e1])
log_p_class_at_meas = onp.interp(onp.log(k_meas), onp.log(k_class), onp.log(p_class_z0))
p_class_at_meas = onp.exp(log_p_class_at_meas)
ratio_meas_vs_class = p_meas / p_class_at_meas
log_p_eh_at_meas = onp.interp(onp.log(k_meas), onp.log(k_class), onp.log(p_eh_default_at_kclass))
p_eh_at_meas = onp.exp(log_p_eh_at_meas)
ratio_meas_vs_eh = p_meas / p_eh_at_meas
print(f"\n{'k':>10} {'P_measured':>12} {'P_CLASS(Abacus)':>16} {'ratio':>8}   "
     f"{'P_EH(default)':>14} {'ratio':>8}", flush=True)
for i in range(len(k_meas)):
    print(f"{k_meas[i]:10.4f} {p_meas[i]:12.4e} {p_class_at_meas[i]:16.4e} "
         f"{ratio_meas_vs_class[i]:8.4f}   {p_eh_at_meas[i]:14.4e} {ratio_meas_vs_eh[i]:8.4f}",
         flush=True)
print(f"\nmean(P_measured/P_CLASS_Abacus) = {ratio_meas_vs_class.mean():.4f}  (should be closer to "
     f"1.0 than the EH/default ratio if the CLASS/real-cosmology template is the better fix)",
     flush=True)
print(f"mean(P_measured/P_EH_default)   = {ratio_meas_vs_eh.mean():.4f}  (this is the number "
     f"diagnose_likelihood_magnitude.py already measured as ~1.048)", flush=True)
print("DONE", flush=True)
