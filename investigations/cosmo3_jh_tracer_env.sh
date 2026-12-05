# SAMPLING_RESULTS 9.183 (user, 2026-12-03): a DENSE LINEAR-LAGRANGIAN-BIAS TRACER instead of delta_m as the data of the joint HMC. Source after cosmo3_jh128_env.sh.
# Model = the advected constant channel + b x the advected Lagrangian delta_L channel (HEFT channels 0 and 1; real space, no FoG: MU_DM=1 stays on), 128^3 / 500 Mpc/h,
# 2x force mesh, pyramid level 2. Noise = WHITE shot noise 1 / n (no K2 term): the tracer is a Poisson sample, n = TR_NBAR (Mpc/h)^-3 (default 0.05).
#   TR_B=<b>        the tracer's Lagrangian bias (default 0.5)
#   TR_FREE=1       b sampled with theta (flat in [TR_B - 0.4, TR_B + 0.4]); otherwise held at TR_B
#   TR_POISSON=1    self-mock = Poisson counts of n V tracers with mean ~ the model density (heteroscedastic), else Gaussian white noise at 1 / n
# No P(k) prior / P(k) start draws here (those samples belong to the DM-only K2 likelihood): flat prior in the box.
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_env.sh
unset MU_J_PKPOST MU_J_PKPRIOR OM_NOISE_K2
export TR_B=${TR_B:-0.5} TR_NBAR=${TR_NBAR:-0.05}
export OM_NBAR=$TR_NBAR MU_P0=0.14302696453119998,3.0366466285505247,0.6736,$TR_B,0,0,0
if [ "${TR_FREE:-0}" = 1 ]; then
  export MU_FREE=0,1,2,3 MU_J_SD=0.0017,0.02,0.006,0.02 MU_J_BOX="0.115,2.6,0.56,$(python -c "print($TR_B - 0.4)");0.175,3.5,0.80,$(python -c "print($TR_B + 0.4)")"
else
  export MU_FREE=0,1,2
fi
[ "${TR_POISSON:-0}" = 1 ] && export MU_J_POISSON=$(python -c "print($TR_NBAR * 500.0 ** 3)")
echo "[tracer env] b $TR_B (free ${TR_FREE:-0}) nbar $OM_NBAR poisson ${MU_J_POISSON:-off} MU_FREE $MU_FREE"
# 9.185 TR_POISLIK=1: the exact Poisson pair -- mock = raw Poisson counts (no window, no renormalisation), likelihood = Poisson in block cells of 2^level fine cells
if [ "${TR_POISLIK:-0}" = 1 ]; then export MU_J_POISSON=$(python -c "print($TR_NBAR * 500.0 ** 3)") MU_J_POISSON_RAW=1 MU_J_POISLIK=1; echo "[tracer env] POISSON likelihood on block counts"; fi
