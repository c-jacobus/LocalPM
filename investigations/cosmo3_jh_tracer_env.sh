# SAMPLING_RESULTS 9.183 (user, 2026-12-03): a DENSE LINEAR-LAGRANGIAN-BIAS TRACER instead of delta_m as the data of the joint HMC. Source after cosmo3_jh128_env.sh.
# Model = the advected constant channel + b x the advected Lagrangian delta_L channel (HEFT channels 0 and 1; real space, no FoG: MU_DM=1 stays on), 128^3 / 500 Mpc/h,
# 2x force mesh, pyramid level 2. Noise = WHITE shot noise 1 / n (no K2 term): the tracer is a Poisson sample, n = TR_NBAR (Mpc/h)^-3 (default 0.05).
#   TR_B=<b>        the tracer's Lagrangian bias (default 0.5)
#   TR_FREE=1       b sampled with theta (flat in [TR_B - 0.4, TR_B + 0.4]); otherwise held at TR_B
#   TR_POISSON=1    self-mock = Poisson counts of n V tracers with mean ~ the model density (heteroscedastic), else Gaussian white noise at 1 / n
# No P(k) prior / P(k) start draws here (those samples belong to the DM-only K2 likelihood): flat prior in the box.
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_env.sh
unset MU_J_PKPOST MU_J_PKPRIOR OM_NOISE_K2
# DEFAULTS since 2026-12-04 (user: "from now on target 10^-3 and the Poisson pair unless stated otherwise"; SAMPLING_RESULTS 9.186): n = 1e-3, b = 0.3 SAMPLED in a fixed
# box TR_BBOX (not centred on the truth), raw Poisson counts + the Poisson block-count likelihood. The old set-up: TR_NBAR=0.05 TR_POISLIK=0 [TR_POISSON=1] [TR_FREE=0].
# TR_LEV = the likelihood level (default 2 = 15.6 Mpc/h cells). The Gauss-Newton Fisher (MU_J_RESP / MU_J_FISH) is Gaussian: run it with TR_POISLIK=0.
export TR_B=${TR_B:-0.3} TR_NBAR=${TR_NBAR:-0.001} TR_FREE=${TR_FREE:-1} TR_POISLIK=${TR_POISLIK:-1} TR_BBOX=${TR_BBOX:-0.0,0.7}
[ -n "${TR_LEV:-}" ] && export OM_LIK_GPYR=$TR_LEV
export OM_NBAR=$TR_NBAR MU_P0=0.14302696453119998,3.0366466285505247,0.6736,$TR_B,0,0,0
if [ "${TR_FREE:-0}" = 1 ]; then
  export MU_FREE=0,1,2,3 MU_J_SD=0.0017,0.02,0.006,0.02 MU_J_BOX="0.115,2.6,0.56,${TR_BBOX%,*};0.175,3.5,0.80,${TR_BBOX#*,}"
else
  export MU_FREE=0,1,2
fi
[ "${TR_POISSON:-0}" = 1 ] && export MU_J_POISSON=$(python -c "print($TR_NBAR * 500.0 ** 3)")
echo "[tracer env] b $TR_B (free ${TR_FREE:-0}) nbar $OM_NBAR poisson ${MU_J_POISSON:-off} MU_FREE $MU_FREE"
# 9.185 TR_POISLIK=1: the exact Poisson pair -- mock = raw Poisson counts (no window, no renormalisation), likelihood = Poisson in block cells of 2^level fine cells
if [ "${TR_POISLIK:-0}" = 1 ]; then export MU_J_POISSON=$(python -c "print($TR_NBAR * 500.0 ** 3)") MU_J_POISSON_RAW=1 MU_J_POISLIK=1; echo "[tracer env] POISSON likelihood on block counts"; fi
