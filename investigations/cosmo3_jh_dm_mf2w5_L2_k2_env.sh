# SAMPLING_RESULTS 9.174 (prescription of 9.173): the DM-only 2x-mesh level-2 (15.6 Mpc/h) joint HMC with the RECALIBRATED noise model
# N(k) = (1 + c L(k)) / n  (abacus_noise_calibration.py -> noise_k2_mf2.json), self-mocks drawn with the same noise. Source after cosmo3_jh128_env.sh (XENV).
#   K2_KERNEL=<option>   the coarse-grid field-correction kernel HELD at its box-calibrated values (Abacus data only; pm_field_correction_coarse.py), e.g. lap_lap2
#   K2_S8POW=<p>         that kernel's amplitude scaled as (sigma_8(theta) / 0.8079)^p  (cosmology-dependent kernel: an ansatz, one test run)
# The sampler's response MAPs and masses depend on the likelihood: a run directory made under another noise model must NOT be continued with this file.
export MU_J_TMOVE_T0=${MU_J_TMOVE_T0:-300}             # cosmology-only moves from trajectory 300 (150 let theta chase unequilibrated phases, 9.169)
source /global/u1/c/cjacobus/LocalPM/investigations/cosmo3_jh_dm_mf2w5_L2_env.sh
_D=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_sbi_dm128
export OM_NBAR=$(python -c "import json; print(json.load(open('$_D/noise_k2_mf2.json'))['L2']['nbar'])") OM_NOISE_K2=$(python -c "import json; print(json.load(open('$_D/noise_k2_mf2.json'))['L2']['c'])")
[ -n "${K2_KERNEL:-}" ] && export OM_MODEL_CORR=$_D/corr_coarse_mf2.json:L2:$K2_KERNEL OM_MODEL_CORR_MODE=fixed
[ -n "${K2_S8POW:-}" ] && export OM_MODEL_CORR_S8POW=$K2_S8POW
echo "[k2 env] OM_NBAR $OM_NBAR OM_NOISE_K2 $OM_NOISE_K2 kernel ${K2_KERNEL:-none} s8 power ${K2_S8POW:-0} moves from trajectory $MU_J_TMOVE_T0"
# 9.175 (2026-11-27): the P(k)-only posterior of the SAME data under THIS noise model (cosmo3_dm_pk_baseline.py, PKB_TAG=mf2k2; $PSCRATCH/hyppm_runs/jh128_logs/pkb_k2.sh)
# replaces the old-noise samples the base env file points to: proposal shape, start draws (MU_J_PKSTART) and, with K2_PKPRIOR=<inflation>, the cosmology PRIOR
# (user: "Use the P(k) posterior as the cosmology prior"; it double-counts the P(k) information at inflation 1 -- recorded in the chain file, removable by weights).
#   K2_PKID=<id>   external data: which Abacus box's samples (samples_aba_<id>.npz); self-mocks use samples_<MU_J_DSEED>.npz
#   K2_TMAP=v0|v4  the map of the cosmology-only move (v4 = the data-projected one)
_pk2=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm_pk_baseline_mf2k2/samples_${MU_J_DSEED:-1000}.npz
[ -n "${K2_PKID:-}" ] && _pk2=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm_pk_baseline_mf2k2/samples_aba_${K2_PKID}.npz
[ -f "$_pk2" ] && export MU_J_PKPOST=$_pk2
[ -n "${K2_PKPRIOR:-}" ] && export MU_J_PKPRIOR=$K2_PKPRIOR
[ -n "${K2_TMAP:-}" ] && export MU_J_TMOVE_MAP=$K2_TMAP
echo "[k2 env] P(k) posterior samples ${MU_J_PKPOST:-none}; P(k) prior inflation ${MU_J_PKPRIOR:-off}; move map ${MU_J_TMOVE_MAP:-v0}"
