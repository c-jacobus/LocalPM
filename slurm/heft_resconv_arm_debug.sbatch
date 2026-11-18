#!/bin/bash
#SBATCH -A nyx_g -C gpu&hbm80g -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J resconv-arm
#SBATCH -o /global/u1/c/cjacobus/LocalPM/results/heft-resconv-arm-%j.out
# 2026-11-17 (user: "run these as short debug jobs in batch, fix the scripts to set all of these terms as real physical widths"):
# ONE heft_res_convergence arm per job (matched Abacus ICs, boxes ph3000-3003, 500 Mpc/h). The FoG depth radius is PHYSICAL (OM_VIR_R_MPC,
# default 7.8125 Mpc/h = 4 cells at dx 1.95); everything else comes from the caller's --export:
#   ARM (the RC_TAG suffix, required), RES (default 128 = 256 per Gpc/h), NP (default 4), and any OM_* overrides (OM_VIR_D0, OM_HEFT_RS,
#   OM_HEFT_EXTRA, OM_VIR_BIMODAL / OM_VIR_KERNEL / OM_VIR_ALPHA / OM_VIR_DP / OM_VIR_WP / OM_VIR_CAP ...).
# Output: $PSCRATCH/hyppm_runs/heft_resconv/conf_N{RES}_np{NP}${ARM}.npz and log_phys${ARM}.txt.
set -u
cd /global/u1/c/cjacobus/LocalPM/investigations
export PATH=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin:$PATH
source cosmo3_gal_env.sh heft >/dev/null           # potential-width HEFT: kick, alpha 0.6, D0 60, FS 1 (the radius is overridden below)
export OM_VIR_R_MPC=${OM_VIR_R_MPC:-7.8125} OM_RES=${RES:-128} OM_NC=${RES:-128} OM_NP=${NP:-4} OM_MF=1 RC_TAG=$ARM
[ -n "${XD0:-}" ] && export OM_VIR_D0=$XD0
[ -n "${XRS:-}" ] && export OM_HEFT_RS=$XRS
[ -n "${XEXTRA:-}" ] && export OM_HEFT_EXTRA=$XEXTRA
[ -n "${XALPHA:-}" ] && export OM_VIR_ALPHA=$XALPHA
if [ "${XBM:-0}" = 1 ]; then export OM_VIR_BIMODAL=1 OM_VIR_KERNEL=laplace OM_VIR_ALPHA=${XALPHA:-1.1} OM_VIR_DP=${XDP:-70} OM_VIR_WP=${XWP:-30} OM_VIR_CAP=16; fi
L=/pscratch/sd/c/cjacobus/hyppm_runs/heft_resconv
echo "[arm $ARM] $(date +%H:%M:%S) RES $OM_RES NP $OM_NP R ${OM_VIR_R_MPC} Mpc/h D0 ${OM_VIR_D0:-} RS ${OM_HEFT_RS:-default} EXTRA ${OM_HEFT_EXTRA:-} BM ${OM_VIR_BIMODAL:-0} alpha ${OM_VIR_ALPHA:-}"
python heft_res_convergence.py 3000 3001 3002 3003 > $L/log_phys${ARM}.txt 2>&1
echo "[arm $ARM] exit $? $(date +%H:%M:%S)"; grep -E "resconv\]" $L/log_phys${ARM}.txt | tail -3 | cut -c1-300
