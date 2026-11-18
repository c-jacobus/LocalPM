#!/bin/bash
#SBATCH --job-name=hyppm-heftx-mf2
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -t 06:00:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/cosmo3-gal-heftx-mf2-%j.out
# SAMPLING_RESULTS 9.89 (user 2026-11-06: "once complete, try the same with the 2x mesh"): the extra-HEFT-channel test of 9.89 (plain field
# likelihood + cross-validated parameter calibration, potential-width HEFT, in-loop PGD f g 0.6) on the 2x SHORT-RANGE MESH, paired per CLAUDE.md
# with 24 steps from a = 0.05 (OM_MF=2 OM_NP=24 OM_A_INI=0.05; in-loop PGD on steps > 12, the same late window as 6 of 12). Per variant
# (base / coll / cub with in-loop PGD; base0 / coll0 WITHOUT PGD, added after the 1x plain result that in-loop PGD widens the calibrated posterior): noise from the 30 train boxes, then the plain leave-one-out Laplace on all 31. 6 workers over 4 GPUs (platform allocator).
set -uo pipefail
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST $(date)"
srun --ntasks=1 --gpus-per-node=4 --cpu-bind=none --kill-on-bad-exit=0 bash -c '
cd /global/u1/c/cjacobus/LocalPM/investigations; RR=/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_dm; PY=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python; NW=6
ALL="3000 3002 3003 3004 3005 3007 3009 3011 3012 3013 3014 3015 3016 3017 3019 3020 3021 3022 3023 3025 3028 3029 3030 3031 3032 3033 3034 3035 3039 3040 3001"
declare -A X=( [base]="" [coll]="coll,ncol" [cub]="d3,ds2,s3t,gst" [base0]="" [coll0]="coll,ncol" ); declare -A XS=( [base]="" [coll]="127,11.6" [cub]="0.47,2.8,12,8.9" [base0]="" [coll0]="127,11.6" )
declare -A SS=( [base]=_m2base [coll]=_m2coll [cub]=_m2cub [base0]=_m2base0 [coll0]=_m2coll0 )
env_() { source cosmo3_gal_env.sh heft; export OM_MF=2 OM_NP=24 OM_A_INI=0.05; case $1 in base0|coll0) unset OM_PGDL ;; *) export OM_PGDL=f OM_PGDL_A=0.6 OM_PGDL_K=12 ;; esac; if [ -n "${X[$1]}" ]; then export OM_HEFT_EXTRA=${X[$1]} OM_HEFT_EXTRA_SD=${XS[$1]}; fi; }
gp() { w=$1; b=$2; for V in base coll cub base0 coll0; do ( env_ $V; S=${SS[$V]}; [ -f $RR/galprep_heftthr${S}_ph$b.npz ] || CUDA_VISIBLE_DEVICES=$((w % 4)) DM_PH=$b DM_SET=$S python cosmo3_dm_fixed.py galprep 2>&1 | grep -E "galprep\]|Error|Killed" | sed "s/^/$V /" | cut -c1-200 ); done; }
lp() { w=$1; b=$2; for V in base coll cub base0 coll0; do ( env_ $V; S=${SS[$V]}; f=$RR/laplace_ph${b}_heftthr_abacus_k0.3${S}30_plainloo.npz
  [ -f $f ] || CUDA_VISIBLE_DEVICES=$((w % 4)) DM_PH=$b DM_KMAX=0.3 DM_FD=0.002,0.02,0.008 DM_GNOISE=$RR/galnoise_heftthr${S}_n30.npz DM_LAPLACE_ONLY=1 DM_SET=${S}30 DM_TAG=_plainloo \
     python cosmo3_dm_fixed.py run 2>&1 | grep -E "Newton|Error|Killed" | sed "s/.*Newton step to the U minimum/$V ph$b:/" | cut -c1-120 ); done; }
run() { f=$1; set -- $ALL; n=$#; q=$(( (n + NW - 1) / NW )); for w in $(seq 0 $((NW-1))); do sub="${@:$((w*q+1)):$q}"; [ -n "$sub" ] && ( for P in $sub; do $f $w $P; done ) & done; wait; }
echo "== noise fits $(date +%T)"; run gp
for V in base coll cub base0 coll0; do S=${SS[$V]}; $PY -c "
import glob, numpy as np; R=\"$RR/\"; Z=[np.load(f) for f in sorted(glob.glob(R+\"galprep_heftthr${S}_ph*.npz\")) if \"ph3001\" not in f]; N=np.mean([z[\"N\"] for z in Z],0)
np.savez(R+\"galnoise_heftthr${S}_n30.npz\", k=Z[0][\"k\"], N=N); print(\"$V noise from\", len(Z), \"train boxes\")"; done
echo "== plain Laplace $(date +%T)"; run lp; echo "== done $(date +%T)"'
echo "done $(date)"
