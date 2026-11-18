#!/bin/bash
#SBATCH -A cusp -C cpu -q shared -c 2 --mem=8G -t 24:00:00 -J omega_wait_scr
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/omega-wait-scratch-%j.out
# REALISTIC_HALO_MODEL.md 7.27: hold the joint (Omega_m, phases) chain continuations until $PSCRATCH is healthy.
# 2026-10-08/09 outage (scratch-OST003d unavailable): jobs 59531712-15 each sat 2 h in a hung `import jax` from the scratch
# env and wrote nothing. Probe every 10 min -- lfs servers clean, the LagrangianCA env imports jax + discodj (CPU), and every
# input the chains read (states, Fishers) loads -- each under a hard timeout; then submit the GPU jobs ONCE and exit.
# Pattern copied from ATLAS/cg_wiener/jobs/upgrade/wait_scratch_then_chain.slurm.
cd /global/u1/c/cjacobus/LocalPM
P=/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/python
R=/pscratch/sd/c/cjacobus/hyppm_runs
probe() {
  timeout -s KILL 60 lfs check servers 2>&1 | grep -qiE 'error|unavailable' && return 1
  JAX_PLATFORMS=cpu timeout -s KILL 180 $P - <<'PY' || return 1
import numpy, jax, discodj
R = "/pscratch/sd/c/cjacobus/hyppm_runs/"
for f in ("omega_fisher_128.npy", "omega_fisher_128_s3.npy"):
    numpy.load(R + f).sum()
for t in ("p128L30iw", "s3p128L30iw"):
    for c in range(4):
        z = numpy.load(R + f"omega_hmc_{t}/chain{c}/state.npz", allow_pickle=True)
        [z[k] for k in z.files]
print("probe ok", jax.__version__)
PY
}
# 2026-10-09 (user): HEFT is the default; the S3 continuation is dropped. A smoke gate first (the truth-free start was
# written while scratch was down), then everything afterok on it:
#   p128L30iw  truth start, 128^3         1 x 4 h continuation (the reference posterior)
#   p128wf     truth-free start, 128^3    2 x 4 h
#   p256L30iw  truth start, 256^3 / 500 Mpc/h (2x box)     2 x 12 h
#   p256wf     truth-free start, 2x box                    2 x 12 h
unset $(env | grep -oE '^SLURM_[A-Z_]+')     # do not leak this CPU job's allocation into the GPU submissions
TF="OM_START=wfcr,OM_WARM=100,OM_REFRESH=30:60,OM_IW_FROM=0,OM_MW_MIN=3e4"
B256="OM_RES=256,OM_BOX=500,OM_NC=128,OM_BUF=16"
sub() {   # sub TAG HOURS N_JOBS FISHER EXTRA_EXPORTS DEP -> afterany-chained jobs, the first after DEP
  local tag=$1 t=$2 n=$3 fi=$4 ex=$5 dep=$6 j
  local E=ALL,OM_TAG=$tag,OM_TRACER=heft,OM_INTERWEAVE=1,OM_NLEAP=30,OM_ITERS=5000,OM_FISHER=$R/$fi${ex:+,$ex}
  for k in $(seq 1 $n); do
    j=$(sbatch --parsable -t $t:00:00 --dependency=$dep --export="$E" slurm/omega_hmc_open.sbatch) || return 1
    echo "$(date '+%F %T') submitted $tag job $k/$n: $j ($dep)"; dep=afterany:$j
  done
}
submit_all() {
  local sm; sm=$(sbatch --parsable slurm/omega_smoke_wf.sbatch) || return 1
  echo "$(date '+%F %T') smoke gate $sm"
  sub p128L30iw 4 1 omega_fisher_128.npy "" afterok:$sm && sub p128wf 4 2 omega_fisher_128.npy "$TF" afterok:$sm && \
  sub p256L30iw 12 2 omega_fisher_256.npy "$B256,OM_WARM=50" afterok:$sm && sub p256wf 12 2 omega_fisher_256.npy "$B256,$TF" afterok:$sm
}
for i in $(seq 1 140); do
  if probe; then
    echo "$(date '+%F %T') scratch healthy (attempt $i); submitting"
    submit_all; exit $?
  fi
  echo "$(date '+%F %T') attempt $i: scratch not healthy"; sleep 600
done
echo "gave up after 24 h"; exit 1
