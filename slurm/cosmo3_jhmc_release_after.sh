#!/bin/bash
# SAMPLING_RESULTS 9.113: release held joint-HMC batch jobs only after every jhmc process on THIS node has exited (each chain's last
# state is then on disk), so a batch job can never resume a chain that an interactive process is still writing.
#   slurm/cosmo3_jhmc_release_after.sh JOBID [JOBID ...]
while ps -eo args | grep -q "[c]osmo3_muse.py jhmc"; do sleep 30; done
sleep 10
scontrol release "$@" && echo "released $* at $(date)"
