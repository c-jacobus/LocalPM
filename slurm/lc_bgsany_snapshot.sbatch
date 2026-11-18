#!/bin/bash
#SBATCH --job-name=hyppm-lc-bgsany-snap
#SBATCH -A nyx_g
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 128
#SBATCH -t 00:30:00
#SBATCH --output=/global/u1/c/cjacobus/LocalPM/results/lc-bgsany-snap-%j.out
# Native-cell start frame of a FINISHED BGS_ANY 2 x 2 x 1 MAP (2026-11-02): lightcone_map_sharded.py under LA_SNAP_ONLY runs
# the setup (cached), ONE forward at the saved state and the start diagnostics, writes the equatorial slabs -- delta_L and the
# matter at the native 1.95 Mpc/h cell (LA_FRAME_DS=1; the movie averages 2 x 2), the galaxies and the data as in the movie --
# to /pscratch/sd/c/cjacobus/hyppm_runs/ms_msl_movie_<TAG>_native/frames.npz, then exits: no iteration, the run directory and
# its movie untouched. ~15 min on one 80 GB node (the start phase of a settle chunk took 19 min with the adjoint).
# Input of investigations/plot_bgsany_four_panel_zoom.py.
#   sbatch --export=ALL,TAG=lcmap_bgsany_2x2x1_heft_od_settle80 slurm/lc_bgsany_snapshot.sbatch
#   (from a jupyter shell strip SLURM_*: env -i PATH=$PATH HOME=$HOME USER=$USER bash -lc 'sbatch ...')
#   interactive QOS (no sbatch there): salloc -A nyx_g -C "gpu&hbm80g" -q interactive -N 1 -G 4 -c 128 -t 00:45:00 \
#       bash slurm/lc_bgsany_snapshot.sbatch
export TAG=${TAG:-lcmap_bgsany_2x2x1_heft_od_settle80}
export BGSANY_NBAR=${BGSANY_NBAR:-/pscratch/sd/c/cjacobus/desi_bgsany_2x2x1_nbar_od351.npy}   # the run's likelihood map
export LA_SCHED_ITERS=${LA_SCHED_ITERS:-50}        # the run's schedule length (LA_ITERS alone would move the stops: sec 11)
export LA_ITERS=${LA_ITERS:-81}                    # one past the saved iteration, else the driver reports "already complete"
export LA_SNAP_ONLY=${LA_SNAP_ONLY:-native} LA_FRAME_DS=${LA_FRAME_DS:-1}
exec bash /global/u1/c/cjacobus/LocalPM/slurm/lc_map_bgsany_2x2x1_1node.sbatch
