#!/bin/bash -l
#SBATCH -o ./vsf_infall.%j
#SBATCH -e ./vsf_infall.%j
#SBATCH --job-name=vsf_infall
#SBATCH --constraint="apu"

#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=200000

# Email notifications
#SBATCH --mail-type=ALL
#SBATCH --mail-user=fernando@mpa-garching.mpg.de
#SBATCH --time=01:00:00

set -e
SECONDS=0

source /u/ferhi/own_package/plots/stratified_atmospheres/env.sh
export OMP_NUM_THREADS=1

~/Packages/miniforge3/bin/python /u/ferhi/own_package/plots/stratified_atmospheres/2_cold_gas_dynamics/vsf_infall_comparison.py --n-jobs $SLURM_CPUS_PER_TASK "$@"

echo "Elapsed: $(($SECONDS / 3600))hrs $((($SECONDS / 60) % 60))min $(($SECONDS % 60))sec"
