#!/bin/bash
#SBATCH --job-name=MBD_INDEP
#SBATCH --account=def-missro01
#SBATCH --array=0-11%4
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=logs/mbd_indep_%A_%a.out

set -eo pipefail

ulimit -c 0

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd "$HOME/workspace/MBD-PIA"

python -u scripts/evaluate_independent_architectures.py \
    --task-id "$SLURM_ARRAY_TASK_ID"
