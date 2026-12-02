#!/bin/bash
#SBATCH --job-name=MBD_CORRUPTION
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/mbd_corruption_%A_%a.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$HOME/workspace/MBD-PIA"

python -u scripts/evaluate_corruption_mbd.py \
    --task "$SLURM_ARRAY_TASK_ID" "$@"
