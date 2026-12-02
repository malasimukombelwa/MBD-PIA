#!/bin/bash
#SBATCH --job-name=MBD_VIM_CTRL
#SBATCH --account=def-missro01
#SBATCH --array=0-5%3
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=logs/mbd_vim_ctrl_%A_%a.out

set -eo pipefail

ulimit -c 0

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$HOME/workspace/MBD-PIA"

DATASETS=(malevis malimg)
SEEDS=(42 43 44)

D=$((SLURM_ARRAY_TASK_ID / 3))
S=$((SLURM_ARRAY_TASK_ID % 3))

python -u scripts/evaluate_vim_controlled.py \
    --dataset "${DATASETS[$D]}" \
    --seed "${SEEDS[$S]}"
