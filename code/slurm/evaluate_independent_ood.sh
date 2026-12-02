#!/bin/bash
#SBATCH --job-name=MBD_OOD_BASE
#SBATCH --account=def-missro01
#SBATCH --array=0-5%3
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=logs/mbd_ood_base_%A_%a.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd "$HOME/workspace/MBD-PIA"

DATASETS=(malevis malimg)
SEEDS=(42 43 44)

D=$((SLURM_ARRAY_TASK_ID / 3))
S=$((SLURM_ARRAY_TASK_ID % 3))

DATASET=${DATASETS[$D]}
SEED=${SEEDS[$S]}

echo "DATASET=$DATASET SEED=$SEED"

python -u scripts/evaluate_independent_ood.py \
    --dataset "$DATASET" \
    --seed "$SEED"
