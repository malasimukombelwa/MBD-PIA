#!/bin/bash
#SBATCH --job-name=MBD_F1_DIGIT
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/mbd_f1_digit_%j.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

DATA="$SCRATCH/MBD_PIA_2026"

cd "$HOME/workspace/MBD-PIA"

python -u scripts/bootstrap_paired_f1.py \
    --input "$DATA/predictions/digit_adv_test" \
    --output "$DATA/reports/statistical_inference/digit_test_f1_ci95.csv" \
    --expected 46 \
    --bootstrap 2000
