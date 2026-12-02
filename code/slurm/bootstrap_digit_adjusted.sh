#!/bin/bash
#SBATCH --job-name=MBD_DIGIT_ADJ
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/mbd_digit_adj_%j.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "$HOME/workspace/MBD-PIA"

python -u scripts/bootstrap_digit_adjusted.py
