#!/bin/bash
#SBATCH --account=def-missro01
#SBATCH --job-name=mbd_exp26
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export DATA="$SCRATCH/MBD_PIA_2026"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

cd "$HOME/github/MBD-PIA"

python -u code/scripts/exp26_margin_flip_validation.py

python -u code/scripts/exp26_generate_figures.py

echo "EXP26_COMPLETE_PASS"
