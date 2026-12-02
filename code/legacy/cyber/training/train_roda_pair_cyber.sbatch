#!/bin/bash
#SBATCH --job-name=roda_pair_cyber
#SBATCH --account=def-missro01
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/malj30/RODA_VLM_CYBER_2026/logs/pair_cyber_%j.out
#SBATCH --error=/scratch/malj30/RODA_VLM_CYBER_2026/logs/pair_cyber_%j.err

set -euo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export PYTHONPATH="/scratch/malj30/RODA_VLM_CYBER_2026/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cd "/scratch/malj30/RODA_VLM_CYBER_2026"

flock -n "/scratch/malj30/RODA_VLM_CYBER_2026/results/.roda_pair_cyber.lock" \
  python "/scratch/malj30/RODA_VLM_CYBER_2026/scripts/train_roda_pair_ps_cyber.py" \
  --method pair \
  --seeds 42 43 44 \
  --epochs 60 \
  --patience 12 \
  --batch-size 256 \
  --hidden 256 \
  --sigma 0.05 \
  --ps-weight 0.1
