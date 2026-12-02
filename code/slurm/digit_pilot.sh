#!/bin/bash
#SBATCH --job-name=MBD_DIGIT
#SBATCH --account=def-missro01
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=mbd_digit_%j.out

set -eo pipefail

module load StdEnv/2023 python/3.11

source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

MBD="$HOME/workspace/MBD-PIA"
DATA="$SCRATCH/MBD_PIA_2026"

RUN="/project/def-missro01/RODA_VLM/runs/d343d6c21ee8a8f39711/qwen25vl3b"

CP="$RUN/MNIST/42/roda_adv/best.pt"

cd "$MBD"

echo "===== MBD-PIA DIGIT PILOT ====="
echo "JOB ID: $SLURM_JOB_ID"
echo "PYTHON: $(which python)"
echo "CHECKPOINT: $CP"

python -c "
import torch, numpy, pandas, sklearn
print('ENVIRONMENT_PASS')
"

test -f "$CP"
test -f scripts/extract_digit_components.py

python scripts/extract_digit_components.py \
    --checkpoint "$CP" \
    --split source_val \
    --cap 500 \
    --batch-size 128 \
    --output "$DATA/predictions/digit_pilot_${SLURM_JOB_ID}"

echo "===== JOB COMPLETED ====="
