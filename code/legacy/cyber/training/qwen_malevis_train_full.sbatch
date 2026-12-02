#!/bin/bash
#SBATCH --job-name=roda_qwen_train
#SBATCH --account=def-missro01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/malj30/RODA_VLM_CYBER_2026/logs/qwen_train_%j.out
#SBATCH --error=/scratch/malj30/RODA_VLM_CYBER_2026/logs/qwen_train_%j.err

set -euo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export CYBER_ROOT="/scratch/$USER/RODA_VLM_CYBER_2026"
export HF_HOME="/project/def-missro01/RODA_VLM/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$CYBER_ROOT/code"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

flock -n "$CYBER_ROOT/cache/qwen25vl3b/.malevis_train_full.lock" \
    python "$CYBER_ROOT/scripts/qwen_cyber_full.py" \
    --role train \
    --all \
    --chunk 32
