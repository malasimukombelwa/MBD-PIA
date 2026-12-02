#!/bin/bash
#SBATCH --job-name=cyber_roda_journal
#SBATCH --account=def-missro01
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --array=0-9%3
#SBATCH --output=/scratch/malj30/RODA_VLM_CYBER_2026/logs/train_journal_%A_%a.out
#SBATCH --error=/scratch/malj30/RODA_VLM_CYBER_2026/logs/train_journal_%A_%a.err
set -euo pipefail
module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate
export CYBER_ROOT="/scratch/$USER/RODA_VLM_CYBER_2026"
cd "$CYBER_ROOT/code"
export PYTHONPATH="$PWD:$CYBER_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
TASKS=(
 "internvl3_2b malevis proto"
 "internvl3_2b malevis residual"
 "internvl3_2b malevis rvq"
 "internvl3_2b malevis pair"
 "internvl3_2b malevis ps"
 "internvl3_2b malimg proto"
 "internvl3_2b malimg residual"
 "internvl3_2b malimg rvq"
 "internvl3_2b malimg pair"
 "internvl3_2b malimg ps"
)
read -r ENCODER DATASET METHOD <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "TASK $SLURM_ARRAY_TASK_ID $ENCODER $DATASET $METHOD"
python "$CYBER_ROOT/scripts/train_journal.py" --root "$CYBER_ROOT" \
  --encoder "$ENCODER" --dataset "$DATASET" --method "$METHOD" \
  --seeds 42 43 44
