#!/bin/bash
#SBATCH --job-name=MBD_ADV_TEST
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-45%6
#SBATCH --output=logs/mbd_adv_test_%A_%a.out

set -eo pipefail

module load StdEnv/2023 python/3.11

source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

MBD="$HOME/workspace/MBD-PIA"
DATA="$SCRATCH/MBD_PIA_2026"

cd "$MBD"

MANIFEST="$DATA/manifests/digit_adv_tasks.csv"

TASK=$(python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])
row = df.loc[df.task_id == int(sys.argv[2])]

assert len(row) == 1

r = row.iloc[0]

print(f"{r.checkpoint}\t{r.output_id}")
PY
)

IFS=$'\t' read -r CP NAME <<< "$TASK"

OUT="$DATA/predictions/digit_adv_test/${NAME}"
DIAG="$DATA/diagnostics/digit_adv_test/${NAME}"

echo "===== MBD DIGIT FULL ====="
echo "CONFIGURATION: $NAME"
echo "CHECKPOINT: $CP"

if [ -f "$OUT/components.npz" ] && \
   [ -f "$OUT/metadata.json" ]; then

    echo "REUSING EXISTING COMPONENTS"

else

    python -u scripts/extract_digit_components.py \
        --checkpoint "$CP" \
        --split target_test \
        --cap 0 \
        --batch-size 512 \
        --output "$OUT"

fi

python -u scripts/analyze_components.py \
    --input "$OUT" \
    --output "$DIAG" \
    --bootstrap 2000

echo "MBD_ADV_TEST_TASK_PASS"
