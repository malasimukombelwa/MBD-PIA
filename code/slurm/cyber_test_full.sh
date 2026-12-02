#!/bin/bash
#SBATCH --job-name=MBD_CYBER_TEST_FULL
#SBATCH --account=def-missro01
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-101%6
#SBATCH --output=logs/mbd_cyber_test_full_%A_%a.out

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

TASK=$(python - "$DATA" "$SLURM_ARRAY_TASK_ID" <<'PY'
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])

df = pd.read_csv(
    root / "manifests/cyber_independent_test_tasks.csv"
)

assert len(df) == 102

row = df.iloc[int(sys.argv[2])]

print(f"{row.checkpoint_path}\t{row.output_id}")
PY
)

IFS=$'\t' read -r CP NAME <<< "$TASK"

OUT="$DATA/predictions/cyber_independent_test/$NAME"

DIAG="$DATA/diagnostics/cyber_independent_test/$NAME"

echo "===== CYBER INDEPENDENT TEST ====="
echo "CONFIGURATION: $NAME"
echo "CHECKPOINT: $CP"

if [ -f "$OUT/components.npz" ] && \
   [ -f "$OUT/metadata.json" ]; then

    echo "REUSING EXISTING EXTRACTION"

elif [ -e "$OUT" ]; then

    echo "INCOMPLETE_OUTPUT: $OUT"
    exit 1

else

    python -u scripts/extract_cyber_test.py \
        --checkpoint "$CP" \
        --batch-size 512 \
        --output "$OUT"

fi

python -u scripts/analyze_components.py \
    --input "$OUT" \
    --output "$DIAG" \
    --bootstrap 2000

echo "MBD_CYBER_TEST_FULL_PASS"
