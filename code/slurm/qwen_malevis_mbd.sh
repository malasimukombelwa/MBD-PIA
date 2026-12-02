#!/bin/bash
#SBATCH --job-name=MBD_QM
#SBATCH --account=def-missro01
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/mbd_qm_%A_%a.out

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

manifest = (
    Path(sys.argv[1])
    / "manifests/qwen_malevis_compatible.csv"
)

df = pd.read_csv(manifest)

assert len(df) == 33

row = df.iloc[int(sys.argv[2])]

name = (
    f"qwen25vl3b_malevis_"
    f"{row.method}_seed{row.seed}"
)

assert Path(row.checkpoint_path).is_file()

print(f"{row.checkpoint_path}\t{name}")
PY
)

IFS=$'\t' read -r CP NAME <<< "$TASK"

OUT="$DATA/predictions/qwen_malevis_validation/$NAME"

DIAG="$DATA/diagnostics/qwen_malevis_validation/$NAME"

echo "===== MBD-PIA QWEN MALEVIS ====="
echo "CONFIGURATION: $NAME"
echo "CHECKPOINT: $CP"
echo "OUTPUT: $OUT"

if [ -f "$OUT/components.npz" ] && \
   [ -f "$OUT/metadata.json" ]; then

    echo "REUSING EXISTING COMPONENTS"

elif [ -e "$OUT" ]; then

    echo "ERROR: INCOMPLETE OUTPUT DIRECTORY: $OUT"
    exit 1

else

    python -u scripts/extract_cyber_components.py \
        --checkpoint "$CP" \
        --batch-size 512 \
        --output "$OUT"

fi

python -u scripts/analyze_components.py \
    --input "$OUT" \
    --output "$DIAG" \
    --bootstrap 2000

echo "MBD_QWEN_MALEVIS_PASS"
