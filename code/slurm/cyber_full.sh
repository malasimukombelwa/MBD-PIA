#!/bin/bash
#SBATCH --job-name=MBD_CYBER_FULL
#SBATCH --account=def-missro01
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-68%6
#SBATCH --output=logs/mbd_cyber_full_%A_%a.out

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

MANIFEST="$DATA/manifests/cyber_checkpoint_manifest.csv"

TASK=$(python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])

assert len(df) == 69

r = df.iloc[int(sys.argv[2])]

name = (
    f"{r.encoder}_{r.dataset}_"
    f"{r.method}_seed{r.seed}"
)

print(f"{r.checkpoint_path}\t{name}")
PY
)

IFS=$'\t' read -r CP NAME <<< "$TASK"

OUT="$DATA/predictions/cyber_full/${NAME}"
DIAG="$DATA/diagnostics/cyber_full/${NAME}"

echo "===== MBD CYBER FULL ====="
echo "CONFIGURATION: $NAME"

if [ -f "$OUT/components.npz" ] && \
   [ -f "$OUT/metadata.json" ]; then

    echo "REUSING EXISTING COMPONENTS"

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

echo "MBD_CYBER_TASK_PASS"
