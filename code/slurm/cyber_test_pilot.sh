#!/bin/bash
#SBATCH --job-name=MBD_CYBER_TEST
#SBATCH --account=def-missro01
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-2
#SBATCH --output=logs/mbd_cyber_test_%A_%a.out

set -eo pipefail

module load StdEnv/2023 python/3.11

source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

MBD="$HOME/workspace/MBD-PIA"
DATA="$SCRATCH/MBD_PIA_2026"

BASE="$SCRATCH/RODA_VLM_CYBER_2026/results/journal_vlm_v1"

CHECKPOINTS=(
"$BASE/internvl3_2b/malevis/residual/residual_k4_seed42/best.pt"
"$BASE/internvl3_2b/malimg/proto/proto_k1_seed42/best.pt"
"$BASE/qwen25vl3b/malimg/rvq/rvq_k2_seed42/best.pt"
)

NAMES=(
"internvl_malevis_residual_k4"
"internvl_malimg_proto_k1"
"qwen_malimg_rvq_k2"
)

IDX="$SLURM_ARRAY_TASK_ID"

CP="${CHECKPOINTS[$IDX]}"
NAME="${NAMES[$IDX]}"

OUT="$DATA/predictions/cyber_test_pilot_${SLURM_ARRAY_JOB_ID}/${NAME}"

cd "$MBD"

echo "===== MBD-PIA CYBER PILOT ====="
echo "CONFIGURATION: $NAME"
echo "CHECKPOINT: $CP"

python -u scripts/extract_cyber_test.py \
    --checkpoint "$CP" \
    --batch-size 256 \
    --output "$OUT"

python -u scripts/analyze_components.py \
    --input "$OUT" \
    --output "$DATA/diagnostics/cyber_test_pilot_${SLURM_ARRAY_JOB_ID}/${NAME}" \
    --bootstrap 2000

echo "===== CYBER PILOT COMPLETED ====="
