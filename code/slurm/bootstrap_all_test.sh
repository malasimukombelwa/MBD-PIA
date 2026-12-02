#!/bin/bash
#SBATCH --job-name=MBD_F1_TEST
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-1
#SBATCH --output=logs/mbd_f1_test_%A_%a.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

set -u

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$HOME/workspace/MBD-PIA"

DATA="$SCRATCH/MBD_PIA_2026"

case "$SLURM_ARRAY_TASK_ID" in
    0)
        NAME=digit_test
        FOLDER=digit_adv_test
        N=46
        ;;
    1)
        NAME=cyber_test
        FOLDER=cyber_independent_test
        N=102
        ;;
    *)
        exit 1
        ;;
esac

python -u scripts/bootstrap_paired_f1.py \
    --input "$DATA/predictions/$FOLDER" \
    --output "$DATA/reports/statistical_inference/${NAME}_f1_ci95.csv" \
    --expected "$N" \
    --bootstrap 2000
