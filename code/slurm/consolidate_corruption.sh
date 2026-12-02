#!/bin/bash
#SBATCH --job-name=MBD_CORR_SUMMARY
#SBATCH --account=def-missro01
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/mbd_corr_summary_%j.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

cd "$HOME/workspace/MBD-PIA"

python -u scripts/consolidate_corruption_results.py
