#!/bin/bash
#SBATCH --job-name=MBD_DIGIT_MULTI
#SBATCH --account=def-missro01
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/mbd_digit_multi_%j.out

set -eo pipefail

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

cd "$HOME/workspace/MBD-PIA"

python -u scripts/bootstrap_multiseed_digit.py
