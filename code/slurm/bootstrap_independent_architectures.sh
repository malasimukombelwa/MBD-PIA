#!/bin/bash
#SBATCH --job-name=MBD_INDEP_CI
#SBATCH --account=def-missro01
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=logs/mbd_indep_ci_%j.out

set -eo pipefail

ulimit -c 0

module load StdEnv/2023 python/3.11
source /project/def-missro01/venvs/roda_vlm/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$HOME/workspace/MBD-PIA"

python -u scripts/bootstrap_independent_architectures.py
