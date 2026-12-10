#!/bin/bash
#SBATCH --job-name=POQv2_summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090,a6000
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_query_supervision_20261210_v2/logs/summary-%j.out
#SBATCH --error=/space/mawb/persistent_object_query_supervision_20261210_v2/logs/summary-%j.err
set -euo pipefail
ROOT=/space/mawb/persistent_object_query_supervision_20261210_v2
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
python3 "$ROOT/run_short_stage.py" --stage summary
