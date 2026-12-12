#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=3090,4090,a6000
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1/logs/%x-%j.out
#SBATCH --error=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1/logs/%x-%j.err
set -euo pipefail
ROOT=/space/mawb/persistent_object_joint_1epoch_20261212_v1_retry1
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
python3 "$ROOT/verify_snapshot.py"
python3 "$ROOT/verify_gates.py"
