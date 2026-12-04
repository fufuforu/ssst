#!/bin/bash
#SBATCH --job-name=A2base_GSaware_compare
#SBATCH --partition=3090,4090,a6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/logs/compare-%j.out
#SBATCH --error=/space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/logs/compare-%j.err
set -euo pipefail
cd /space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR=/space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/runtime/compare_${SLURM_JOB_ID}/tmp
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=/space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/runtime/compare_${SLURM_JOB_ID}/cache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
sha256sum --check --quiet /space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/SOURCE_SHA256SUMS
exec /usr/bin/python3 /space/mawb/streamvggt_2view_a2causal_gsaware_20261204_v1/compare.py
