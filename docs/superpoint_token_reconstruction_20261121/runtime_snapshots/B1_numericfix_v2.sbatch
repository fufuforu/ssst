#!/bin/bash
#SBATCH --job-name=SPToken_B1_numericfix_full4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --gres=gpu:8
#SBATCH --partition=3090,4090,a6000
#SBATCH --time=36:00:00
#SBATCH --no-requeue
#SBATCH --output=/space/mawb/ssst_vggt_overfit_diagnostics_v1/docs/superpoint_token_reconstruction_20261121/LOGS/B1-numericfix-%j.out
#SBATCH --error=/space/mawb/ssst_vggt_overfit_diagnostics_v1/docs/superpoint_token_reconstruction_20261121/LOGS/B1-numericfix-%j.err
set -euo pipefail
export PYTHONPATH=/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/source:/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/source:/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/model_code
/usr/bin/python3 /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/preflight.py --trainer /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/source/sprecon/train.py --config /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/configuration.json --output /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/REPLAY_PREFLIGHT.json
exec /space/mawb/anaconda3/envs/tokengs/bin/python /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/model_code/scripts/scannet_data_snapshot.py --manifest /space/blocks/mawb_qpanchor1_verified_data_20261028_v1/manifest.json --sha256 012e2846cec7d440bbad291ad5d0a4049306598b140d0a2d711eb8665c1e37f2 --splits train val -- bash /space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/superpoint_token_reconstruction_20261121_v1/B1_numericfix_v2/run.sh
