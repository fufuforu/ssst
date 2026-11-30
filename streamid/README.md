# Current StreamVGGT / FPS / MOTIP baseline

Current handoff: [HANDOFF_20261130.md](HANDOFF_20261130.md).

Full-data entry point: python -m streamid.formal_train --experiment-root EXPERIMENT_ROOT --output-dir RUN_DIR.

Current experiment: [A2 coverage, fresh initialization, camera scale repair](experiments/a2_coverage_scale_v3/README_ZH.md).
Submission88539 requests eight3090 GPUs; its submitted receipt is historical, not live status.
The active source snapshot is frozen on the cluster. This repository contains the reviewed implementation, configuration and repair evidence, not datasets, pretrained weights, checkpoints or live event files.

ZeRO-1 changes optimizer-state placement; model, full joint loss, four-frame causal inputs and global batch8 remain unchanged.
Render-camera calibration now uses observed-Context baseline lengths and records pose disagreement; it does not correct poor predicted motion.
Metrics from the old signed-scale protocol are not asserted equivalent.

The real CPU regression fixture is experiments/a2_coverage_scale_v3/CAMERA_INPUTS.json (small diagnostic camera matrices).
Run python streamid/tools/test_camera_scale_fix.py streamid/experiments/a2_coverage_scale_v3.
GPU forward regression on the failed scene and the 33 baseline CPU tests passed in the recorded run.
Formal validation remains pending; do not interpret overfit or Oracle-ID results as validation performance.
