# a8 frozen Token+GS quality head submitted (2026-11-08)

User request: train the previous best quality-head recipe on a = 1024token4epochs followed by4096token4additionalepochs, as the current full-model candidate. No backbone training or renderer change.

Run: `/space/mawb/ssst_vggt_overfit_diagnostics_v1/experiments/instok_a8_tokenGS_quality_20261108_v1`
Artifacts/logs: `/space/blocks/mawb_instok_a8_tokenGS_quality_20261108_v1`
Code commit: `7f5841c208befaeae5c00a3be6af68bf3fa27445`.
Snapshot archive SHA256: `cda897fe8405d3ca286ef7427eb1311dc0f63d825183f368710c26f4f8ee42eb`. 1406 runtime files pinned and archived in independent workspace and blocks copies.

Source a8 SHA256: `2a95a323503eedf2ec196273f48dd16064309dfbad8d139af04d6331d7129f23`, frozen760task tensors, cumulative8epochs8344updates. Original source/results kept intact. SH1 full-K rendering retained. Historical best C8_Cal recipe: fresh Token256+GS32,74753parameters, seed31415, AdamW .001/.0001,batch1024,clip1,max100epochs/patience12, head-dev MSE selection, gamma=.25. No A/token-only auxiliary head or hyperparameter sweep. Full protocol and camera adaptation are detailed in run/PROTOCOL.md.

The source-specific Context supervision uses the existing a8 GT-render camera path, consistent with its original training/evaluation. GS32 visibility and generation continue to use predicted Context cameras only. This distinction is explicit; no GT geometry/poses are quality-head feature inputs. Historical fixed1072head-train/119head-dev scenes, formal312scenes disjoint. Backbone has seen head-dev scenes. Official GT diagnostics are post-fit and never used for selection.

| Stage | Job ID | GPU resources |
| --- | --- | --- |
| Smoke: frozen forward, descriptors, disposable head update, paired official scoring |80479|1 GPU|
| Fresh training/formal feature cache |80480_0–3|4 independent1GPU tasks|
| Cache merge/audit |80481|CPU|
| C-head fitting |80482|CPU4,64GB|
| Native/Rank/Cal cached export |80483_0–3|4 independent1GPU tasks|
| Export merge/audit |80484|CPU|
| Official full11metrics and Novel4 reconstruction |80485|1 GPU +CPU8,128GB|
| CSV and full-model component reference |80486|CPU|

All stages use afterok dependencies with kill-on-invalid-dep. Allowed partitions3090,4090, covering nodes11,12,13,14,17,18; at most4GPU workers in one stage. No A6000 requested.

Pre-submission CPU checks PASSED: source SHA/meta/760tensor contract,4096token source; disjoint cohorts; original32descriptor equivalence under query blocking; GS23 support and dynamicparentIDs;74753parameter head update with feature gradients detached; calibrationidentity=original native writer; official evaluator isolated-source import; shell/Python syntax; all8 Slurm test-only requests.

One bounded scheduler acceptance check: all jobs received and PENDING immediately after release. No GPU forward or full head training has yet been verified. No further polling performed. See STATUS_ONCE.txt, SUBMITTED.json, HANDOFF.json for exact commands and acceptance.

Expected outputs: RESULTS.json with Native/Rank/Cal, formal_11metrics_comparison.csv, NATIVE_DRIFT_VS_A8.json, heads/C/head_best.pt, COMPLETE.json with unchanged a8 checkpoint+head+gamma model reference. Quality arms share byte-identical RGB/depth. Rank masks must be unchanged. Cal may improve mIoU/mAP while PQ can decline; do not claim the best full model before full metrics are reviewed.

已停止轮询，等用户通知完成后再检查。On next check inspect these IDs/receipts, do not duplicate submission.
