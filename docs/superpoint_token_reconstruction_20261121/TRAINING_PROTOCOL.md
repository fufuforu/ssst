> 2026-11-22 协议修正：主评测直接沿用历史SIU3R官方协议及B0历史Epoch4分数；文中此前float RGB/raw米制深度方案降为诊断，正式表格不与其混用。训练与模型不变。

# Matched 4-epoch protocol

B0 is the completed historical fresh4 checkpoint; it is never trained in this experiment. B1/B2 each construct the original seed42 scratch reconstruction network, copy only the original ZERO-step understanding tensors, then install the new modules before optimizer/DDP construction. No B0 decoder tensor is loaded in either training arm. The common adapted VGGT asset remains frozen; its historical 3-epoch preparation budget is disclosed and reused by all arms.

|Setting|B0 historical / B1 / B2|
|---|---|
|Train|same manifest, 8337 windows / 1191 scans|
|Views|2 Context + 2 Novel supervised RGB; identical fixed sampling|
|Epoch/update|4 / 4172 (1043 per epoch; deterministic padding to 8344)|
|Order|original epoch_order seed31415+epoch; same rank/source indices|
|Initialization|original reconstruction seed42; new shared modules CPU seed20261121 with RNG restoration|
|Batch|8 GPUs, 1 sample per rank, global8|
|Optimizer|ZeRO AdamW lr1e-4, beta(.9,.95), eps1e-8, matrix WD.05, bias/norm WD0|
|LR|original native schedule, warmup209 (5%), cosine floor.1|
|Gradient|independent reconstruction/understanding clip1, FP64 norm accumulation, fail on nonfinite|
|Precision|FP32 parameters; BF16 native train decoder and frozen VGGT aggregator; FP32 evaluation decoder|
|Resolution|Context256, frozen VGGT512, reconstruction/render256|
|Loss|original L1+.2SSIM+visibility; early predicted-cloud Chamfer and opacity anneal279; LPIPS ramp to.05 over total 1/3..1/2|
|Geometry|same known Context K, frozen predicted Context depth/poses; no GT geometry/instance label reaches reconstruction|
|Understanding|original detached branch/objectives retained; no feedback; graph isolation rechecked|
|Checkpoint|epoch rolling optimizer/live final; no EMA; smoke updates discarded|
|Final evaluation|same formal1860 windows/312 scans, Context2+Novel4, same GT render-only cameras, fullK renderer, SH1, black physical .1..100m|

The driver is mechanically generated from the exact historical trainer. Changes are limited to installing method modules after original zero initialization, new module validation/logging, and keeping this experiment's optimizer checkpoint for recovery. Original training losses, schedules, source indices, DDP, perceptual model and clipping remain intact. B1/B2 share original and new initialization tensors; B2 adds only the support scoring branch and center rule.

Historical evaluation wrote PNG and reported SIU3R depth scale/shift-aligned scores. This experiment re-evaluates B0/B1/B2 with a single float-RGB evaluator (skimage SSIM, LPIPS-VGG, image-mean PSNR), and reports RAW metric Depth MAE/RMSE without fitting ground-truth depth. Historical scores are reference only. Aggregation is per-view mean, plus per-room (sceneXXXX prefix) paired bootstrap10000 confidence intervals. This is one seed; hardware and historical stochastic trajectories may differ even with matched seed42 initialization.

Authorized chain: B0 unified evaluation → B1 smoke → B2 smoke → B1 fresh4 + evaluation → B2 fresh4 + evaluation → report/real figures. Smoke uses the full4172-step schedule at selected offsets but its weights are never continued. All formal loss curves remain complete at each rank. Failed smoke stops the chain; job RUNNING is not a smoke pass.
