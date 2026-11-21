# Matched B0/B1/B2 protocol

- Same original fresh4 checkpoint, seed31415, batch1, 1024 tokens × 64 children, SH1, processed256, Context2 + training Novel2.
- Hash-selected 16 training physical rooms, one window each. Independent8 physical rooms, two windows per room, Context2 + Novel4. Independent rooms exclude the complete original training manifest, historical diagnostic8 and representative128. Exact IDs and common order live in configuration.json.
- 2000 updates per arm, AdamW betas(.9,.95), eps1e-8, weight decay .05 for matrices / zero for vectors; LR1e-4, warmup100, cosine to .1×LR; gradient clip1; bfloat16 decoder autocast, support/renderer/loss fp32.
- Freeze VGGT and all encoder-side feature/memory/eye mixing; cache their Context-only outputs once. Preserve original FPS and radius. Train all 12 geometry blocks, anchor feature initialization, learned parent tokens, original geometry head, all 6 appearance blocks, appearance tokens/head, new MLP. Geometry is never cached as a fixed training target.
- Only L1 + .2 explicit differentiable SSIM loss + .05 VGG LPIPS. No depth/normal/pointmap/semantic/GS GT supervision; GT render cameras are supervision metadata, not model inputs. Depth files opened only in evaluation.
- Stage A: strict checkpoint load; all-context initial GS and predicted-camera RGB parity; finite positions/count; 12-update real single-batch fit; nonzero output, hidden and rotation/scale gradients. Then restore every trainable tensor, optimizer and RNG before Stage B. Failure stops the job rather than silently reducing requirements.
- Stage B: 2000 matched updates, evaluate at0/250/500/.../2000. Report Context PSNR, Novel PSNR/SSIM/LPIPS, valid GT depth MAE/RMSE in meters, physical-room mean. No Sim3/ICP or depth rescale to GT.
- Single-seed Stage B is method selection, not a final held-out test. Continue signal: B2 has ≥.3dB mean Novel PSNR gain over both B0/B1, paired physical-room bootstrap95% lower bounds>0, and LPIPS improves against both. Other metrics are reported, never hidden. This gate only recommends more paired seeds and new unused scenes, never automatic full retraining.
- Single cold frontend timing and cached live geometry+appearance decoder timing are reported separately. Peak train allocated bytes and wall time include explicit scope. No inference GS refinement/TTO.
- One A6000 GPU / 128GB CPU memory requested. Train/evaluation/figures/report execute sequentially in the same sealed job. Final checkpoint includes model, optimizer, RNG, bound and full configuration. Original fresh4 and existing results remain untouched.

After submission: workspace AGENTS.md permits one bounded scheduler status check, then stop polling. GPU tests and metrics remain PENDING until an actual completion receipt exists.
