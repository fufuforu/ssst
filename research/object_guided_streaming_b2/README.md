# Object-guided Streaming TokenScene3D B2

Research snapshot of the current implementation. **Not ready for formal GPU training.**

Each RGB+known-K frame proposes 4096 reconstruction tokens with 16 Gaussian children each. Persistent object queries are matched and fused before object-restricted Gaussian coverage checks select whole reconstruction tokens. Historical tokens are retained and the unified scene is decoded again. Training includes candidate solo and full-scene reconstruction/understanding losses with four-step BPTT.

The full 12-layer A2 reconstruction decoder and six appearance blocks are constructed fresh and trainable. Only the verified pretrained/adapted Omega backbone and SAM remain frozen. The completed A2 task checkpoint is not loaded.

Validation so far:

- 20 CPU tests passed, including compact end-to-end BPTT, rejected-candidate solo gradients, persistent object lifecycle, admission and two-process Gloo gradient averaging.
- Production model construction audited on CPU: 1,117,493,016 trainable and 1,237,554,777 frozen parameters.
- Actual A2 initializer on synthetic single-frame CPU geometry produced 4096 distinct source pixels and centers without repeated anchors.

Pending: real-data threshold calibration, full-width GPU forward/backward, maximum dynamic length stress, four-GPU optimizer/resume checks, short convergence and TensorBoard verification, then four-epoch training. No B2 training job has been submitted.

The implementation currently depends on the sealed A2 code/assets under `/space/mawb` on the research server. This snapshot is **not a self-contained portable release**; model weights, datasets, environments and sealed A2 dependencies are not included. `streaming_v1/` is the copied compatibility code used by B2; its old training entry point is not the B2 entry point.

See [the Chinese implementation and handoff](IMPLEMENTATION_ZH.md), [configuration](config.json), [status](STATUS.json), and [CPU test receipt](CPU_TESTS.json). Run the B2 modules from this directory so its compatibility package takes precedence.

Formal submission is gated on real GPU preflight, maximum-length stress and short-training receipts in `submit_formal.py`. Admission thresholds in the current configuration are provisional and require real-data calibration.
