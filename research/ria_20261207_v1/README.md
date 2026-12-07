# Reconstruction-aware Identity Association (RIA)

Independent continuation of89557/89567. Read PROTOCOL_ZH.md and REFERENCES_ZH.md.

B0 is unchanged. B0c is matched semantic-only continuation. B1 adds membership-conditioned spatial-token features; B2 adds local Child-GS correspondence and frozen OME token/group/RoPE descriptors; B3 adds geometry evidence to NEW. No additional token history is maintained. Only identity parameters train.

Training: original8337 windows,2Context+2Novel,4epochs,4172 updates,global batch8,seed42. Evaluation: original1860 windows,2Context+4Novel,Online/Final,Context/Novel/All6. Both fixed-B0-history and own-state closed-loop diagnostics are saved. Read HANDOFF_ZH.md for current job state; RUNNING does not mean GPU gate or training succeeded.

Receipts: validation/CPU_VALIDATION.json, ASSET_VALIDATION.json, DIAGNOSTIC_VALIDATION.json; GPU runtime and three-update receipts appear only when executed. Source is sealed by SOURCE_SHA256SUMS. Training restores optimizer and per-rank RNG from committed generations. All outputs remain under this experiment. Original experiments are untouched.

After completion: evaluation/run/SUMMARY.json, RESULTS_ZH.md and COMPLETE.json. Missing final outputs are pending, not a successful result. Baseline replay mismatch fails final acceptance. Original per-window traces and predictions stay on the server. GitHub stores code, protocol, validation, aggregate results and Chinese handoff, never checkpoints/data/optimizer/environment.
