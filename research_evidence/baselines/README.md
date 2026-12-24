# CLIP baseline checkpoints

Both files are hosted as [GitHub Release assets](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/tag/checkpoints-2026-12-23). The protocols are separate from the FP32 Graphormer ablations.

## Frozen CLIP + MLP

[Download baseline_clip_mlp_seed42.pt](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/download/checkpoints-2026-12-23/baseline_clip_mlp_seed42.pt)

- Checkpoint AUROC: 0.729384 (recorded evaluation 0.728904)
- Best epoch: Not recorded
- Bytes: 3418342
- SHA-256: `e8544d59a963326a60783aeb1bceb927a159cc4bad168f722683d72c5b68acd1`

## Fine-tuned CLIP + MLP

[Download v2_clip_concat_seed42_best.pt](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/download/checkpoints-2026-12-23/v2_clip_concat_seed42_best.pt)

- Checkpoint AUROC: 0.718480
- Best epoch: 5
- Bytes: 248574139
- SHA-256: `3cf0e378d8cee079323a19e6a38fee9d124b3e0f2df2328c0aa4e53381e95c36`

See the [evidence index](../README.md) and [checkpoint manifest](../verification/checkpoint_manifest.csv) for provenance. The frozen baseline release filename omits the original download suffix ` (1)`, with identical SHA-256.
