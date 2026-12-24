# Experimental evidence

Accompanies *Graphormer-Inspired Multimodal Fusion with Conflict Modeling for Hateful Meme Detection*.

## Development ranking

| Configuration | Development AUROC | Evidence |
|---|---:|---|
| Original selected checkpoint | 0.749584 | Epoch 7 checkpoint metadata |
| Same checkpoint, saved predictions | 0.749968 | Recomputed on 500 labeled examples |
| Frozen CLIP + MLP | 0.728904 | Recorded evaluation |
| Fine-tuned CLIP + MLP | 0.718480 | History, summary and checkpoint manifest |

Average precision from the saved development predictions is **0.70815**. The 500 development examples contain 250 of each class. No independent test AUROC is available; the 1,000 test predictions have no labels.

## Graphormer ablations

The [five ablations](ablations/README.md) use FP32, seed 42, batch size 16, gradient accumulation 2 and patience 8. The [run summary](ablations/results.csv) records the best development AUROC, best epoch, completed epochs and stopping status. Four runs reached the early-stopping condition. The global-context run was interrupted during epoch 18 and its result uses the 17 completed epochs.

The original checkpoint predates this series. No additional full-model control was trained in this batch. The ablation folders contain training source, logs, and links to their verified checkpoints. Individual prediction scores for these runs are not included.

## Development-set operating points

| Metric | Default | Youden-selected |
|---|---:|---:|
| Threshold | 0.50000 | 0.26733 |
| Precision | 75.65% | 68.93% |
| Recall | 34.80% | 77.20% |
| Specificity | 88.80% | 65.20% |
| F1-score | 47.67% | 72.83% |
| Youden's index | 0.236 | 0.424 |
| AUROC | 0.74997 | 0.74997 |
| Average precision | 0.70815 | 0.70815 |

The selected threshold is the unique maximizer of Youden's index (TPR minus FPR) over distinct development scores and the all-negative operating point. Its full value is `0.2673332989215851`; the displayed rounding produces the same classifications. Confusion counts (TP, TN, FP, FN) are (87, 222, 28, 163) at the default threshold and (193, 163, 87, 57) at the selected threshold. Both use the same original checkpoint predictions. No weights were changed, no retraining was performed, and no independent threshold validation is available.

## What the files cover

The [results table](results.csv) covers the original checkpoint, two CLIP baselines and five single-seed Graphormer ablations. The baselines use different training protocols. Their scores alone cannot isolate the contribution of an individual Graphormer component.

| Task | Files |
|---|---|
| Check development metrics | [Development predictions](predictions/v2_original_dev_predictions.csv) and [verification script](verification/verify_predictions.py) |
| Inspect unlabeled scores | [Test predictions](predictions/v2_test_predictions.csv) |
| Identify model files | [Checkpoint manifest](verification/checkpoint_manifest.csv) |
| Review recorded evaluations | [Original and frozen CLIP console output](verification/original_and_baseline_console.txt) |
| Check fine-tuned CLIP selection | [Epoch history](histories/v2_clip_concat_seed42_history.csv) and [summary](summaries/v2_clip_concat_seed42_summary.json) |
| Run evaluation or the optional baseline | [Colab notebook](notebooks/Hateful_Memes_Colab_Corrected.ipynb) |

The frozen CLIP evaluation produced 0.728904. Its checkpoint metadata records 0.729384. The results table uses the evaluation output. The fine-tuned CLIP history peaks at 0.718480 in epoch 5.

## Checkpoint availability

The [manifest](verification/checkpoint_manifest.csv) lists eight file identities. Seven ablation and CLIP baseline binaries are published as [GitHub Release assets](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/tag/checkpoints-2026-12-23). Each ablation folder links to its own checkpoint; the [CLIP baseline index](baselines/README.md) links to the two baseline files. The original `best_graphormer.pt` remains tracked by Git LFS; access depends on Git LFS availability.

The frozen baseline was archived as `baseline_clip_mlp_seed42 (1).pt` and published as `baseline_clip_mlp_seed42.pt` with identical bytes. The evaluation notebook also accepts `baseline_clip_mlp_seed42.pt` after verifying the hash. The fine-tuned baseline has a separate history and summary. Batch size 2, accumulation 16 and mixed precision in Part D apply only to that baseline.

For a new evaluation, run Part A with trusted weights and an authorized dataset. The notebook writes each setup's outputs to a fresh folder under `Hateful_Memes_Research_Results/evaluations/` in My Drive. Keep the saved prediction CSVs in this repository unchanged when comparing new runs.

## Verify the ablation histories

From the repository root, run the following command with Python 3. It checks the saved logs and both result tables without loading any model.

```bash
python research_evidence/verification/verify_ablations.py
```

## Recompute metrics

Run from the repository root.

```bash
python -m pip install scikit-learn
python research_evidence/verification/verify_predictions.py
python research_evidence/verification/verify_predictions.py --operating-point
```

This recomputes ranking metrics from archived prediction records without new model inference. The default output is AUROC and average precision; add `--operating-point` to reproduce the threshold analysis. The flag computes both the default and Youden-selected operating points; the selected threshold has not been independently validated. The original Git LFS checkpoint is identified in the manifest by SHA-256 and size. Dataset and checkpoint access are needed to perform a new inference run.

The [original training notebook](../Train_Graphormer_v2_Colab.ipynb) supplies the model definitions. The evaluation notebook has not been rerun end to end after editing.
