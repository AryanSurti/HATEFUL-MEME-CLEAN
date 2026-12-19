# Experimental evidence

Accompanies *Graphormer-Inspired Multimodal Fusion with Conflict Modeling for Hateful Meme Detection*.

## Development ranking

| Configuration | Development AUROC | Evidence |
|---|---:|---|
| Original selected checkpoint | 0.74958 | Epoch 7 checkpoint metadata |
| Same checkpoint, saved predictions | 0.74997 | Recomputed on 500 labeled examples |
| Frozen CLIP + MLP | 0.72890 | Recorded evaluation |
| Fine-tuned CLIP + MLP | 0.71848 | History, summary and checkpoint |

Average precision from the saved development predictions is **0.70815**. The 500 development examples contain 250 of each class. No independent test AUROC is available; the 1,000 test predictions have no labels.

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

## Exploratory component removal

| Configuration | Development AUROC | Best epoch |
|---|---:|---:|
| Original complete architecture (reference) | 0.74958 | 7 |
| Without graph reasoning layers | 0.71237 | 4 |
| Without text–image edge bias | 0.72229 | 4 |
| Without global token | 0.72842 | 4 |
| Without conflict features and auxiliary BCE | 0.70942 | 4 |

The original checkpoint is not a validated matched control. An author-identified diagnostic full-model run was excluded from the experimental results because it was not a valid replication of the original checkpoint or a verified matched control. No validated matched full-model control is available. The no-graph run was manually stopped; the text–image edge archive ends at epoch 9, with later console evidence through epoch 12. The no-global archive ends at epoch 3 (0.708952); the epoch-4 score is supported by final console evidence only. The no-conflict variant retains the similarity loss. Removing text–image edge biases does not eliminate dense cross-modal attention.

The runs use seed 42 and differ in training protocols and stopping conditions. These observations do not establish causal component gains, statistical significance or independent generalization.

## Reproducibility files

- [Results table](results.csv): recorded scores and source status.
- [Saved predictions](predictions/): labels and scores for development; unlabeled test scores.
- [Evaluation and experimental notebook](notebooks/Hateful_Memes_Colab_Corrected.ipynb): reconstructed original evaluation architecture and exploratory training configurations.
- [Archived histories](histories/) and [summaries](summaries/): provenance of recorded best epochs and scores.
- [Verification artifacts](verification/): checkpoint manifest and archived console transcriptions.

Run from the repository root:

```bash
python -m pip install scikit-learn
python research_evidence/verification/verify_predictions.py
python research_evidence/verification/verify_predictions.py --operating-point
```

This recomputes ranking metrics from archived prediction records without new model inference. The default output is AUROC and average precision; add `--operating-point` only to reproduce the threshold-dependent analysis in Section IV-B of the manuscript. The flag computes both the default and Youden-selected operating points; the selected threshold has not been independently validated. The original Git LFS checkpoint is identified in the manifest by SHA-256 and size. Dataset and checkpoint access are needed to perform a new inference run.

The included original training notebook defines the manuscript's architecture. Its public copy omits redundant accuracy and progress output; its training and AUROC-based checkpoint selection logic are unchanged. The evaluation notebook has been curated to use the public repository and remove obsolete demonstration and debugging steps; it has not been rerun end to end after these changes. The supporting archives remain evidence, not a new matched training study.
