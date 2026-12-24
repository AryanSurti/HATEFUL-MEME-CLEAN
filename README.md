# Graphormer-Inspired Multimodal Fusion with Conflict Modeling for Hateful Meme Detection

Research code and experimental evidence accompanying the manuscript by Aryan Surti, A. Somasundaram, M. Raja, and Saravana Kumar.

## Method

The proposed architecture extracts penultimate CLIP ViT-L/14 text-token and image-patch features, constructs a heterogeneous token–patch–global graph, and introduces learned relation and similarity biases into dense attention. Four Graphormer-inspired layers are aggregated using learned weights. The classifier combines pooled graph representations, projected interaction features and cosine distance.

## Development results

| Model | Development AUROC |
|---|---:|
| Proposed — checkpoint metadata (epoch 7) | **0.749584 (74.96%)** |
| Proposed — recomputed from saved predictions | 0.749968 |
| Frozen CLIP + MLP (recorded evaluation) | 0.728904 |
| Fine-tuned CLIP + MLP | 0.718480 |

Average precision from the same saved development predictions: **0.70815**.

Post hoc development threshold selection using Youden's index gives **0.26733**, with recall **77.20%** and F1-score **72.83%** (default threshold: recall 34.80%, F1-score 47.67%). Ranking metrics are unchanged. This operating point is selected and evaluated on the same development partition and is not independently validated. See [operating-point results](research_evidence/README.md#development-set-operating-points).

Both proposed-model rows refer to one checkpoint. The saved predictions give an AUROC 0.000384 above the value in the checkpoint. The reason for this difference is unconfirmed. The benchmark configuration contains 8,500 training and 500 development examples. The development partition is used for checkpoint selection and reporting; there is no verified independent test AUROC. The CLIP baselines use separate training protocols. Each reported training result comes from one seed. No state-of-the-art or operational moderation claim is made.

## Graphormer ablations

Each variant was trained once with seed 42, FP32, batch size 16 and two gradient accumulation steps. Scores are the highest development AUROC observed in each run.

| Variant | Dev AUROC | Best epoch | Completed epochs |
|---|---:|---:|---:|
| [Without structural attention bias](research_evidence/ablations/no_bias/history.csv) | 0.735872 | 12 | 20 |
| [Without token–patch edge biases](research_evidence/ablations/no_ti_edges/history.csv) | 0.731360 | 4 | 12 |
| [Without global context](research_evidence/ablations/no_global/history.csv) | 0.727392 | 11 | 17 (interrupted) |
| [Without the auxiliary conflict loss](research_evidence/ablations/no_conflict_loss_only/history.csv) | 0.721424 | 4 | 12 |
| [Without graph attention layers](research_evidence/ablations/no_graph/history.csv) | 0.715744 | 5 | 13 |

The global-context run was stopped manually during epoch 18. The original epoch-7 checkpoint serves as a historical reference. This series has no new full-model control, so the score differences are descriptive.

[Variant definitions, training scripts and verification](research_evidence/ablations/README.md)

## Reproduce reported development ranking metrics

The saved CSVs are sufficient for this check. Download the [source ZIP](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/archive/refs/heads/main.zip) and open the extracted folder, or use the shell commands below. The clone command skips the large checkpoint download.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AryanSurti/HATEFUL-MEME-CLEAN.git
cd HATEFUL-MEME-CLEAN
```

Run these commands from the repository root.

```bash
python -m pip install scikit-learn
python research_evidence/verification/verify_predictions.py
# Optional: reproduce both decision thresholds
python research_evidence/verification/verify_predictions.py --operating-point
```

This recomputes AUROC and average precision from archived labels and prediction scores, without retraining or performing new inference.

## Research materials

- [Experimental evidence and baseline results](research_evidence/README.md)
- [Recorded results and provenance](research_evidence/results.csv)
- [Original training notebook (AUROC-focused public copy)](Train_Graphormer_v2_Colab.ipynb)
- [Checkpoint evaluation and CLIP baselines](research_evidence/notebooks/Hateful_Memes_Colab_Corrected.ipynb)
- [Architecture and training configuration](TECHNICAL_DOCUMENTATION.txt)
- [Checkpoint verification](PROOF.md)
- [Download the five ablation and two CLIP baseline checkpoints](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/tag/checkpoints-2026-12-23)

For fresh inference, use Part A of the evaluation notebook. It checks the checkpoint against the manifest, imports the original model definitions and saves predictions in a new folder. The separate training notebook starts a new training run if you execute all its cells.

The original Graphormer training source uses batch size 16 and gradient accumulation 2. The optional fine-tuned CLIP baseline uses batch size 2, accumulation 16 and mixed precision. The frozen CLIP baseline uses the code in `src/`. See the [evidence index](research_evidence/README.md) for file availability. The original Hateful Memes benchmark terms govern dataset access.
