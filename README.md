# Graphormer-Inspired Multimodal Fusion with Conflict Modeling for Hateful Meme Detection

Research code and experimental evidence accompanying the manuscript by Aryan Surti, A. Somasundaram, M. Raja, and Saravana Kumar.

## Method

The proposed architecture extracts penultimate CLIP ViT-L/14 text-token and image-patch features, constructs a heterogeneous token–patch–global graph, and introduces learned relation and similarity biases into dense attention. Four Graphormer-inspired layers are aggregated using learned weights. The classifier combines pooled graph representations, projected interaction features and cosine distance.

## Development results

| Model | Development AUROC |
|---|---:|
| Proposed — selected checkpoint (epoch 7) | **0.74958** |
| Proposed — recomputed from saved predictions | 0.74997 |
| Frozen CLIP + MLP (recorded evaluation) | 0.72890 |
| Fine-tuned CLIP + MLP | 0.71848 |

Average precision from the same saved development predictions: **0.70815**.

Post hoc development threshold selection using Youden's index gives **0.26733**, with recall **77.20%** and F1-score **72.83%** (default threshold: recall 34.80%, F1-score 47.67%). Ranking metrics are unchanged. This operating point is selected and evaluated on the same development partition and is not independently validated. See [operating-point results](research_evidence/README.md#development-set-operating-points).

The original checkpoint and recomputed values refer to the same model, not separate runs. The benchmark configuration contains 8,500 training and 500 development examples. The development partition is used for checkpoint selection and reporting; there is no verified independent test AUROC. Comparisons use unmatched training protocols and one seed. No state-of-the-art or operational moderation claim is made.

## Reproduce reported development ranking metrics

```bash
git clone https://github.com/AryanSurti/HATEFUL-MEME-CLEAN.git
cd HATEFUL-MEME-CLEAN
python -m pip install scikit-learn
python research_evidence/verification/verify_predictions.py
# Optional: reproduce both decision thresholds
python research_evidence/verification/verify_predictions.py --operating-point
```

This recomputes AUROC and average precision from archived labels and prediction scores, without retraining or performing new inference.

## Research materials

- [Experimental evidence and component-removal results](research_evidence/README.md)
- [Recorded results and provenance](research_evidence/results.csv)
- [Original training notebook (AUROC-focused public copy)](Train_Graphormer_v2_Colab.ipynb)
- [Evaluation and experimental notebook](research_evidence/notebooks/Hateful_Memes_Colab_Corrected.ipynb)
- [Architecture and training configuration](TECHNICAL_DOCUMENTATION.txt)
- [Checkpoint verification](PROOF.md)

The original training notebook defines the manuscript architecture. The evaluation notebook uses those definitions; the superseded standalone demonstration has been moved out of the public source tree. The frozen CLIP baseline source is included in `src/`. Dataset access is subject to the original Hateful Memes benchmark terms.
