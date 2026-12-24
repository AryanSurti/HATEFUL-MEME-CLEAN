# Checkpoint and prediction verification

The manuscript reports a development AUROC of **0.749584** recorded in the selected epoch-7 checkpoint and **0.749968** recomputed from 500 saved development predictions. Average precision from those predictions is **0.70815**. These are two records of the same selected checkpoint, not independent runs.

## Recompute prediction-derived metrics

From the repository root:

```bash
python -m pip install scikit-learn
python research_evidence/verification/verify_predictions.py
```

The script checks the saved labels and scores and recomputes ranking metrics. It does not establish that a fresh inference run reproduces them.

## Check checkpoint identity

`best_graphormer.pt` is tracked with Git LFS. If the binary is available through LFS, run:

```bash
git lfs pull
python verify_model.py
```

The verifier checks the file size and SHA-256 against the archived manifest, without deserializing the checkpoint. A matching hash establishes file identity, not predictive performance. See [checkpoint manifest](research_evidence/verification/checkpoint_manifest.csv) and [archived evidence](research_evidence/README.md) for provenance.

The five ablation checkpoints and the two CLIP baseline checkpoints are hosted in the [research checkpoint release](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/tag/checkpoints-2026-12-23). Their exact hashes and sizes are recorded in the [manifest](research_evidence/verification/checkpoint_manifest.csv). The [ablation index](research_evidence/ablations/README.md) and [baseline index](research_evidence/baselines/README.md) map each file to the appropriate experiment.

For inference, use the [evaluation notebook](research_evidence/notebooks/Hateful_Memes_Colab_Corrected.ipynb). It loads the architecture from [the original training notebook](Train_Graphormer_v2_Colab.ipynb). The test predictions have no labels, so test AUROC is unavailable.
