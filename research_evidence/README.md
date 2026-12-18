# Research evidence — 18 December 2026

This folder records the original Graphormer V2 checkpoint result, saved-prediction evaluation, baselines, and four single-seed ablations for *Graph-Based Multimodal Fusion with Conflict Modeling for Hateful Meme Detection*.

## Results

All scores are development AUROC, not test AUROC.

| Experiment | AUROC | Evidence |
|---|---:|---|
| Original Graphormer (recorded) | 74.9584% | Original checkpoint metadata in saved notebook output |
| Original Graphormer (saved-prediction verification) | 74.9968% | 500 labeled predictions, recomputed |
| Frozen CLIP + MLP | 72.8904% | Saved notebook evaluation output |
| Fine-tuned CLIP + MLP | 71.8480% | History, summary, checkpoint metadata |
| No Graph | 71.2368% | History, checkpoint metadata; derived summary |
| No Text–Image Edges | 72.2288% | Best score agrees; final epoch count needs updated file |
| No Global Token | 72.8416% | Author-reported final console; final checkpoint and CSV still needed |
| No Conflict Features / Auxiliary BCE | 70.9416% | History, summary, checkpoint metadata |

## Interpretation

Graphormer and conflict modeling complement each other. Graphormer generates relational text and image representations; the conflict module uses their pooled representations to construct interaction features. The auxiliary classification loss additionally guides shared representations during training. The no-conflict variant zeros the interaction features and cosine-distance classifier input and omits auxiliary BCE, but **retains the similarity loss**. Consequently, that ablation changes both classifier inputs and training supervision. The no-graph variant bypasses the graph reasoning layers; the no-text-image-edges variant removes their edge biases, not all cross-modal attention. The global-token variant masks the global node and zeros its pooled contribution.

The observed scores are consistent with possible complementary benefits, but do not prove mutual dependence, synergy, a causal ranking of contributions, or statistical significance. The original and ablation training conditions differ (microbatch sizes, mixed precision, gradient clipping, stopping procedures); all reported ablations use seed 42. The same 500 development samples are used for model selection. No labeled held-out test AUROC is available.

## Evidence audit and unresolved items

- The uploaded development prediction CSV was checked locally: 500 unique IDs, 250 positives and 250 negatives, AUROC 0.749968, threshold-0.5 accuracy 0.618. The 1,000 test predictions have no labels.
- The original Git LFS pointer was retrieved from the original repository; it lists SHA-256 ca45ef590ea27bdec1081fcb387403a31f480de4b01eb609f2de7d47e22ccd5f and size 2,093,243,057 bytes. The author's earlier Colab verification reported a matching binary hash. The original binary was not supplied in this upload set, so its hash was not recomputed in this audit.
- Uploaded compact checkpoint hashes and stored metadata were independently inspected using PyTorch weights-only loading. These checks establish artifact identity and metadata consistency, not independently rerun ablation inference. The frozen baseline file hash matches its previously recorded LFS identifier; its stored best AUROC (0.729384) differs from saved notebook evaluation (0.728904).
- No Graph: uploaded nine-epoch history and best checkpoint agree. The summary is explicitly derived, not a raw training summary; the author reported a manual stop.
- No Text–Image Edges: uploaded history and summary stop at epoch 9. The author's later console reports 12 epochs and the same best epoch 4 and AUROC. Original files are preserved and later AUROCs transcribed separately.
- No Global Token: uploaded checkpoint and history end at epoch 3 (0.708952). The later author console reports 0.728416 at epoch 4 and eight completed epochs. This final score remains pending replacement checkpoint/history/summary verification.
- Preliminary run labeled `full`: supplied history, summary and checkpoint metadata record 0.724216, epoch 4 of 12. The author describes this as an incorrectly configured/dummy run and reports missing graph computation. The supplied checkpoint contains graph-layer parameter tensors and the supplied notebook's full branch executes graph layers, although parameter presence alone cannot prove execution. The claimed invalidity is not independently established. The run is disclosed in results.csv and the checkpoint manifest; its raw files remain with the author. If eligible, this run may be the more appropriate control for the ablations (and exceeds some, but not all, ablation scores). Do not claim all ablations reduce performance versus a matched full model without resolving this issue or rerunning a matched full control.
- Uploaded histories and summaries are preserved as supplied (text line endings may be normalized). No missing loss values were invented. The final-console CSV is a transcription from author-supplied output, not a generated training file.

## Reproduce the saved-prediction metric

From this folder, install scikit-learn and run:

```sh
python -m pip install scikit-learn
python verification/verify_predictions.py
```

The notebook is a source snapshot with execution outputs and personal execution metadata removed. Selected saved stdout is retained separately. It requires the original research repository, the authorized Hateful Memes dataset and appropriate checkpoints for full GPU inference. See the runtime compatibility fixes. Do not run the notebook's training cells indiscriminately; its default job flag may start training.

No large binary checkpoints, dataset images, raw meme text, or unpublished manuscript are included in this folder. Keep the checkpoint files in controlled storage and verify against the manifest before use. This evidence folder does not replace the existing repository README or model implementation.
