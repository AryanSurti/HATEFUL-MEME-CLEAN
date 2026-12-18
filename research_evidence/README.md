# Research Evidence

Experimental results and reproducibility files for *Graph-Based Multimodal Fusion with Conflict Modeling for Hateful Meme Detection*.

## Development set results

| Model | AUROC (%) |
|---|---:|
| Graphormer V2 (original checkpoint) | **74.96** |
| Graphormer V2 (re-evaluation) | **75.00** |
| Frozen CLIP + MLP | 72.89 |
| Fine-tuned CLIP + MLP | 71.85 |
| Without graph reasoning | 71.24 |
| Without text–image edges | 72.23 |
| Without global token | 72.84 |
| Without conflict features and auxiliary BCE | 70.94 |

The original checkpoint was selected at epoch 7. Re-evaluation on 500 development samples yielded an AUROC of 0.749968 and an accuracy of 61.80% at a threshold of 0.5.

## Ablation study

Graphormer and conflict modeling are complementary components. The graph layers learn relationships between text tokens and image patches, while the conflict module constructs interaction features from the pooled graph representations. The auxiliary classification loss also guides the shared representations during training.

The no-conflict experiment removes the interaction features, cosine-distance input and auxiliary BCE loss, but retains the similarity loss. Removing text–image edges eliminates their attention biases rather than blocking cross-modal attention altogether.

The results suggest that both graph reasoning and conflict modeling are useful. However, the differences in training conditions and the use of a single seed (42) limit direct comparisons. These results do not establish statistical significance or an independent ranking of component importance.

## Files

- [Training histories](histories/): epoch-wise loss and development AUROC.
- [Experiment summaries](summaries/): best scores and checkpoint information.
- [Predictions](predictions/): 500 development and 1,000 unlabelled test predictions.
- [Notebook](notebooks/): experimental code and runtime fixes.
- [Verification](verification/): checkpoint manifest, evaluation logs and verification script.
- [Results table](results.csv): full-precision scores and evidence status.

## Verify the development AUROC

Run the following from the `research_evidence` directory:

```bash
pip install scikit-learn
python verification/verify_predictions.py
```

The script recomputes AUROC and accuracy from the saved predictions. It does not perform model inference. The notebook requires the original implementation, dataset and model checkpoints for GPU evaluation.

The original Git LFS checkpoint has SHA-256 `ca45ef590ea27bdec1081fcb387403a31f480de4b01eb609f2de7d47e22ccd5f` (2,093,243,057 bytes). The earlier Colab verification reported a matching hash. Large checkpoint binaries are stored separately.

## Experimental notes

- The no-graph run was manually stopped after nine epochs; its summary was reconstructed from the available evidence.
- The text–image edge history currently ends at epoch 9; the final console log records 12 epochs with the same best score.
- The global-token history and checkpoint currently end at epoch 3. The final console log records 72.8416% at epoch 4; the corresponding final files remain to be added.
- The frozen baseline's stored AUROC is 0.729384; its recorded re-evaluation is 0.728904.
- A preliminary run labelled `full` recorded 0.724216. Its configuration has been questioned, and its suitability as a matched control remains unresolved. The checkpoint contains graph-layer parameters, but their presence alone does not establish that they were used. This run is documented in the results table and checkpoint manifest.
- The original and subsequent training runs differ in microbatch size, mixed precision, gradient clipping and stopping conditions. A matched full-model control and multiple seeds are needed for stronger ablation conclusions.

Test labels are unavailable; no test AUROC is reported. The notebook is a source snapshot with execution outputs and personal metadata removed. Original histories and summaries are retained, with later console results recorded separately.
