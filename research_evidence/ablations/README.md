# Graphormer ablations · seed 42

These five runs used 8,500 training examples and 500 development examples. Each score is the maximum development AUROC over the completed epochs in that run. Epochs start at 1.

| Run | Dev AUROC | Best epoch | Completed | Run record |
|---|---:|---:|---:|---|
| [no_bias](no_bias/) | 0.735872 | 12 | 20 | [Early stopping](no_bias/summary.json) |
| [no_ti_edges](no_ti_edges/) | 0.731360 | 4 | 12 | [Early stopping](no_ti_edges/summary.json) |
| [no_global](no_global/) | 0.727392 | 11 | 17 | [Manual interruption](no_global/status.txt) |
| [no_conflict_loss_only](no_conflict_loss_only/) | 0.721424 | 4 | 12 | [Early stopping](no_conflict_loss_only/summary.json) |
| [no_graph](no_graph/) | 0.715744 | 5 | 13 | [Early stopping](no_graph/summary.json) |

The `no_global` run stopped manually during epoch 18. Only epochs 1–17 enter the calculation. The `no_bias` run reached the patience limit at epoch 20, which was also the maximum duration.

## What changed

| Variant | Change from the original architecture |
|---|---|
| [no_bias](no_bias/training.py) | Set the additive graph attention bias to zero. All four dense attention layers still run. |
| [no_ti_edges](no_ti_edges/training.py) | Exclude explicit text–image edges when computing the bias. Dense cross-modal attention remains available. |
| [no_global](no_global/training.py) | Mask the global node as an attention key and zero the global readout before classification. |
| [no_conflict_loss_only](no_conflict_loss_only/training.py) | Set the auxiliary BCE coefficient to zero. Keep conflict features, cosine distance and the similarity objective. The original script calls this variant `no_conflict`. |
| [no_graph](no_graph/training.py) | Bypass all four attention layers. Keep graph construction, node projection, normalization, pooling and the classifier. |

The original checkpoint's recorded development AUROC of 0.749584 is a historical reference. These runs use the original nominal training settings. The series contains one seed and no new full-model control. The ranking describes these runs and cannot establish statistical significance or isolate a causal effect.

## Checkpoint downloads

The five selected checkpoint binaries are published as [GitHub Release assets](https://github.com/AryanSurti/HATEFUL-MEME-CLEAN/releases/tag/checkpoints-2026-12-23). Each download reference records the verified file identity, best epoch and score.

- [no_bias checkpoint](no_bias/CHECKPOINT.md)
- [no_ti_edges checkpoint](no_ti_edges/CHECKPOINT.md)
- [no_global checkpoint](no_global/CHECKPOINT.md)
- [no_conflict_loss_only checkpoint](no_conflict_loss_only/CHECKPOINT.md)
- [no_graph checkpoint](no_graph/CHECKPOINT.md)

## Files and verification

Each folder includes the original `training.py`, `settings.json` and `history.csv`. Four runs have a `summary.json`. The interrupted run has a `status.txt`. The [run table](results.csv) preserves the exported stopping status. The [combined table](../results.csv) also lists the original checkpoint and CLIP baselines.

Run this check from the repository root with Python 3. It reads the 74 logged epochs, checks the summaries and compares the two tables. It requires neither a GPU nor the dataset. The histories contain per-epoch scores, so independent AUROC calculation from individual ablation predictions is outside the scope of this check.

```bash
python research_evidence/verification/verify_ablations.py
```

## Repeating one run

The original Colab exports use five variables supplied by the notebook. [run.py](run.py) provides them for a fresh run. Install the [project dependencies](../../requirements.txt), use a CUDA GPU and obtain the benchmark through an authorized source. The recorded environment used a Tesla T4, PyTorch `2.14.1+cu130` and Transformers `4.57.6`.

Use a directory containing `train.jsonl` and `dev.jsonl`. The archived loader resolves each record's `img` field from the **parent** of that directory. For example, with `/data/splits/train.jsonl` and an image field of `img/123.png`, the image must be at `/data/img/123.png`.

```bash
python research_evidence/ablations/run.py no_bias --data /data/splits --out /runs/no_bias_seed42
```

Replace `no_bias` with a run name in the table and choose a new output directory for each run. The script starts training for up to 20 epochs with patience 8, batch size 16, accumulation 2 and FP32. It writes the history and checkpoint files separately from the published evidence. A new run can produce different scores.
