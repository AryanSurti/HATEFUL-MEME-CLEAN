"""Recompute manuscript ranking metrics from saved predictions; no inference."""
from pathlib import Path
import argparse
import csv
from sklearn.metrics import average_precision_score, roc_auc_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--operating-point", action="store_true",
                    help="Reproduce the manuscript Section IV-B threshold analysis.")
args = parser.parse_args()

root = Path(__file__).resolve().parents[1] / "predictions"
with (root / "v2_original_dev_predictions.csv").open(newline="") as f:
    dev = list(csv.DictReader(f))
assert len(dev) == len({r["id"] for r in dev}) == 500
labels = [int(r["label"]) for r in dev]
scores = [float(r["prob_hateful"]) for r in dev]
assert set(labels) == {0, 1} and sum(labels) == 250
assert all(0 <= p <= 1 for p in scores)
auc = roc_auc_score(labels, scores)
ap = average_precision_score(labels, scores)
print(f"Development AUROC: {auc:.6f}")
print(f"Development average precision: {ap:.5f}")
assert abs(auc - 0.749968) < 1e-8
assert abs(ap - 0.7081526005574954) < 1e-8

# The paper discusses decision behavior separately from ranking performance.
# Keep the default output focused on AUROC and AP.
if args.operating_point:
    tp = sum(y == 1 and p >= 0.5 for y, p in zip(labels, scores))
    tn = sum(y == 0 and p < 0.5 for y, p in zip(labels, scores))
    fp = sum(y == 0 and p >= 0.5 for y, p in zip(labels, scores))
    fn = sum(y == 1 and p < 0.5 for y, p in zip(labels, scores))
    print("Development operating point (threshold 0.5):")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"Precision={tp / (tp + fp):.2%}")
    print(f"Recall={tp / (tp + fn):.2%}")
    print(f"F1={2 * tp / (2 * tp + fp + fn):.2%}")
    print(f"Specificity={tn / (tn + fp):.2%}")
    assert (tp, tn, fp, fn) == (87, 222, 28, 163)

with (root / "v2_test_predictions.csv").open(newline="") as f:
    test = list(csv.DictReader(f))
assert len(test) == len({r["id"] for r in test}) == 1000
assert all(0 <= float(r["prob_hateful"]) <= 1 for r in test)
print("Test: 1000 predictions; no labels; no test AUROC.")
