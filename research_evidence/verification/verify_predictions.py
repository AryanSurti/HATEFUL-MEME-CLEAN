"""Recompute manuscript ranking metrics from saved predictions; no inference."""
from pathlib import Path
import argparse
import csv
import math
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

# The development-selected threshold is computed from the original scores.
# This is a post hoc operating-point analysis, not independent validation.
def confusion_counts(threshold):
    tp = sum(y == 1 and p >= threshold for y, p in zip(labels, scores))
    tn = sum(y == 0 and p < threshold for y, p in zip(labels, scores))
    fp = sum(y == 0 and p >= threshold for y, p in zip(labels, scores))
    fn = sum(y == 1 and p < threshold for y, p in zip(labels, scores))
    return tp, tn, fp, fn


def youden_numerator(counts):
    tp, tn, fp, fn = counts
    # Integer numerator of TPR - FPR over the common denominator P * N.
    return tp * (tn + fp) - fp * (tp + fn)


def print_operating_point(name, threshold, counts):
    tp, tn, fp, fn = counts
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn)
    print(f"Development {name} (threshold {threshold:.17g}):")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"Precision={precision:.2%}")
    print(f"Recall={recall:.2%}")
    print(f"F1={f1:.2%}")
    print(f"Specificity={specificity:.2%}")
    print(f"Youden's index={recall + specificity - 1:.3f}")


if args.operating_point:
    # Scores are in [0, 1]; the value above the maximum also represents
    # the all-negative operating point.
    candidates = sorted(set(scores) | {math.nextafter(max(scores), math.inf)})
    evaluated = [(t, confusion_counts(t)) for t in candidates]
    best_j = max(youden_numerator(c) for _, c in evaluated)
    best = [(t, c) for t, c in evaluated if youden_numerator(c) == best_j]
    assert len(best) == 1, "Expected a unique Youden-index maximizer."
    selected, selected_counts = best[0]
    default_counts = confusion_counts(0.5)
    print_operating_point("default operating point", 0.5, default_counts)
    print_operating_point("Youden-selected operating point", selected, selected_counts)
    assert default_counts == (87, 222, 28, 163)
    assert selected_counts == (193, 163, 87, 57)
    assert abs(selected - 0.2673332989215851) < 1e-12
    assert confusion_counts(0.26733) == selected_counts
    assert best_j == 26500
    print("AUROC and average precision are unchanged.")
    print("Threshold selected and evaluated on the same development records; "
          "not independently validated.")

with (root / "v2_test_predictions.csv").open(newline="") as f:
    test = list(csv.DictReader(f))
assert len(test) == len({r["id"] for r in test}) == 1000
assert all(0 <= float(r["prob_hateful"]) <= 1 for r in test)
print("Test: 1000 predictions; no labels; no test AUROC.")
