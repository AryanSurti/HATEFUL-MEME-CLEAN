"""CPU-only check of saved predictions; no checkpoint inference."""
from pathlib import Path
import csv
from sklearn.metrics import roc_auc_score, accuracy_score

root = Path(__file__).resolve().parents[1] / "predictions"
with (root / "v2_original_dev_predictions.csv").open() as f:
    dev = list(csv.DictReader(f))
assert len(dev) == len({r["id"] for r in dev}) == 500
labels = [int(r["label"]) for r in dev]
scores = [float(r["prob_hateful"]) for r in dev]
assert set(labels) == {0, 1} and all(0 <= p <= 1 for p in scores)
auc = roc_auc_score(labels, scores)
acc = accuracy_score(labels, [int(p >= .5) for p in scores])
print(f"Development AUROC: {auc:.6f}; accuracy: {acc:.4f}")
assert abs(auc - .749968) < 1e-8 and abs(acc - .618) < 1e-8
with (root / "v2_test_predictions.csv").open() as f:
    test = list(csv.DictReader(f))
assert len(test) == len({r["id"] for r in test}) == 1000
assert all(0 <= float(r["prob_hateful"]) <= 1 for r in test)
print("Test: 1000 predictions; no labels; no test AUROC.")
