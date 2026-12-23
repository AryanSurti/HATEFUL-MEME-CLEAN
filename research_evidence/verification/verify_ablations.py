"""Check saved seed-42 histories, run records and both result tables."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "ablations"
EXPECTED = {"no_bias", "no_ti_edges", "no_global", "no_conflict_loss_only", "no_graph"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    table = read_csv(RUNS / "results.csv")
    combined = read_csv(ROOT / "results.csv")
    check(len(table) == len(EXPECTED) and {r["variant"] for r in table} == EXPECTED,
          "Expected each of the five ablations exactly once")
    total = 0
    for row in table:
        name = row["variant"]
        run = RUNS / name
        config = read_json(run / "settings.json")
        loss_only = name == "no_conflict_loss_only"
        required = {"seed": 42, "batch_size": 16, "accumulation": 2, "precision": "fp32",
                    "variant": "no_conflict" if loss_only else name,
                    "aux_weight": 0.0 if loss_only else 0.3}
        check(required.items() <= config.items(), f"{name} has unexpected settings")
        check((run / "training.py").is_file(), f"{name} is missing the training source")
        history = read_csv(run / "history.csv")
        n = len(history)
        check(0 < n <= 20 and n == int(row["epochs_completed"]), f"{name} epoch count")
        for i, h in enumerate(history, 1):
            check(int(h["epoch"]) == i and 0 <= float(h["dev_auc"]) <= 1
                  and math.isfinite(float(h["train_loss"])), f"{name} invalid epoch {i}")
        peak = max(history, key=lambda h: float(h["dev_auc"]))
        epoch, score = int(peak["epoch"]), float(peak["dev_auc"])
        source = f"ablations/{name}/history.csv"
        matches = [r for r in combined if r["source"] == source]
        check(len(matches) == 1, f"{name} must appear once in the combined table")
        for record, key in [(row, "best_dev_auc"), (matches[0], "dev_auroc")]:
            check(int(record["best_epoch"]) == epoch and record[key] == f"{score:.6f}",
                  f"{name} best result differs from history")
        if name == "no_global":
            note = (run / "status.txt").read_text(encoding="utf-8").lower()
            check(n == 17 and "interrupted during epoch 18" in note
                  and row["status"] == "interrupted_during_epoch_18", f"{name} stopping status")
        else:
            summary = read_json(run / "summary.json")
            check(config.items() <= summary.items() and summary["epochs_completed"] == n
                  and summary["best_epoch"] == epoch and summary["best_dev_auc"] == score,
                  f"{name} inconsistent summary")
            check(row["status"] == "early_stopping" and n - epoch == 8, f"{name} patience")
        print(f"{name:23} {score:.6f}  best epoch {epoch:2}  completed {n:2}  {row['status']}")
        total += n
    check(total == 74, "Expected 74 completed epochs in the archived series")
    print(f"Verified {len(table)} histories and {total} completed epochs.")


if __name__ == "__main__":
    main()
