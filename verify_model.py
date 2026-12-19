"""Verify the original checkpoint's file identity, not model performance."""
import argparse
import hashlib
from pathlib import Path

EXPECTED_BYTES = 2093243057
EXPECTED_SHA256 = "ca45ef590ea27bdec1081fcb387403a31f480de4b01eb609f2de7d47e22ccd5f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).resolve().parent / "best_graphormer.pt")
    path = parser.parse_args().model
    if not path.is_file():
        parser.exit(1, f"Checkpoint not found: {path}\n")
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        parser.exit(1, f"Unexpected checkpoint size: {size} bytes. "
                    "If this is a Git LFS pointer, run git lfs pull.\n")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_SHA256:
        parser.exit(1, "Checkpoint SHA-256 does not match the manifest.\n")
    print("Checkpoint file matches the archived size and SHA-256.")
    print("This verifies file identity only. To recompute saved prediction metrics,")
    print("run python research_evidence/verification/verify_predictions.py")


if __name__ == "__main__":
    main()
