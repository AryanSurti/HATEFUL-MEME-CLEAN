"""Start one archived experiment with the inputs previously supplied by Colab."""
import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
RUNS = ("no_bias", "no_ti_edges", "no_global", "no_conflict_loss_only", "no_graph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--data", type=Path, required=True, help="Directory with train.jsonl and dev.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this training run")
    args = parser.parse_args()
    folder = args.out.expanduser().resolve()
    data = args.data.expanduser().resolve()
    if folder.exists() or HERE in folder.parents:
        parser.error("Choose a new output directory outside the published ablations.")
    for name in ("train.jsonl", "dev.jsonl"):
        split = data / name
        if not split.is_file():
            parser.error(f"Missing split file {split}")
        with split.open(encoding="utf-8") as stream:
            example = json.loads(stream.readline())
        image = data.parent / example["img"]
        if not image.is_file():
            parser.error(f"Missing image {image}. See the layout in the ablations README.")

    run = HERE / args.run
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=False)
    runpy.run_path(str(run / "training.py"), init_globals={
        "DATA": data,
        "folder": folder,
        "history": [],
        "variant": settings["variant"],
        "aux_weight": settings["aux_weight"],
    }, run_name="__main__")


if __name__ == "__main__":
    main()
