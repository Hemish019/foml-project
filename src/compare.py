"""Compare base and LoRA scores from matching evaluation runs."""
import argparse
import csv
import json
from pathlib import Path

from .config import ROOT

METRICS = ("rouge1", "rouge2", "rougeL", "bleu")


def compare(base, lora):
    if base["model"] != "base" or lora["model"] != "lora":
        raise ValueError("Provide the base evaluation first and the LoRA evaluation second.")
    if base["evaluation"] != lora["evaluation"] or base["count"] != lora["count"]:
        raise ValueError("Evaluation settings or examples differ. Evaluate both models with identical settings.")
    return [(key, base["metrics"][key], lora["metrics"][key]) for key in METRICS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "results/base.json")
    parser.add_argument("--lora", type=Path, default=ROOT / "results/lora.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/comparison.csv")
    args = parser.parse_args()
    rows = compare(json.loads(args.base.read_text()), json.loads(args.lora.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "base", "lora", "difference"])
        for key, base, lora in rows:
            writer.writerow([key, f"{base:.4f}", f"{lora:.4f}", f"{lora-base:.4f}"])
            print(f"{key:8} base={base:.4f}  lora={lora:.4f}  difference={lora-base:+.4f}")
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
