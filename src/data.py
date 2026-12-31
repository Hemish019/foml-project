"""Prepare a repeatable split of the first rows in the Bitext CSV."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .config import ROOT, load_plan, write_json


def split_indices(size, fraction, seed):
    import numpy as np

    if size < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two rows and a validation fraction between 0 and 1.")
    count = math.ceil(size * fraction)
    if count >= size:
        raise ValueError("The validation split leaves no training rows.")
    indices = np.random.default_rng(seed).permutation(size).tolist()
    return indices[count:], indices[:count]


def read_rows(path, limit):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"instruction", "response"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain instruction and response columns.")
        rows = []
        for index, row in enumerate(reader):
            if index >= limit:
                break
            rows.append({"row_id": index, **row})
    if len(rows) != limit:
        raise ValueError(f"Requested {limit} rows, found {len(rows)}.")
    if any(not row["instruction"] or not row["response"] for row in rows):
        raise ValueError("Selected rows contain empty instructions or responses.")
    return rows


def prepare(output):
    plan = load_plan()
    source = ROOT / plan["dataset"]
    rows = read_rows(source, plan["sample_size"])
    train, validation = split_indices(len(rows), plan["validation_fraction"], plan["seed"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, indices in (("train", train), ("validation", validation)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for index in indices:
                stream.write(json.dumps(rows[index], ensure_ascii=False) + "\n")
    manifest = {
        "source": plan["dataset"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sample_size": len(rows),
        "seed": plan["seed"],
        "validation_fraction": plan["validation_fraction"],
        "train_count": len(train),
        "validation_count": len(validation),
        "algorithm": "numpy.random.default_rng permutation, validation indices first",
        "train_row_ids": train,
        "validation_row_ids": validation,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def read_split(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits")
    args = parser.parse_args()
    manifest = prepare(args.output)
    print(f"Prepared {manifest['train_count']} training and {manifest['validation_count']} validation rows in {args.output}")


if __name__ == "__main__":
    main()
