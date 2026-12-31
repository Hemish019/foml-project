"""Generate responses and score either the base model or a saved adapter."""
import argparse
import hashlib
import json
from pathlib import Path

from .config import ROOT, load_plan, write_json
from .data import read_split
from .metrics import score_predictions
from .prompts import format_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="Saved LoRA adapter directory; omit for base model")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Evaluate the first N validation examples")
    parser.add_argument("--full-precision", action="store_true", help="Disable 4-bit loading")
    args = parser.parse_args()
    import torch
    from .model import load_model

    plan = load_plan()
    rows = read_split(args.splits / "validation.jsonl")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    model, tokenizer = load_model(plan["model_id"], quantized=not args.full_precision, adapter=args.adapter)
    model.eval()
    records = []
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        for row in rows:
            inputs = tokenizer(format_prompt(row["instruction"]), return_tensors="pt").to(device)
            output = model.generate(
                **inputs, max_new_tokens=plan["max_new_tokens"],
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
            answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            records.append({
                "row_id": row["row_id"], "instruction": row["instruction"],
                "reference": row["response"], "prediction": answer,
            })
    metrics = score_predictions([r["prediction"] for r in records], [r["reference"] for r in records])
    evaluation_identity = {
        "model_id": plan["model_id"], "max_new_tokens": plan["max_new_tokens"],
        "quantized": not args.full_precision, "decoding": "greedy",
        "prompt_format": "system-user-assistant-v1",
        "metric_definition": "mean ROUGE F1, no stemming; corpus BLEU 13a, no smoothing, scaled 0-1",
        "rows_sha256": hashlib.sha256(json.dumps([
            [r["row_id"], r["instruction"], r["reference"]] for r in records
        ], ensure_ascii=False).encode()).hexdigest(),
    }
    write_json(args.output, {
        "model": "lora" if args.adapter else "base", "adapter": str(args.adapter) if args.adapter else None,
        "count": len(records), "evaluation": evaluation_identity, "metrics": metrics,
        "examples": records,
    })
    print(json.dumps(metrics, indent=2))
    print(f"Saved {len(records)} responses to {args.output}")


if __name__ == "__main__":
    main()
