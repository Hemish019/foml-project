"""Generate a support reply with a base model or saved adapter."""
import argparse
from pathlib import Path

from .config import load_plan
from .prompts import format_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--full-precision", action="store_true")
    args = parser.parse_args()
    import torch
    from .model import load_model

    plan = load_plan()
    model, tokenizer = load_model(
        plan["model_id"], quantized=not args.full_precision, adapter=args.adapter
    )
    model.eval()
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(format_prompt(args.prompt), return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=plan["max_new_tokens"],
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
    print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
