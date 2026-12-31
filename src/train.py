"""Train a response-only LoRA adapter on the prepared Bitext split."""
import argparse
from functools import partial
from pathlib import Path

from .config import ROOT, load_plan, write_json
from .data import read_split
from .prompts import collate_examples, encode_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/tinyllama_lora")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    from .model import load_model

    plan = load_plan()
    set_seed(plan["seed"])
    model, tokenizer = load_model(plan["model_id"], training=True)
    model.config.use_cache = False
    config = LoraConfig(
        r=plan["lora_rank"], lora_alpha=plan["lora_alpha"],
        lora_dropout=plan["lora_dropout"], target_modules=["q_proj", "v_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    def dataset(name):
        rows = read_split(args.splits / f"{name}.jsonl")
        return Dataset.from_list([
            encode_example(tokenizer, row, plan["max_length"]) for row in rows
        ])

    supports_bf16 = torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(args.output / "trainer"),
        per_device_train_batch_size=plan["batch_size"],
        per_device_eval_batch_size=plan["batch_size"],
        gradient_accumulation_steps=plan["gradient_accumulation_steps"],
        learning_rate=plan["learning_rate"],
        num_train_epochs=plan["epochs"],
        weight_decay=0.01,
        eval_strategy="steps", eval_steps=10, logging_steps=5,
        save_strategy="no", report_to="none",
        bf16=supports_bf16, fp16=not supports_bf16,
        seed=plan["seed"], data_seed=plan["seed"],
    )
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=dataset("train"), eval_dataset=dataset("validation"),
        data_collator=partial(collate_examples, pad_token_id=tokenizer.pad_token_id),
    )
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    write_json(args.output / "log_history.json", trainer.state.log_history)
    write_json(args.output / "run_config.json", {
        "plan": plan, "loss": "response tokens only", "adapter": str(adapter_dir),
    })
    print(f"Saved adapter and training history to {args.output}")


if __name__ == "__main__":
    main()
