"""Shared prompt format for training and generation."""
SYSTEM_MESSAGE = "You are a helpful customer support assistant."


def format_prompt(instruction):
    return (
        f"<|system|>\n{SYSTEM_MESSAGE}</s>\n"
        f"<|user|>\n{instruction}</s>\n<|assistant|>\n"
    )


def encode_example(tokenizer, row, max_length):
    """Mask prompt tokens and preserve the response end token."""
    if max_length < 2:
        raise ValueError("max_length must be at least 2.")
    prompt = tokenizer(format_prompt(row["instruction"]), add_special_tokens=True)["input_ids"]
    response = tokenizer(row["response"], add_special_tokens=False)["input_ids"]
    response = response[:max_length - 2] + [tokenizer.eos_token_id]
    prompt = prompt[-(max_length - len(response)):]
    ids = prompt + response
    return {"input_ids": ids, "labels": [-100] * len(prompt) + response}


def collate_examples(rows, pad_token_id):
    import torch

    length = max(len(row["input_ids"]) for row in rows)
    ids, masks, labels = [], [], []
    for row in rows:
        padding = length - len(row["input_ids"])
        ids.append(row["input_ids"] + [pad_token_id] * padding)
        masks.append([1] * len(row["input_ids"]) + [0] * padding)
        labels.append(row["labels"] + [-100] * padding)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
