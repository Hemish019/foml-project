"""Load the base model or a saved LoRA adapter."""
from pathlib import Path


def load_model(model_id, quantized=True, adapter=None, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if quantized and not torch.cuda.is_available():
        raise RuntimeError("4-bit mode requires a CUDA GPU. Use --full-precision for CPU evaluation.")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if quantized:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantized:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    if training:
        from peft import prepare_model_for_kbit_training
        if quantized:
            model = prepare_model_for_kbit_training(model)
    if adapter:
        from peft import PeftModel
        if not (Path(adapter) / "adapter_config.json").is_file():
            raise ValueError(f"No adapter_config.json found in {adapter}")
        model = PeftModel.from_pretrained(model, str(adapter))
    return model, tokenizer
