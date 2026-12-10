"""Base model and LoRA preparation helpers; imports stay lazy for unit tests."""


def load_tokenizer(model_name):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if hasattr(tokenizer, "pad_token") and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=4,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
    )


def prepare_model_for_training(model):
    from peft import get_peft_model

    return get_peft_model(model, create_lora_config())
