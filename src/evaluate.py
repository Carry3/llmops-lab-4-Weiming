"""Compare base and adapter predictions on the same held-out examples."""

import json
from pathlib import Path

from . import config
from .data import LABELS, classification_prompt, load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    from peft import PeftModel

    model = PeftModel.from_pretrained(load_base_model(model_name), adapter_path)
    return model, load_tokenizer(adapter_path)


def predict(model, tokenizer, text):
    """Decode only generated tokens, never labels listed in the prompt."""
    import torch

    inputs = tokenizer(classification_prompt(text), return_tensors="pt")
    input_ids = inputs["input_ids"]
    prompt_length = len(input_ids[0])
    model.eval()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    completion = (
        tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True)
        .strip()
        .lower()
    )
    for label in LABELS:
        if completion == label or completion.startswith(label + " "):
            return label
    return "unknown"


def evaluate_model(model, tokenizer, test_data):
    predictions = [
        {**example, "prediction": predict(model, tokenizer, example["text"])}
        for example in test_data
    ]
    correct = sum(p["label"] == p["prediction"] for p in predictions)
    return {
        "total_examples": len(predictions),
        "correct_predictions": correct,
        "accuracy": correct / len(predictions) if predictions else 0.0,
        "predictions": predictions,
    }


def main():
    test_data = load_dataset(config.TEST_PATH)
    base = load_base_model(config.MODEL_NAME)
    tokenizer = load_tokenizer(config.MODEL_NAME)
    base_results = evaluate_model(base, tokenizer, test_data)
    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    results = {
        "base_model": base_results,
        "fine_tuned_model": evaluate_model(model, tokenizer, test_data),
    }
    Path("evaluation_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
