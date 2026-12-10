"""Dataset loading, validation, and causal language-model tokenization."""

import json
from pathlib import Path

from .config import MAX_LENGTH

LABELS = (
    "performance",
    "authentication",
    "database",
    "networking",
    "deployment",
    "configuration",
)


def load_dataset(path):
    """Read a nonempty list and validate every example before training."""
    dataset = json.loads(Path(path).read_text())
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("dataset must be a non-empty JSON list")
    return [prepare_example(example) for example in dataset]


def prepare_example(example):
    """Normalize whitespace and reject unsupported or missing labels."""
    if not isinstance(example, dict):
        raise ValueError("example must be a dictionary")
    text, label = example.get("text"), example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not isinstance(label, str) or label.strip().lower() not in LABELS:
        raise ValueError("label must be one of the supported issue categories")
    return {"text": text.strip(), "label": label.strip().lower()}


def classification_prompt(text):
    """Use the same instruction during training and evaluation."""
    return f"Classify the issue as one of {', '.join(LABELS)}.\nIssue: {text}\nLabel:"


def tokenize_dataset(dataset, tokenizer):
    """Create causal labels and exclude padding tokens from the loss."""
    result = []
    for example in dataset:
        example = prepare_example(example)
        text = classification_prompt(example["text"]) + " " + example["label"]
        text += getattr(tokenizer, "eos_token", "") or ""
        encoded = tokenizer(
            text, truncation=True, max_length=MAX_LENGTH, padding="max_length"
        )
        encoded["labels"] = [
            token if mask else -100
            for token, mask in zip(encoded["input_ids"], encoded["attention_mask"])
        ]
        result.append(encoded)
    return result
