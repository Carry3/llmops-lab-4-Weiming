"""Reproducible CPU LoRA training and adapter/tokenizer persistence."""

from pathlib import Path

from .config import get_training_config
from .data import load_dataset, tokenize_dataset
from .model import load_base_model, load_tokenizer, prepare_model_for_training


def create_trainer(model, tokenizer, train_dataset, training_config):
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=2,
        use_cpu=True,
        report_to=[],
        save_strategy="no",
        logging_steps=1,
        seed=training_config.get("seed", 42),
        dataloader_pin_memory=False,
    )
    return Trainer(model=model, args=args, train_dataset=train_dataset)


def train_model():
    from transformers import set_seed

    settings = get_training_config()
    set_seed(settings["seed"])
    tokenizer = load_tokenizer(settings["model_name"])
    dataset = tokenize_dataset(load_dataset(settings["train_path"]), tokenizer)
    model = prepare_model_for_training(load_base_model(settings["model_name"]))
    model.print_trainable_parameters()
    trainer = create_trainer(model, tokenizer, dataset, settings)
    trainer.train()
    save_model(model, settings["output_dir"])
    tokenizer.save_pretrained(settings["output_dir"])
    return model


def save_model(model, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    return str(output_dir)


if __name__ == "__main__":
    train_model()
