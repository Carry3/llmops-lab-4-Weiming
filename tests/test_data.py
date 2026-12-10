from src.data import load_dataset, prepare_example, tokenize_dataset


def test_load_dataset():
    dataset = load_dataset("data/train.json")

    assert len(dataset) > 0
    assert {"text", "label"} <= set(dataset[0])


def test_prepare_example():
    result = prepare_example(
        {"text": "Database connection failed.", "label": "database"}
    )

    assert result["text"] == "Database connection failed."
    assert result["label"] == "database"


def test_tokenize_dataset_uses_tokenizer():
    class FakeTokenizer:
        def __call__(self, text, truncation, max_length, padding):
            return {"input_ids": [1, 2], "attention_mask": [1, 1]}

    result = tokenize_dataset(
        [{"text": "A problem", "label": "networking"}], FakeTokenizer()
    )

    assert len(result) == 1
    assert "input_ids" in result[0]
    assert "labels" in result[0]


def test_invalid_examples_are_rejected():
    import pytest

    for example in (
        {},
        {"text": " ", "label": "database"},
        {"text": "issue", "label": "unsupported"},
    ):
        with pytest.raises(ValueError):
            prepare_example(example)


def test_padding_is_excluded_from_loss():
    def tokenizer(text, **kwargs):
        assert "Label: database" in text
        return {"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]}

    result = tokenize_dataset([{"text": "db failed", "label": "database"}], tokenizer)
    assert result[0]["labels"] == [1, 2, -100]
