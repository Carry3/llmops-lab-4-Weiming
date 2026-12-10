from types import SimpleNamespace

import pytest

from src import evaluate


def test_predict_decodes_only_continuation():
    class FakeTokenizer:
        eos_token_id = 0

        def __call__(self, text, return_tensors):
            return {"input_ids": [[1, 2, 3]]}

        def decode(self, tokens, skip_special_tokens):
            assert tokens == [4]
            return "database"

    model = SimpleNamespace(eval=lambda: None, generate=lambda **kw: [[1, 2, 3, 4]])
    assert evaluate.predict(model, FakeTokenizer(), "Database failed") == "database"


def test_evaluation_counts_exact_predictions(monkeypatch):
    monkeypatch.setattr(evaluate, "predict", lambda m, t, text: "database")
    result = evaluate.evaluate_model(
        None,
        None,
        [
            {"text": "one", "label": "database"},
            {"text": "two", "label": "networking"},
        ],
    )
    assert result["total_examples"] == 2
    assert result["correct_predictions"] == 1
    assert result["accuracy"] == pytest.approx(0.5)
    assert evaluate.evaluate_model(None, None, [])["accuracy"] == 0
