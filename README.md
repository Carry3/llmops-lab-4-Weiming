# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report (measured)

```text
Base Model
Accuracy: 0.00% (0 / 6)

Fine-Tuned Model
Accuracy: 0.00% (0 / 6)
```

See `evaluation_results.json` for every held-out example and prediction.
Both models generated no recognized category, recorded as `unknown` and counted
as incorrect. Evaluation decodes only the generated continuation, so category
names in the input instruction cannot inflate accuracy.

Training used the supplied six examples, one epoch, seed 42, learning rate
0.0002, batch size 2, and CPU. LoRA targets GPT-2 `c_attn`, with rank 4,
alpha 16, and dropout 0.05. Only 64 of 102,778 parameters were trainable (0.0623%).
The three training steps completed with mean training loss 10.8182.
The saved adapter and tokenizer are in `artifacts/model/`.

1. Fine-tuning did not improve accuracy in this run. Three small gradient steps
   do not establish that LoRA is ineffective in general.
2. All six examples were difficult because neither model reliably emitted any
   valid label. Deployment/configuration and database/networking also overlap
   semantically, but this run cannot quantify those distinctions.
3. One training example per class gives almost no linguistic or failure-mode
   coverage. The tiny model and short training run limit learning further.
4. Add many diverse, independently labeled examples per class, clarify overlaps,
   and create separate train/validation/test splits. Tune epochs and learning
   rate on validation data, leaving the test set untouched.
5. Six held-out examples yield an unstable estimate. Unconstrained greedy
   generation can emit invalid labels. This demonstrates the engineering
   workflow, not a usable classifier. Constrained decoding or a classification
   head could be investigated as a separately evaluated extension.

## Validation and AI assistance

`make check`: Ruff passed and 13 tests passed. Initial starter tests had 11 failures.
Tests cover exact accuracy counting, prompt/continuation separation, padding
masking, invalid data, PEFT wrapping, and adapter persistence without downloading
models. Placeholder tests with invalid fakes were corrected to mock dependencies.
Real `make train` and `make evaluate` runs also completed.

`numpy<2`, Arrow 17, and Pandas 2.2.3 keep the course's Torch 2.2.2 dependency
compatible with fresh installations. Codex assisted implementation and test
review. GitHub Copilot was not used.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
