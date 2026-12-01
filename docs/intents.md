# Train an intent model from Python

`train_intents()` accepts your intent vocabulary and a dictionary mapping each
example's text to its correct intent:

```python
from akiki.training import train_intents

result = train_intents(
    intents=["billing", "support"],
    examples={
        "Please send my invoice": "billing",
        "I was charged twice": "billing",
        "The application crashes": "support",
        "I cannot sign in": "support",
    },
    base_model="path/to/local/all-MiniLM-L6-v2",
    output_dir="models/my-intents",
)

print(result.output_dir)
print(result.labels)  # ("billing", "support"), in the order you supplied
print(result.best_epoch, result.validation.accuracy)

result  # In a notebook: before-training, selected-epoch, and improvement table
```

Install an authorized local checkout with
`python -m pip install 'akiki[training]'`.
The `training` extra supplies the training runtime dependencies.
Base inference does not require those runtimes.
Importing `train_intents` does not load those optional runtimes.

For grouped examples or soft targets, use `train_classifier()` from
`akiki.training`.
That interface accepts `TrainingExample` objects and local JSONL files.
Import `TrainingExample` from `akiki.training`.
The dictionary interface above accepts text and intent pairs.

## Choose a local base model

Use an existing checkpoint directory, a `LocalModel` descriptor, or an exact
repository name already present in a local Hugging Face cache. Discovery reads
local files only:

```python
from akiki.training import list_local_models

for model in list_local_models():
    print(model.name, model.family.value, model.path)

# Limit discovery to a particular local cache:
models = list_local_models(cache_dir="/path/to/huggingface/hub")
```

By default, discovery checks `HF_HUB_CACHE`, `HF_HOME/hub`
(or `~/.cache/huggingface/hub`), and `AKIKI_MINILM_MODEL`.
Pass a returned descriptor directly as `base_model=models[0]`, or pass an
explicit checkpoint path. Selection is always yours. If an exact repository
name has multiple local revisions, pass the path of the revision you want.
Missing checkpoints raise an error. No weights, tokenizers, configurations,
or remote metadata are fetched; model loading uses `HF_HUB_OFFLINE=1` and
`local_files_only=True`.

The implementation supports:

| Base family | `base_model` when already cached | Readout |
| --- | --- | --- |
| MiniLM-style BERT | `"sentence-transformers/all-MiniLM-L6-v2"` | Normalized masked mean |
| Qwen3.5 | `"Qwen/Qwen3.5-2B"` | Normalized last non-padding token |

Qwen3.5 requires an unquantized safetensors checkpoint.
It also requires a compatible PyTorch runtime and a Transformers build that
provides `Qwen3_5TextModel`.
The trainer loads its text backbone without the vision tower or language-model
output head. It accepts single-file and indexed, sharded local checkpoints. See the
[Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
for the underlying model classes. This implementation does not claim support
for every Transformers architecture.

Ariadne adapts the query's representation so the frozen model can use its
existing latent capabilities. The input affine and the separate intent
classification head are trained; the base parameters stay frozen. The Ariadne
layer does not contain learned skills. The general technique applies to
general-purpose LLMs and typically requires fewer than 1% of their parameters;
the implementation reports actual counts in each export.

## Validation and training settings

Provide at least two distinct intent names and at least one training example
for every intent. Example values must belong to that vocabulary. With the
default automatic validation split, each intent needs at least two independent
examples. Repeated normalized text stays in one split, and conflicting
assignments are rejected. Small input dictionaries establish that the pipeline
runs; model quality needs enough independent, representative data.

For explicit holdouts and settings:

```python
from akiki.training import train_intents
from akiki.training import TrainingConfig

result = train_intents(
    intents=intents,
    examples=training_examples,
    validation_examples=validation_examples,
    test_examples=test_examples,
    base_model="Qwen/Qwen3.5-2B",  # Must already exist in a local cache
    output_dir="models/my-qwen-intents",
    config=TrainingConfig(
        device="cuda:0",
        batch_size=4,
        epochs=20,
        minimum_epochs=8,
    ),
    on_epoch=lambda epoch: print(epoch.epoch, epoch.validation.nll),
)
```

All three example arguments use the same `{text: intent}` structure.
Validation and test text must be disjoint from training text after normalization.
Validation loss selects the saved epoch; the test set is scored afterward.
Inputs are passed verbatim without a chat template or silent truncation.
Use smaller batches for larger backbones or longer inputs.

`output_dir` must be new. A successful fit returns `TrainingResult`, containing
the output path, intent order, epoch history, selected epoch, validation
metrics, optional test metrics, and frozen-backbone hash.

Every run records `result.initial_validation` before the first training update.
A first fit uses the identity input affine and initial random classification head.
Continuation uses the saved affine and head.
Both measurements use the validation split for that run.
Display `result` in a notebook to see a compact before/after table.
`result.validation_improvement` contains `nll_reduction`, `accuracy_gain`, and `macro_f1_gain`, plus reductions
in KL divergence and Brier score when those metrics are available. Positive
values indicate improvement. Gains use the original 0–1 scale; the notebook
formats accuracy gains as percentage points.
`result.history` contains completed training epochs, beginning at epoch 1.
For a first fit, checkpoint selection compares the completed epochs only.
For continuation, the starting adapter also participates in selection.
The trainer scores test examples after it restores the selected adapter.

## Continue training

Pass `resume_from=previous_output_dir` to use saved affine and head parameters.
Use a new `output_dir` for each run.
Keep the frozen checkpoint, tokenizer, model configuration, and label order unchanged.
Continuation uses a fresh optimizer.
If no epoch improves validation loss, it retains the starting adapter and
returns `best_epoch=0`.

Supply the original validation and test dictionaries again for a comparable run.
The direct training API does not restore dataset splits from the export.
Without `validation_examples`, it selects a split from the supplied examples again.
The separate `Specialist.train()` wrapper preserves its original holdouts.

Set `copy_base_model=False` to reference the local checkpoint by symlink.
Keep that checkpoint at its original path for later training and inference.

## Saved exports

Exports contain `adapter.safetensors`, `model_config.json`, and `training.json`.
`base_model/` contains the checkpoint and tokenizer, or a symlink to that checkpoint.
The input affine and classification head stay separate in `adapter.safetensors`.
The training report saves the validation scores and their improvement.
Copied checkpoint shards retain their original names and index.
Training text is not exported.

Compatible MiniLM/BERT exports run with the Akiki engine through
`akiki.decision.MiniLM` or `akiki.decision.DecisionModel`.
Qwen3.5 exports require a matching PyTorch text runtime and the readout specified
in `model_config.json`.
The `akiki` Python binding does not currently expose Qwen3.5 inference.

Keep your training scripts, data dictionaries, and outputs in your own
workspace. This repository contains the reusable API and synthetic framework
tests.
