# Training text classifiers

Ariadne adapts the query's representation so a frozen model can use its existing
latent capabilities. The general technique applies to general-purpose LLMs.
It typically requires training fewer than 1% of the base model's parameters.
The Ariadne layer does not contain learned skills.

This implementation trains text classifiers with PyTorch.
It supports existing local MiniLM-style BERT and Qwen3.5 text checkpoints.
These checkpoint families describe this implementation's current support.

For an intent vocabulary and an `{example_text: correct_intent}` dictionary,
start with [the Python intent API](intents.md). It supports local model
discovery, explicit validation/test dictionaries, and custom training settings.
This guide uses MiniLM/BERT examples with normalized mean pooling.
Qwen3.5 uses its text backbone and a normalized last non-padding token readout.

An input affine transforms the query's word embeddings before the frozen encoder.
A first fit initializes that affine to identity.
A separate classification head reads out label probabilities.

Compatible MiniLM/BERT exports run with the Akiki engine through
`akiki.decision.MiniLM` or `akiki.decision.DecisionModel`.
Qwen3.5 exports require a matching PyTorch text runtime.
The `akiki` Python binding does not currently expose Qwen3.5 inference.

Install the optional training runtimes:

```bash
python -m pip install 'akiki[training]'
```

The base Akiki package uses only its inference dependencies.
The `training` extra installs NumPy, PyTorch, Transformers, and safetensors.
Transformers supplies its tokenizer dependencies.
The training implementation is bundled inside Akiki.

MiniLM-style BERT checkpoints must use GELU, absolute positions, mean pooling,
and L2 normalization. `all-MiniLM-L6-v2` is one supported checkpoint.
Supply its existing local directory with `config.json`, `tokenizer.json`,
and `model.safetensors`.
Qwen3.5 accepts unquantized safetensors weights in one file or indexed shards.
It needs a compatible PyTorch runtime and a Transformers build that provides
`Qwen3_5TextModel`. See [local model selection](intents.md#choose-a-local-base-model).

Model loading uses `local_files_only=True` and `HF_HUB_OFFLINE=1`.
Missing local checkpoint files cause an error.
Package imports and CLI help do not load the training runtimes.

## Supply examples

Each example needs `text` and `label` strings.
Labels are your class names. The task is single-label classification.
`train_classifier()` sorts labels unless you supply `label_order`.
`train_intents()` preserves the supplied intent order.
`Specialist.train()` sorts its intent names.
Optional `group_id` values identify related examples, such as paraphrases or
observations from the same scenario.

JSONL files contain one object per line:

```jsonl
{"text": "Please send me my latest invoice", "label": "billing", "group_id": "invoice-request"}
{"text": "I need a copy of my bill", "label": "billing", "group_id": "invoice-request"}
{"text": "My application keeps crashing", "label": "support", "group_id": "app-crash"}
```

Add independent examples for each label. Other fields, including numeric label
IDs and clean reference text, are ignored. Only `text` enters the encoder.
Text is used verbatim: add any conversation wrapper consistently in your
training examples and inference calls. Inputs exceeding the checkpoint's
position limit raise an error; Akiki does not truncate them.

## Soft target distributions

Examples may include `probabilities`, a mapping from every class name to its
target probability. Keep `label` as the discrete reference used for accuracy.
Use `TrainingConfig(class_weighting=ClassWeighting.UNIFORM)` with these targets;
the CLI equivalent is `--class-weighting uniform`. Training and validation
cross entropy then use the full distribution. Held-out metrics also include
KL divergence from gold to prediction and the mean sum of squared probability
errors (Brier score). Probability-only classes remain in the head vocabulary.

All supplied distributions must name the complete training vocabulary and sum
to one within 1e-4. They are normalized to correct rounding errors. Hard-label
examples can be mixed with soft-target examples and act as one-hot targets.

## Train and use the result

```python
from akiki import MiniLM
from akiki.training import train_classifier

result = train_classifier(
    model_path="path/to/all-MiniLM-L6-v2",
    training_data="train.jsonl",
    output_dir="models/helpdesk",
)
print(result.best_epoch, result.validation.accuracy)

with MiniLM(result.output_dir) as model:
    answer = model.classify("I was charged twice")
    print(answer.label, answer.probabilities[answer.index])
```

This inference example uses a compatible MiniLM/BERT export. The Akiki engine uses INT8 by default.
Training uses FP32. Use `akiki.decision.ModelPrecision.FP32` for comparisons
with saved training scores.

You can also pass an iterable of dictionaries or `TrainingExample` objects:

```python
from akiki.training import TrainingConfig, train_classifier

result = train_classifier(
    "path/to/all-MiniLM-L6-v2",
    examples,  # Iterable of {"text": ..., "label": ..., "group_id": ...} mappings
    "models/helpdesk-gpu",
    validation_data=validation_examples,
    test_data=test_examples,
    config=TrainingConfig(device="cuda:0"),
    on_epoch=lambda epoch: print(epoch.epoch, epoch.validation.nll),
)
```

Without explicit validation data, Akiki selects a seeded validation split,
stratified by label. By default it holds out 20% of each label's groups,
rounding to at least one group while retaining a training group. Repeated
normalized text and shared scenario IDs stay together. Each class needs at
least two independent groups; automatic splitting requires each connected
group to contain one class. For more complex datasets, supply your own
validation split. Split related scenarios before generating paraphrases.

Explicit splits are checked for overlapping normalized text, overlapping group
IDs, conflicting labels, and labels absent from training. These checks do not
detect all semantic near-duplicates. Test examples are scored only after
checkpoint selection. Keep an independent test set for final evaluation.

## Optimization and comparison

The trainer provides configurable defaults:

| Setting | Default |
| --- | --- |
| Optimizer | AdamW, zero weight decay |
| Head learning rate | 1e-3 |
| Affine learning rate | 1e-4 |
| Batch size | 32 |
| Maximum / minimum epochs | 30 / 8 |
| Early-stopping patience | 4 epochs |
| Checkpoint selection | Lowest unweighted validation cross entropy |
| Training class weights | Square root of inverse training-class frequency |
| Gradient clipping | Global norm 1.0 |
| Precision | FP32, TF32 disabled |
| Seed / device | 0 / CPU |

`TrainingConfig` exposes these settings. `ClassWeighting.UNIFORM` uses an
unweighted training loss. Backbone parameters remain frozen and dropout stays
disabled, while gradients pass through the encoder to the affine. The trainer
hashes the backbone before and after optimization and checks that it never
received parameter gradients.

Each run scores validation examples before the first training update.
It saves that measurement as `result.initial_validation`.
A first fit evaluates the identity input affine and initial random classification head.
Continuation evaluates the saved affine and head.
`result.validation_improvement` compares the initial and selected scores on the
same validation examples.
Loss reductions are initial minus selected.
Accuracy and macro F1 gains are selected minus initial.
Positive values mean improvement.
Soft-target KL and Brier reductions are included when available.
These measurements are saved in `training.json`.
Display `result` in a notebook to see a compact comparison table.

For a first fit, checkpoint selection compares completed epochs only.
For continuation, the starting adapter also participates in selection.
`result.history` and epoch callbacks begin at epoch 1 in both cases.

For a matched control, train a second model with
`TrainingConfig(mode=TrainingMode.HEAD_ONLY)`.
Import these types from `akiki.training`.
Use the same data, seed, and other settings.
Start both fits without `resume_from` for a matched control.
The head-only fit keeps the affine at identity and trains only the head.
Both modes start with the same head initialization.
Each selects its own epoch with the same validation rule.

## Continue training

Pass `resume_from=previous_output_dir` to continue from saved affine and head
parameters. Use the same frozen checkpoint, tokenizer, configuration, and label order.
The trainer checks the backbone tensor hash and ordered labels.
Continuation starts a fresh optimizer.
It retains the starting adapter if no epoch improves validation loss.
In that case, `result.best_epoch` is zero.

Supply the original `validation_data` and `test_data` again for comparable scores.
The direct training API does not restore splits from a saved report.
If you omit `validation_data`, it selects a split from the supplied examples again.

Use `copy_base_model=False` to reference the existing local base by symlink.
Keep that checkpoint at its original path for later training and inference.
Use a new output directory for each run.

All training examples use the public `akiki.training` interface.

## Command line

```bash
python -m akiki.training train --model path/to/all-MiniLM-L6-v2 \
    --train train.jsonl --output models/helpdesk

python -m akiki.training train --model path/to/all-MiniLM-L6-v2 \
    --train train.jsonl --validation validation.jsonl --test test.jsonl \
    --output models/helpdesk-gpu --device cuda:0

python -m akiki.training train --help
```

Use `--mode head-only` for the control. Epoch progress goes to stderr as JSON;
stdout contains the final model path, label order, initial and selected
validation metrics, their improvement, and optional final test metrics.

## Saved files

The output directory must be new. Failed fits leave no partial model export.
With `copy_base_model=False`, `base_model/` is a symlink to the existing local checkpoint.

| File | Contents |
| --- | --- |
| `base_model/` | Copied local checkpoint, tokenizer, and available license notices |
| `adapter.safetensors` | `interface.proj.{weight,bias}` and `head.{weight,bias}` |
| `model_config.json` | Label order, selected epoch, frozen-backbone hash, and inference metadata |
| `training.json` | Configuration, split counts and hashes, epoch history, and held-out metrics |

Metrics include cross entropy (`nll`), accuracy, macro F1 over all labels, and a confusion
matrix whose rows are gold labels and columns are predictions. Softmax scores
are uncalibrated. Training text is not copied into the export. Keep your own
dataset version if you need to reproduce a run. CPU and GPU runs can differ
numerically; a seed does not promise identical results across devices or
library versions.
