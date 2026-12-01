"""Train decision models with the implementation bundled inside Akiki.

Use ``train_intents`` for dictionaries of labelled examples.
Use ``train`` with a configured ``Trainer`` for other training interfaces.
Use ``list_local_models`` to inspect existing local checkpoints.

Install ``akiki[training]`` to add the PyTorch, Transformers, and safetensors
runtimes. Ordinary Akiki imports do not load these runtimes.
Importing this module and inspecting settings also keeps them unloaded.
Model loading stays offline and requires existing local checkpoint files.

MiniLM-style BERT and Qwen3.5 text checkpoints support Ariadne training.
Ariadne adapts the query's representation so a frozen model can use its existing
latent capabilities. The input affine is separate from the classification head.
Compatible MiniLM/BERT exports run with the Akiki engine.
Qwen3.5 inference requires a matching PyTorch text runtime.

The training implementation is internal to this distribution.
No separate ``akiki-training`` installation is required.
Named imports such as ``TrainingConfig`` and ``train_classifier`` remain available.
``dir(training)`` and wildcard imports show the primary training interfaces.
Use ``python -m akiki.training train --help`` for command-line training.
"""

from importlib import import_module

try:
    _backend = import_module("._training", __package__)
    _legacy = import_module("._training.training", __package__)
except ModuleNotFoundError as error:
    if error.name not in {"akiki._training", "akiki._training.training"}:
        raise
    raise ImportError(
        "This source checkout has no bundled training implementation. "
        "Run tools/bundle_training.py with the configured local training checkout, "
        "or install the released akiki package."
    ) from error


def __getattr__(name: str):
    """Resolve primary exports and original classifier interfaces."""
    if name == "__all__":
        return _backend.__all__
    if name in _backend.__all__:
        return getattr(_backend, name)
    if name in _legacy.__all__:
        return getattr(_legacy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the primary training interfaces."""
    return sorted(_backend.__all__)


if __name__ == "__main__":
    import_module("._training.__main__", __package__).main()
