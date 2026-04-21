from dataclasses import dataclass

import torch


@dataclass
class LoadedModel:
    model_path: str
    dtype: torch.dtype
    vocab_size: int = 32000

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.shape[0]
        return torch.randn(
            batch_size,
            self.vocab_size,
            dtype=torch.float32,
            device=tokens.device,
        )


def load_model(
    model_path: str,
    dtype: torch.dtype,
    vocab_size: int = 32000,
) -> LoadedModel:
    """Return the callable used by the chapter 10 demo server."""
    return LoadedModel(
        model_path=model_path,
        dtype=dtype,
        vocab_size=vocab_size,
    )


def explain_model_loading() -> str:
    return """
Model Loading

The chapter 10 server uses a small load_model helper so the server
construction mirrors a production entrypoint:

  model = load_model(model_path, dtype)

In this companion repo, load_model returns a callable demo model that
matches the engine's expected interface and keeps the chapter runnable
without shipping a full pretrained checkpoint loader.
"""
