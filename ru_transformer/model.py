from dataclasses import dataclass
import platform

import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


@dataclass(frozen=True)
class ModelConfig:
    context: int
    hidden_size: int = 128
    heads: int = 4
    layers: int = 4


def make_model(config: ModelConfig, tokenizer) -> GPT2LMHeadModel:
    if config.hidden_size < 1 or config.heads < 1 or config.hidden_size % config.heads:
        raise ValueError("hidden_size must be positive and divisible by heads.")
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=config.context,
        n_embd=config.hidden_size,
        n_head=config.heads,
        n_layer=config.layers,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    ))


def transfer_weights(source: GPT2LMHeadModel, target: GPT2LMHeadModel) -> None:
    matching = ("vocab_size", "n_positions", "n_embd", "n_head", "n_inner")
    if len(source.transformer.h) != 4 or len(target.transformer.h) != 6 or any(
        getattr(source.config, name) != getattr(target.config, name) for name in matching
    ):
        raise ValueError("Transfer requires a four-layer GPT-2 and a compatible six-layer GPT-2.")
    source_weights = source.state_dict()
    expected_missing = {
        name for name in target.state_dict() if name.startswith(("transformer.h.4.", "transformer.h.5."))
    }
    missing, unexpected = target.load_state_dict(source_weights, strict=False)
    if set(missing) != expected_missing or unexpected:
        raise RuntimeError(f"Unexpected transfer state: missing={missing}, extra={unexpected}")
    target.tie_weights()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment.")
    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def next_token_loss(model, blocks: torch.Tensor) -> torch.Tensor:
    inputs, targets = blocks[:, :-1], blocks[:, 1:]
    logits = model(input_ids=inputs, use_cache=False).logits
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def peak_host_rss() -> int:
    if platform.system() == "Windows":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)
