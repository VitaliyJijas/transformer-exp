from dataclasses import asdict, dataclass
from itertools import islice
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, __version__ as transformers_version

from .io import checksum, output_dir, read_json, write_json
from .model import ModelConfig, make_model, next_token_loss, peak_host_rss, resolve_device, synchronize, transfer_weights
from .packing import load_blocks


@dataclass(frozen=True)
class TrainingConfig:
    tokens: int = 262144
    batch_size: int = 8
    learning_rate: float = 0.0005
    hidden_size: int = 128
    heads: int = 4
    seed: int = 42
    device: str = "auto"
    threads: int = 4
    eval_every: int = 64
    eval_blocks: int | None = None


def shuffled_indices(count: int, seed: int):
    generator = np.random.default_rng(seed)
    while True:
        yield from generator.permutation(count).tolist()


@torch.inference_mode()
def evaluate(model, blocks, batch_size: int, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    tokens = 0
    for start in range(0, len(blocks), batch_size):
        batch = torch.tensor(blocks[start:start + batch_size], device=device, dtype=torch.long)
        count = batch.shape[0] * (batch.shape[1] - 1)
        total_loss += next_token_loss(model, batch).item() * count
        tokens += count
    loss = total_loss / tokens
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": tokens}


def load_transfer(path: Path, packed_id: str) -> tuple[GPT2LMHeadModel, dict]:
    info = read_json(path / "metrics.json")
    if info["packed_id"] != packed_id:
        raise ValueError("Transfer requires the same packed corpus and tokenizer as the source model.")
    source = GPT2LMHeadModel.from_pretrained(path / "checkpoint", local_files_only=True)
    return source, {"tokens": info["train_tokens"], "seconds": info["training_seconds"]}


def train(
    packed: Path,
    destination: Path,
    config: TrainingConfig,
    variant: str,
    layers: int,
    init_from: Path | None = None,
) -> dict:
    if variant not in ("baseline", "dedup") or layers not in (4, 6):
        raise ValueError("Choose baseline or dedup and a model depth of four or six.")
    if min(config.batch_size, config.tokens, config.threads, config.eval_every) < 1:
        raise ValueError("Batch size, token count, thread count and eval frequency must be positive.")
    if config.eval_blocks is not None and config.eval_blocks < 1:
        raise ValueError("eval_blocks must be positive.")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive.")

    manifest = read_json(packed / "manifest.json")
    context = manifest["context"]
    tokens_per_step = config.batch_size * context
    if config.tokens % tokens_per_step:
        raise ValueError(f"Token budget must be a multiple of {tokens_per_step}.")
    steps = config.tokens // tokens_per_step
    if checksum(packed / "tokenizer" / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("The tokenizer checksum has changed.")

    with output_dir(destination) as stage:
        torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)
        torch.set_float32_matmul_precision("highest")
        device = resolve_device(config.device)
        tokenizer = AutoTokenizer.from_pretrained(packed / "tokenizer", local_files_only=True)
        training = load_blocks(packed, f"{variant}_train", manifest)
        validation = load_blocks(packed, "validation", manifest)[:config.eval_blocks]
        test = load_blocks(packed, "test", manifest)[:config.eval_blocks]
        architecture = ModelConfig(context, config.hidden_size, config.heads, layers)
        model = make_model(architecture, tokenizer)
        source_cost = None
        if init_from is not None:
            source, source_cost = load_transfer(init_from, manifest["packed_id"])
            transfer_weights(source, model)
            del source

        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        indices = shuffled_indices(len(training), config.seed)
        initial = evaluate(model, validation, config.batch_size, device)
        history = [{"step": 0, "tokens": 0, "validation": initial}]
        training_seconds = 0.0
        sum_loss = 0.0
        interval_steps = 0
        seen = set()
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        interval_start = perf_counter()
        for step in range(1, steps + 1):
            batch_ids = list(islice(indices, config.batch_size))
            seen.update(batch_ids)
            batch = torch.tensor(training[batch_ids], device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            sum_loss += loss.detach().item()
            interval_steps += 1
            if step % config.eval_every == 0 or step == steps:
                synchronize(device)
                training_seconds += perf_counter() - interval_start
                metrics = evaluate(model, validation, config.batch_size, device)
                point = {
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_loss": sum_loss / interval_steps,
                    "validation": metrics,
                }
                history.append(point)
                print(
                    f"{destination.name}: {step}/{steps}, tokens={point['tokens']}, "
                    f"validation perplexity={metrics['perplexity']:.3f}",
                    flush=True,
                )
                sum_loss = 0.0
                interval_steps = 0
                model.train()
                synchronize(device)
                interval_start = perf_counter()

        cuda_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        test_metrics = evaluate(model, test, config.batch_size, device)
        results = {
            "corpus_id": manifest["corpus_id"],
            "packed_id": manifest["packed_id"],
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "variant": variant,
            "architecture": asdict(architecture),
            "settings": asdict(config),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "device": str(device),
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "transformers": transformers_version,
                "cpu_logical_cores": os.cpu_count(),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            },
            "train_tokens": config.tokens,
            "unique_training_blocks": len(seen),
            "available_training_blocks": len(training),
            "training_seconds": training_seconds,
            "tokens_per_second": config.tokens / training_seconds,
            "peak_host_rss_bytes": peak_host_rss(),
            "peak_cuda_allocated_bytes": cuda_peak,
            "source_training": source_cost,
            "history": history,
            "test": test_metrics,
        }
        checkpoint = stage / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        results["checkpoint_sha256"] = checksum(checkpoint / "model.safetensors")
        write_json(stage / "metrics.json", results)
    return results

