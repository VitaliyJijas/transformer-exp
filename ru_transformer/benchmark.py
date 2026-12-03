from importlib.metadata import version
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer, GPT2LMHeadModel

from .io import checksum, output_dir, write_json
from .model import resolve_device, synchronize

PROMPTS = (
    "В начале XX века",
    "Река берёт начало",
    "В истории математики",
    "Главный музей города",
    "Русская литература",
    "На берегу озера",
    "Горный хребет расположен",
    "В первую экспедицию",
)


def make_transformers_generator(checkpoint, tokenizer, device, new_tokens):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = GPT2LMHeadModel.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=dtype,
    ).to(device).eval()
    tokenizer.padding_side = "left"

    @torch.inference_mode()
    def generate(prompts: list[str]) -> list[list[int]]:
        inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        output = model.generate(
            **inputs, do_sample=False, min_new_tokens=new_tokens, max_new_tokens=new_tokens,
            pad_token_id=tokenizer.pad_token_id, use_cache=True,
        )
        synchronize(device)
        return output[:, inputs.input_ids.shape[1]:].tolist()

    return generate


def make_vllm_generator(checkpoint, device, context, max_batch, new_tokens, threads, gpu_memory):
    if platform.system() != "Linux":
        raise ValueError("The vLLM benchmark requires Linux or WSL.")
    if device.type == "cpu":
        os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
        os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "nobind")
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    from vllm import LLM, SamplingParams

    device_options = {"dtype": "float32"}
    if device.type == "cuda":
        device_options = {"dtype": "float16", "gpu_memory_utilization": gpu_memory}
    engine = LLM(
        model=str(checkpoint),
        enforce_eager=True,
        max_model_len=context,
        max_num_seqs=max_batch,
        enable_prefix_caching=False,
        **device_options,
    )
    params = SamplingParams(temperature=0.0, max_tokens=new_tokens, min_tokens=new_tokens, ignore_eos=True)

    def generate(prompts: list[str]) -> list[list[int]]:
        return [list(output.outputs[0].token_ids) for output in engine.generate(prompts, params, use_tqdm=False)]

    return generate


def benchmark(
    checkpoint: Path,
    destination: Path,
    backend: str,
    device_name: str,
    batch_sizes: list[int],
    new_tokens: int,
    repeats: int,
    threads: int,
    gpu_memory: float,
) -> dict:
    if not batch_sizes or min(*batch_sizes, new_tokens, repeats, threads) < 1 or len(batch_sizes) != len(set(batch_sizes)):
        raise ValueError("Provide unique positive batch sizes and positive generation settings.")
    if not 0 < gpu_memory <= 1:
        raise ValueError("GPU memory utilization must be in (0, 1].")
    checkpoint = checkpoint.resolve()
    with output_dir(destination) as stage:
        torch.set_num_threads(threads)
        device = resolve_device(device_name)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        context = AutoConfig.from_pretrained(checkpoint, local_files_only=True).n_positions
        longest = max(len(ids) for ids in tokenizer(list(PROMPTS), add_special_tokens=False).input_ids)
        if longest + new_tokens > context:
            raise ValueError("The longest prompt and generated continuation exceed the model context.")
        if backend == "vllm":
            generate = make_vllm_generator(
                checkpoint, device, context, max(batch_sizes), new_tokens, threads, gpu_memory
            )
        else:
            generate = make_transformers_generator(checkpoint, tokenizer, device, new_tokens)

        results = []
        for size in batch_sizes:
            prompts = [PROMPTS[index % len(PROMPTS)] for index in range(size)]
            generate(prompts)
            times = []
            token_total = 0
            samples = []
            for repeat in range(repeats):
                prompts = [PROMPTS[(repeat + index) % len(PROMPTS)] for index in range(size)]
                start = perf_counter()
                generated = generate(prompts)
                times.append(perf_counter() - start)
                if len(generated) != size or any(len(ids) != new_tokens for ids in generated):
                    raise RuntimeError("A generation run did not return the configured output token count.")
                token_total += sum(map(len, generated))
                if repeat == 0:
                    samples = [
                        {"prompt": prompt, "continuation": tokenizer.decode(ids, skip_special_tokens=True)}
                        for prompt, ids in zip(prompts, generated, strict=True)
                    ]
            results.append({
                "batch_size": size,
                "median_batch_ms": float(np.median(times) * 1000),
                "p95_batch_ms": float(np.quantile(times, 0.95) * 1000),
                "output_tokens": token_total,
                "output_tokens_per_second": token_total / sum(times),
                "samples": samples,
            })

        report = {
            "backend": backend,
            "backend_version": version("vllm" if backend == "vllm" else "transformers"),
            "torch": str(torch.__version__),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "platform": platform.platform(),
            "checkpoint_sha256": checksum(checkpoint / "model.safetensors"),
            "repeats": repeats,
            "new_tokens_per_request": new_tokens,
            "warmup_batches_per_size": 1,
            "batches": results,
        }
        write_json(stage / "summary.json", report)
    return report
