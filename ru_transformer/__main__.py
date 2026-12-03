import argparse
import json
from pathlib import Path


def add_training_arguments(command) -> None:
    command.add_argument("--packed", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--tokens", type=int, default=262144)
    command.add_argument("--batch-size", type=int, default=8)
    command.add_argument("--learning-rate", type=float, default=0.0005)
    command.add_argument("--hidden-size", type=int, default=128)
    command.add_argument("--heads", type=int, default=4)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    command.add_argument("--threads", type=int, default=4)
    command.add_argument("--eval-every", type=int, default=64)
    command.add_argument("--eval-blocks", type=int)


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Russian corpus and GPT-2 experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="Download a reproducible Russian Wikipedia sample")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--limit", type=int, default=1280)
    fetch.add_argument("--transport", choices=("viewer", "parquet"), default="viewer")
    sample = fetch.add_mutually_exclusive_group()
    sample.add_argument("--offsets", type=int, nargs="+")
    sample.add_argument("--shards", type=int, nargs="+")

    prepare = commands.add_parser("prepare", help="Build and version the Parquet corpus variants")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--engine", choices=("local", "spark"), default="local")
    prepare.add_argument("--spark-master", default="local[2]")
    prepare.add_argument("--min-chars", type=int, default=80)
    prepare.add_argument("--threshold", default="0.8")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--validation-fraction", type=float, default=0.1)
    prepare.add_argument("--test-fraction", type=float, default=0.1)

    stress = commands.add_parser("stress-corpus", help="Add controlled exact copies to the training split")
    stress.add_argument("--source", type=Path, required=True)
    stress.add_argument("--corpus", type=Path, required=True)
    stress.add_argument("--out", type=Path, required=True)
    stress.add_argument("--copies", type=int, default=256)

    pack = commands.add_parser("pack", help="Train one byte-level BPE tokenizer and pack all splits")
    pack.add_argument("--corpus", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--context", type=int, default=128)
    pack.add_argument("--vocab-size", type=int, default=4096)

    train = commands.add_parser("train", help="Train and evaluate a single GPT-2 model")
    add_training_arguments(train)
    train.add_argument("--variant", choices=("baseline", "dedup"), required=True)
    train.add_argument("--layers", type=int, choices=(4, 6), required=True)
    train.add_argument("--init-from", type=Path)

    experiment = commands.add_parser("experiment", help="Run the deduplication and weight-transfer comparisons")
    add_training_arguments(experiment)
    experiment.add_argument("--dedup-only", action="store_true")

    ddp = commands.add_parser("ddp", help="Verify disjoint training batches in a CPU DDP run")
    ddp.add_argument("--packed", type=Path, required=True)
    ddp.add_argument("--out", type=Path, required=True)
    ddp.add_argument("--processes", type=int, default=2)
    ddp.add_argument("--batch-size", type=int, default=4)
    ddp.add_argument("--steps", type=int, default=4)
    ddp.add_argument("--seed", type=int, default=42)

    bench = commands.add_parser("bench", help="Benchmark batched generation from an exported checkpoint")
    bench.add_argument("--checkpoint", type=Path, required=True)
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--backend", choices=("transformers", "vllm"), default="transformers")
    bench.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    bench.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    bench.add_argument("--new-tokens", type=int, default=16)
    bench.add_argument("--repeats", type=int, default=8)
    bench.add_argument("--threads", type=int, default=4)
    bench.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    return parser


def training_config(args):
    from dataclasses import fields

    from .training import TrainingConfig

    return TrainingConfig(**{field.name: getattr(args, field.name) for field in fields(TrainingConfig)})


def run(args) -> dict:
    match args.command:
        case "fetch":
            from .source import fetch_wikipedia

            if (args.shards is not None and args.transport != "parquet") or (
                args.offsets is not None and args.transport != "viewer"
            ):
                raise ValueError("Use --shards with the parquet transport and --offsets with viewer.")
            return fetch_wikipedia(args.out, args.limit, args.transport, args.offsets, args.shards)
        case "prepare":
            from .corpus import CorpusConfig, prepare

            config = CorpusConfig(
                args.min_chars, args.threshold, args.seed, args.validation_fraction, args.test_fraction
            )
            return prepare(args.source, args.out, config, args.engine, args.spark_master)
        case "stress-corpus":
            from .stress import add_training_copies

            info = add_training_copies(args.source, args.corpus, args.out, args.copies)
            return {"rows": info["rows"], "copies": len(info["copies"]), "sha256": info["sha256"]}
        case "pack":
            from .packing import pack

            return pack(args.corpus, args.out, args.context, args.vocab_size)
        case "train":
            from .training import train

            result = train(args.packed, args.out, training_config(args), args.variant, args.layers, args.init_from)
            return {
                "train_tokens": result["train_tokens"], "test": result["test"],
                "tokens_per_second": result["tokens_per_second"],
            }
        case "experiment":
            from .experiment import run_experiment

            return run_experiment(args.packed, args.out, training_config(args), args.dedup_only)
        case "ddp":
            from .ddp import run_ddp

            return run_ddp(args.packed, args.out, args.processes, args.batch_size, args.steps, args.seed)
        case "bench":
            from .benchmark import benchmark

            return benchmark(
                args.checkpoint, args.out, args.backend, args.device, args.batch_sizes,
                args.new_tokens, args.repeats, args.threads, args.gpu_memory_utilization,
            )
    raise ValueError(f"Unknown command: {args.command}")


def main() -> None:
    parser = argument_parser()
    args = parser.parse_args()
    try:
        result = run(args)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
