from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

from .io import output_dir, read_json, write_json
from .training import TrainingConfig

RUNS = (
    ("baseline-4l", "baseline", 4, None),
    ("dedup-4l", "dedup", 4, None),
    ("scratch-6l", "dedup", 6, None),
    ("transfer-6l", "dedup", 6, "dedup-4l"),
)
LABELS = {
    "baseline-4l": "4 слоя, базовый корпус",
    "dedup-4l": "4 слоя, без дублей",
    "scratch-6l": "6 слоёв, с нуля",
    "transfer-6l": "6 слоёв, перенос из 4",
}


def plot_curves(results: dict, destination: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import EngFormatter

    figure = Figure(figsize=(10.5, 4.7), layout="constrained")
    pairs = [("baseline-4l", "dedup-4l", "Очистка корпуса")]
    if "transfer-6l" in results:
        pairs.append(("scratch-6l", "transfer-6l", "Перенос весов"))
    axes = figure.subplots(1, len(pairs), squeeze=False)[0]
    for axis, (left, right, title) in zip(axes, pairs, strict=True):
        for run, color in zip((left, right), ("#2563a6", "#cb5a32"), strict=True):
            history = results[run]["history"]
            axis.plot(
                [point["tokens"] for point in history],
                [point["validation"]["perplexity"] for point in history],
                linewidth=2, marker="o", markersize=4, color=color, label=LABELS[run],
            )
        axis.set(
            title=title, xlabel="Обучающие токены", ylabel="Perplexity на валидации",
            yscale="log",
        )
        axis.xaxis.set_major_formatter(EngFormatter())
        axis.grid(axis="y", alpha=0.25, which="both")
        axis.legend(frameon=False)
    figure.savefig(destination, dpi=160)


def run_experiment(packed: Path, destination: Path, config: TrainingConfig, dedup_only: bool) -> dict:
    kwargs = []
    for key, value in asdict(config).items():
        if value is not None:
            kwargs.extend((f"--{key.replace('_', '-')}", str(value)))

    with output_dir(destination) as stage:
        results = {}
        for name, variant, layers, source in RUNS[:2] if dedup_only else RUNS:
            target = stage / name
            command = [
                sys.executable, "-m", "ru_transformer", "train",
                "--packed", str(packed.resolve()), "--out", str(target),
                "--variant", variant, "--layers", str(layers), *kwargs,
            ]
            if source:
                command.extend(("--init-from", str(stage / source)))
            subprocess.run(command, check=True)
            results[name] = read_json(target / "metrics.json")

        reference = results["baseline-4l"]
        for result in results.values():
            if (
                result["train_tokens"] != config.tokens
                or result["packed_id"] != reference["packed_id"]
                or result["test"]["tokens"] != reference["test"]["tokens"]
            ):
                raise RuntimeError("Experiment runs disagree on the token budget or held-out data.")
        summary = {
            "packed_id": reference["packed_id"],
            "settings": asdict(config),
            "test_target_tokens": reference["test"]["tokens"],
            "runs": {
                name: {
                    "test_perplexity": result["test"]["perplexity"],
                    "training_seconds": result["training_seconds"],
                    "tokens_per_second": result["tokens_per_second"],
                    "parameters": result["parameters"],
                    "peak_host_rss_bytes": result["peak_host_rss_bytes"],
                    "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
                    "source_training": result["source_training"],
                    "metrics": f"{name}/metrics.json",
                    "checkpoint": f"{name}/checkpoint",
                }
                for name, result in results.items()
            },
            "test_perplexity_delta_dedup_minus_baseline": (
                results["dedup-4l"]["test"]["perplexity"] - reference["test"]["perplexity"]
            ),
        }
        if not dedup_only:
            summary["test_perplexity_delta_transfer_minus_scratch"] = (
                results["transfer-6l"]["test"]["perplexity"] - results["scratch-6l"]["test"]["perplexity"]
            )
        write_json(stage / "summary.json", summary)
        plot_curves(results, stage / "validation.png")
    return summary
