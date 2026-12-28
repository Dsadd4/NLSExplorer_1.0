"""One-command reproduction of the published INSP recommendation benchmark."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .assets import (
    DEFAULT_BENCHMARK_EMBEDDINGS_URL,
    DEFAULT_RECOMMENDATION_URL,
    default_benchmark_embeddings_path,
    default_esm_path,
    default_recommendation_path,
    ensure_checkpoint,
)
from .benchmark import (
    DATASETS,
    PUBLISHED_F1,
    PUBLISHED_PRECISION,
    PUBLISHED_RECALL,
    RELEASED_F1,
    evaluate_benchmark,
    load_benchmark_rows,
)
from .device import resolve_device
from .embedding import MAX_SEQUENCE_LENGTH, ESM1bEmbedder, normalize_sequence
from .recommendation import load_recommendation_model

PROTOCOLS = ("ccheck", "show_acc")


@dataclass(frozen=True)
class ReproductionResult:
    """Outcome of :func:`reproduce_recommendation`."""

    protocol: str
    threshold: float
    datasets: dict[str, dict[str, float]]
    embeddings_source: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "threshold": self.threshold,
            "datasets": self.datasets,
            "embeddings_source": self.embeddings_source,
            "passed": self.passed,
            "published_f1": dict(PUBLISHED_F1),
        }


def benchmark_sequences() -> list[str]:
    """Unique, normalized sequences used by the INSP test candidate sets."""

    seen: dict[str, None] = {}
    for dataset in DATASETS:
        for sequence, *_rest in load_benchmark_rows(dataset):
            seen[normalize_sequence(str(sequence))[:MAX_SEQUENCE_LENGTH]] = None
    return sorted(seen, key=len)


def build_benchmark_embeddings(
    *,
    device: str | torch.device = "auto",
    batch_size: int = 1,
    esm_checkpoint: str | Path | None = None,
    output: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Embed the 123 unique INSP test sequences with ESM-1b."""

    device_object = resolve_device(device)
    embedder = ESM1bEmbedder(device=device_object, model_path=esm_checkpoint)
    normalized, embeddings = embedder.embed(
        benchmark_sequences(), batch_size=batch_size
    )
    table = {
        sequence: embedding.detach().cpu()
        for sequence, embedding in zip(normalized, embeddings, strict=True)
    }
    if output is not None:
        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(table, path)
    return table


def _load_embeddings_table(path: str | Path) -> dict[str, torch.Tensor]:
    table = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(table, dict) or not table:
        raise ValueError(f"{path} is not an NLSExplorer benchmark embedding table")
    return table


def _score_function(
    model: Any,
    table: dict[str, torch.Tensor],
    device: torch.device,
) -> Any:
    cache: dict[tuple[str, tuple[tuple[int, int], ...]], list[float]] = {}

    def score(sequence: str, segments: Any) -> list[float]:
        key = (
            normalize_sequence(str(sequence))[:MAX_SEQUENCE_LENGTH],
            tuple((int(start), int(end)) for start, end in segments),
        )
        cached = cache.get(key)
        if cached is not None:
            return cached
        embedding = table[key[0]].to(device)
        if embedding.dim() == 3:
            embedding = embedding.squeeze(0)
        with torch.inference_mode():
            probabilities = model.predict_proba(embedding, list(key[1]))
        values = [float(probability) for probability in probabilities]
        cache[key] = values
        return values

    return score


def format_report(result: ReproductionResult) -> str:
    lines = [
        "NLSExplorer INSP recommendation benchmark",
        f"protocol: {result.protocol}   threshold: {result.threshold:.2f}   "
        f"embeddings: {result.embeddings_source}",
        "",
        f"{'dataset':8s} {'precision':>9s} {'recall':>7s} {'F1':>7s} "
        f"{'published F1':>13s} {'delta':>7s}",
    ]
    for dataset in DATASETS:
        metrics = result.datasets[dataset]
        published = PUBLISHED_F1[dataset]
        lines.append(
            f"{dataset:8s} {metrics['precision']:9.3f} {metrics['recall']:7.3f} "
            f"{metrics['f1']:7.3f} {published:13.3f} "
            f"{metrics['f1'] - published:+7.3f}"
        )
    lines.append("")
    lines.append(
        "published (Patterns 2025): "
        + ", ".join(
            f"{dataset} F1 {PUBLISHED_F1[dataset]:.3f}"
            f" (P {PUBLISHED_PRECISION[dataset]:.3f} / R {PUBLISHED_RECALL[dataset]:.3f})"
            for dataset in DATASETS
        )
    )
    lines.append(
        "released checkpoint reference: "
        + ", ".join(f"{dataset} F1 {RELEASED_F1[dataset]:.3f}" for dataset in DATASETS)
    )
    lines.append("")
    if result.passed:
        lines.append("PASS: reproduced and exceeded the published recommendation F1.")
    else:
        lines.append(
            "FAIL: the reproduced F1 is below the published value; check the "
            "checkpoint, embeddings, and protocol."
        )
    return "\n".join(lines)


def reproduce_recommendation(
    *,
    device: str | torch.device = "auto",
    checkpoint: str | Path | None = None,
    esm_checkpoint: str | Path | None = None,
    embeddings: str | Path | None = None,
    download: bool = True,
    batch_size: int = 1,
    protocol: str = "ccheck",
    threshold: float | None = None,
    output: str | Path | None = None,
    print_table: bool = True,
) -> ReproductionResult:
    """Reproduce the INSP recommendation benchmark with one call.

    Downloads the released recommendation checkpoint and the precomputed
    ESM-1b embedding table on demand, evaluates the ``ccheck`` protocol on the
    yeast and hybrid test sets, and compares the F1 scores with the published
    values (yeast 0.758, hybrid 0.670).
    """

    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")

    device_object = resolve_device(device)
    checkpoint_path = ensure_checkpoint(
        Path(checkpoint).expanduser()
        if checkpoint is not None
        else default_recommendation_path(),
        DEFAULT_RECOMMENDATION_URL,
        download=download,
    )
    model = load_recommendation_model(checkpoint_path, device=device_object)
    if threshold is None:
        threshold = float(getattr(model, "default_threshold", 0.7))
    threshold = float(threshold)

    if embeddings is not None:
        embeddings_path = Path(embeddings).expanduser()
        table = _load_embeddings_table(embeddings_path)
        embeddings_source = str(embeddings_path)
    else:
        cached = default_benchmark_embeddings_path()
        if cached.is_file():
            table = _load_embeddings_table(cached)
            embeddings_source = str(cached)
        else:
            esm_path = (
                Path(esm_checkpoint).expanduser()
                if esm_checkpoint is not None
                else default_esm_path()
            )
            if esm_checkpoint is not None or esm_path.is_file():
                if not esm_path.is_file():
                    raise FileNotFoundError(f"ESM checkpoint not found: {esm_path}")
                table = build_benchmark_embeddings(
                    device=device_object,
                    batch_size=batch_size,
                    esm_checkpoint=esm_path,
                    output=cached,
                )
                embeddings_source = f"ESM-1b ({esm_path})"
            elif download:
                embeddings_path = ensure_checkpoint(
                    cached,
                    DEFAULT_BENCHMARK_EMBEDDINGS_URL,
                    download=True,
                    validator=None,
                )
                table = _load_embeddings_table(embeddings_path)
                embeddings_source = str(embeddings_path)
            else:
                raise FileNotFoundError(
                    "No benchmark embeddings available. Pass --embeddings, "
                    "--esm-checkpoint, or enable downloads."
                )

    score_fn = _score_function(model, table, device_object)
    datasets: dict[str, dict[str, float]] = {}
    for dataset in DATASETS:
        datasets[dataset] = evaluate_benchmark(
            score_fn, dataset=dataset, protocol=protocol, threshold=threshold
        )

    result = ReproductionResult(
        protocol=protocol,
        threshold=threshold,
        datasets=datasets,
        embeddings_source=embeddings_source,
        passed=all(
            datasets[dataset]["f1"] >= PUBLISHED_F1[dataset] - 1e-9
            for dataset in DATASETS
        ),
    )
    if print_table:
        print(format_report(result))
    if output is not None:
        output_path = Path(output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        )
    return result


__all__ = [
    "PROTOCOLS",
    "ReproductionResult",
    "benchmark_sequences",
    "build_benchmark_embeddings",
    "format_report",
    "reproduce_recommendation",
]
