from __future__ import annotations

import torch

import nlsexplorer.reproduce as reproduce_module
from nlsexplorer.reproduce import (
    benchmark_sequences,
    format_report,
    reproduce_recommendation,
)


class _ConstantModel:
    default_threshold = 0.7

    def predict_proba(self, embedding, segments):
        return tuple(0.9 for _ in segments)


def test_benchmark_sequences_are_unique_and_truncated():
    sequences = benchmark_sequences()
    assert len(sequences) == 123
    assert len(set(sequences)) == 123
    assert max(len(sequence) for sequence in sequences) <= 1022


def test_reproduce_with_precomputed_embeddings(tmp_path, monkeypatch):
    table = {sequence: torch.zeros(4, 8) for sequence in benchmark_sequences()}
    embeddings = tmp_path / "embeddings.pt"
    torch.save(table, embeddings)
    checkpoint = tmp_path / "recommendation.pt"
    checkpoint.write_bytes(b"placeholder")
    monkeypatch.setattr(
        reproduce_module,
        "load_recommendation_model",
        lambda *args, **kwargs: _ConstantModel(),
    )

    result = reproduce_recommendation(
        device="cpu",
        checkpoint=checkpoint,
        embeddings=embeddings,
        download=False,
        print_table=False,
    )
    assert result.threshold == 0.7
    assert result.protocol == "ccheck"
    assert set(result.datasets) == {"yeast", "hybrid"}
    assert result.passed is False
    assert "published F1" in format_report(result)
