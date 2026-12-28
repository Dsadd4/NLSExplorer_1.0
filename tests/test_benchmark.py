from __future__ import annotations

from nlsexplorer.benchmark import (
    PUBLISHED_F1,
    ccheck_metrics,
    evaluate_benchmark,
    load_benchmark_rows,
    merge_intervals,
)


def test_benchmark_rows_are_bundled():
    yeast = load_benchmark_rows("yeast")
    hybrid = load_benchmark_rows("hybrid")
    assert len(yeast) == 50
    assert len(hybrid) == 118
    assert yeast[0][0] and yeast[0][3]
    assert PUBLISHED_F1 == {"yeast": 0.758, "hybrid": 0.670}


def test_merge_intervals_merges_adjacent_and_overlapping():
    assert merge_intervals([(0, 1), (2, 3), (5, 6)]) == [(0, 3), (5, 6)]
    assert merge_intervals([(0, 4), (1, 2)]) == [(0, 4)]
    assert merge_intervals([]) == []


def test_ccheck_metrics_on_synthetic_rows():
    rows = [
        ["AAAAAAAAA", (0, 1), "A", [(0, 1), (4, 5), (8, 9)]],
        ["DDDDDDDDD", (0, 1), "B", [(0, 1), (4, 5)]],
    ]

    def score(_sequence, segments):
        return [0.9 if segment == (0, 1) else 0.6 for segment in segments]

    summary, metrics = ccheck_metrics(rows, score)
    assert summary["best_threshold"] is not None

    high = metrics[0.7]
    assert high["precision"] == 1.0
    assert high["recall"] == 1.0
    assert high["num_pred"] == 2.0

    low = metrics[0.5]
    assert low["precision"] == 0.4
    assert low["recall"] == 1.0
    assert low["num_pred"] == 5.0


def test_evaluate_benchmark_reports_scores_at_fixed_threshold():
    def score(_sequence, segments):
        return [1.0 for _ in segments]

    result = evaluate_benchmark(score, dataset="yeast", protocol="ccheck", threshold=0.7)
    assert set(result) >= {"precision", "recall", "f1", "num_pred"}
    assert result["num_labels"] == 50.0
    assert result["f1"] > 0.0
