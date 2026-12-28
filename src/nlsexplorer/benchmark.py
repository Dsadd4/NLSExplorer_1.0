"""Published INSP benchmark data and metrics for the NLS recommendation module.

The candidate lists in ``data/`` are copies of
``legacy/Recommendation_system/A2KA_genetest/{Yeast_test,Hybrid_test}.pkl``
from the research repository.  The two evaluation protocols mirror the published
scripts:

* ``ccheck`` -- merge each row's candidates, score all rows and report the
  ``CCCheck_model`` metrics (the accuracy-variant evaluation);
* ``show_acc`` -- score the first occurrence of each accession's candidate list
  and report segment-level metrics (the lightning training-script evaluation).
"""
from __future__ import annotations

import pickle
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

DATA_DIRECTORY = Path(__file__).resolve().parent / "data"
DATASETS = ("yeast", "hybrid")
_BENCHMARK_FILES = {"yeast": "Yeast_test.pkl", "hybrid": "Hybrid_test.pkl"}
THRESHOLDS = tuple(round(i / 100, 2) for i in range(10, 100))

# Numbers reported in the Patterns paper (NLS recommendation module, INSP test sets).
PUBLISHED_PRECISION = {"yeast": 0.820, "hybrid": 0.627}
PUBLISHED_RECALL = {"yeast": 0.705, "hybrid": 0.719}
PUBLISHED_F1 = {"yeast": 0.758, "hybrid": 0.670}

# Reproduced with the released recommendation checkpoint at threshold 0.7
# (``ccheck`` protocol).
RELEASED_PRECISION = {"yeast": 0.7931, "hybrid": 0.6614}
RELEASED_RECALL = {"yeast": 0.7400, "hybrid": 0.8220}
RELEASED_F1 = {"yeast": 0.7656, "hybrid": 0.7330}

ScoreFunction = Callable[[str, Sequence[tuple[int, int]]], Sequence[float]]


def load_benchmark_rows(dataset: str) -> list[list[Any]]:
    """Load the candidate rows of an INSP test set (``yeast`` or ``hybrid``)."""

    try:
        filename = _BENCHMARK_FILES[dataset]
    except KeyError as error:
        raise ValueError(
            f"unknown benchmark dataset {dataset!r}; choose from {DATASETS}"
        ) from error
    path = DATA_DIRECTORY / filename
    with path.open("rb") as handle:
        return pickle.load(handle)


def overlaps(a: Sequence[int], b: Sequence[int]) -> bool:
    """Inclusive interval overlap (matches the published ``ju_cover``)."""

    return a[0] <= b[1] and b[0] <= a[1]


def merge_intervals(
    intervals: Iterable[Sequence[int]], adjacent: bool = True
) -> list[tuple[int, int]]:
    segs = sorted((int(s), int(e)) for s, e in intervals)
    if not segs:
        return []
    out = [segs[0]]
    for s, e in segs[1:]:
        limit = out[-1][1] + (1 if adjacent else 0)
        if s <= limit:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def group_labels(
    rows: Sequence[Sequence], *, dedupe: bool = True
) -> dict[str, list[tuple[int, int]]]:
    labels: dict[str, list[tuple[int, int]]] = OrderedDict()
    for _seq, label, acc, _cands in rows:
        labels.setdefault(acc, [])
        item = (int(label[0]), int(label[1]))
        if not dedupe or item not in labels[acc]:
            labels[acc].append(item)
    return labels


def _overlap_length(segment1: Sequence[int], segment2: Sequence[int]) -> tuple[int, int]:
    """Exact copy of the published overlap helper (inclusive coordinates)."""

    start1, end1 = segment1
    start2, end2 = segment2
    overlap = max(0, min(end1, end2) - max(start1, start2))
    if overlap != 0:
        non_overlap = end1 - start1 + 1 + end2 - start2 + 1 - 2 * (overlap + 1)
    else:
        non_overlap = 0
    if overlap == 0:
        return 0, 0
    return overlap, non_overlap


def prediction_apc(
    predictions: dict[str, list[Sequence[int]]],
    labels_by_acc: dict[str, list[tuple[int, int]]],
) -> float:
    """Publication "prediction-aPC" (the CCCheck_model / NLSExplorer version)."""

    atp = 0
    afs = 0
    for acc, pred in predictions.items():
        labs = labels_by_acc.get(acc, [])
        covered = [False] * len(labs)
        for seg in pred:
            flag = 0
            for idx, lab in enumerate(labs):
                if overlaps(seg, lab):
                    ov, nov = _overlap_length(seg, lab)
                    flag = 1
                    covered[idx] = True
                    break
            if flag == 0:
                ov = 0
                nov = seg[1] - seg[0] + 1
            atp += ov
            afs += nov
        for hit, lab in zip(covered, labs, strict=True):
            if not hit:
                afs += lab[1] - lab[0] + 1
    if atp + afs == 0:
        return 0.0
    return atp / (atp + afs)


def evaluate_thresholds(
    predictions: dict[str, list[tuple[tuple[int, int], float]]],
    labels_by_acc: dict[str, list[tuple[int, int]]],
    thresholds: Sequence[float] = THRESHOLDS,
    *,
    compute_apc: bool = True,
) -> dict[float, dict[str, float]]:
    """Reproduce ``show_acc`` / ``get_recallandpre`` segment-level metrics."""

    total_labels = sum(len(v) for v in labels_by_acc.values())
    out: dict[float, dict[str, float]] = {}
    for th in thresholds:
        pred = {
            acc: [seg for seg, prob in items if prob >= th]
            for acc, items in predictions.items()
        }
        pred = {acc: segs for acc, segs in pred.items() if segs}
        num_pred = sum(len(segs) for segs in pred.values())
        hit_pred = 0
        for acc, segs in pred.items():
            labs = labels_by_acc.get(acc, [])
            for seg in segs:
                if any(overlaps(seg, lab) for lab in labs):
                    hit_pred += 1
        covered = 0
        for acc, labs in labels_by_acc.items():
            segs = pred.get(acc, [])
            for lab in labs:
                if any(overlaps(seg, lab) for seg in segs):
                    covered += 1
        precision = hit_pred / num_pred if num_pred else 0.0
        recall = covered / total_labels if total_labels else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        entry: dict[str, float] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "num_pred": float(num_pred),
            "num_labels": float(total_labels),
            "covered": float(covered),
        }
        if compute_apc:
            entry["apc"] = prediction_apc(pred, labels_by_acc)
        out[float(th)] = entry
    return out


def summarize_metrics(metrics: dict[float, dict[str, float]]) -> dict[str, Any]:
    best_th = max(metrics, key=lambda t: metrics[t]["f1"])
    return {
        "best_threshold": best_th,
        "best": metrics[best_th],
        "at_0.7": metrics.get(0.7),
    }


def show_acc_predictions(
    rows: Sequence[Sequence], score_fn: ScoreFunction
) -> tuple[dict[str, list[tuple[tuple[int, int], float]]], dict[str, list[tuple[int, int]]]]:
    """Score the first occurrence of each accession's candidate list (show_acc)."""

    labels = group_labels(rows, dedupe=False)
    first: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    for seq, _label, acc, cands in rows:
        if acc not in first:
            first[acc] = (seq, [(int(s), int(e)) for s, e in cands])
    preds: dict[str, list[tuple[tuple[int, int], float]]] = {}
    for acc, (seq, cands) in first.items():
        probs = score_fn(seq, cands)
        preds[acc] = list(zip(cands, probs, strict=True))
    return preds, labels


def show_acc_metrics(
    rows: Sequence[Sequence], score_fn: ScoreFunction
) -> tuple[dict[str, Any], dict[float, dict[str, float]]]:
    preds, labels = show_acc_predictions(rows, score_fn)
    metrics = evaluate_thresholds(preds, labels)
    return summarize_metrics(metrics), metrics


def ccheck_metrics(
    rows: Sequence[Sequence], score_fn: ScoreFunction
) -> tuple[dict[str, Any], dict[float, dict[str, float]]]:
    """Reproduce ``CCCheck_model`` from NLSExplorer-accmodel.py."""

    labels = group_labels(rows, dedupe=False)
    results = []
    for seq, _label, acc, cands in rows:
        merged = merge_intervals([(int(s), int(e)) for s, e in cands])
        probs = score_fn(seq, merged)
        indicators = [
            1 if any(overlaps(seg, lab) for lab in labels[acc]) else 0 for seg in merged
        ]
        results.append(
            {
                "acc": acc,
                "segments": merged,
                "probabilities": probs,
                "indicators": indicators,
            }
        )
    out: dict[float, dict[str, float]] = {}
    for th_int in range(10, 100):
        th = th_int / 100
        nb = pb = fb = 0
        pre_result: dict[str, list[Sequence[int]]] = {}
        for row in results:
            pos_probs = []
            for seg, prob, ind in zip(
                row["segments"], row["probabilities"], row["indicators"], strict=True
            ):
                if prob >= th:
                    pre_result.setdefault(row["acc"], []).append(seg)
                if ind == 1:
                    if prob >= th:
                        pb += 1
                    pos_probs.append(prob)
                else:
                    if prob >= th:
                        fb += 1
            if pos_probs and max(pos_probs) >= th:
                nb += 1
        recall = nb / len(rows) if rows else 0.0
        precision = pb / (pb + fb) if (pb + fb) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[th] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "num_pred": float(pb + fb),
            "num_labels": float(len(rows)),
            "covered": float(nb),
            "apc": prediction_apc(pre_result, labels),
        }
    return summarize_metrics(out), out


def evaluate_benchmark(
    score_fn: ScoreFunction,
    *,
    dataset: str,
    protocol: str = "ccheck",
    threshold: float = 0.7,
) -> dict[str, float]:
    """Evaluate one dataset at a fixed threshold."""

    rows = load_benchmark_rows(dataset)
    if protocol == "ccheck":
        _summary, metrics = ccheck_metrics(rows, score_fn)
    elif protocol == "show_acc":
        _summary, metrics = show_acc_metrics(rows, score_fn)
    else:
        raise ValueError("protocol must be 'ccheck' or 'show_acc'")
    key = round(float(threshold), 2)
    if key not in metrics:
        raise ValueError(
            f"threshold {threshold} is outside the evaluated grid (0.10-0.99)"
        )
    return dict(metrics[key])


__all__ = [
    "DATASETS",
    "PUBLISHED_F1",
    "PUBLISHED_PRECISION",
    "PUBLISHED_RECALL",
    "RELEASED_F1",
    "RELEASED_PRECISION",
    "RELEASED_RECALL",
    "THRESHOLDS",
    "ccheck_metrics",
    "evaluate_benchmark",
    "evaluate_thresholds",
    "group_labels",
    "load_benchmark_rows",
    "merge_intervals",
    "overlaps",
    "prediction_apc",
    "show_acc_metrics",
    "show_acc_predictions",
    "summarize_metrics",
]
