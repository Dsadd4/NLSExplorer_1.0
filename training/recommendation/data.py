"""Shared data and metric helpers for the NLSExplorer recommendation experiments."""
from __future__ import annotations

import pickle
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from pathlib import Path

THRESHOLDS = tuple(round(i / 100, 2) for i in range(5, 100))


def load_mydict(path: str | Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def legacy_path(repo_root: str | Path, *parts: str) -> Path:
    """Resolve a research-artifact path in either checkout layout.

    Current checkouts keep the historical artifacts under ``legacy/``; older
    clones have them at the repository root.
    """
    repo = Path(repo_root)
    candidate = repo / "legacy"
    for part in parts:
        candidate = candidate / part
    return candidate if candidate.exists() else repo.joinpath(*parts)


def overlaps(a: Sequence[int], b: Sequence[int]) -> bool:
    """Inclusive interval overlap (matches the published ``ju_cover``)."""
    return a[0] <= b[1] and b[0] <= a[1]


def merge_intervals(intervals: Iterable[Sequence[int]], adjacent: bool = True) -> list[tuple[int, int]]:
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


def load_rows(repo_root: str | Path, dataset: str, cofactor: float | str = 0.3) -> list[list]:
    """Load one of the candidate pickle files shipped with the repository.

    dataset: ``insp_train``, ``yeast`` or ``hybrid`` (``hybrd2_*`` files).
    """
    repo = Path(repo_root)
    prefix = {"insp_train": "insp_train", "yeast": "yeast", "hybrid": "hybrd2"}[dataset]
    path = legacy_path(repo, "Recommendation_system", "for_recom", f"{prefix}_{cofactor}.pkl")
    return load_mydict(path)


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


def build_training_examples(
    repo_root: str | Path,
    cofactors: Sequence[str],
    *,
    example_mode: str = "protein",
    aggregate_labels: bool = True,
    merge_candidates: bool = True,
    include_mismatched_sequences: bool = False,
) -> tuple[list[dict], dict[str, list[tuple[int, int]]]]:
    """Build training examples from the INSP training candidate files.

    Returns ``(examples, labels_by_accession)``. Each example is a dict with
    ``accession``, ``sequence`` and ``candidates`` (list of inclusive tuples).
    """
    rows_by_cofactor = [load_rows(repo_root, "insp_train", c) for c in cofactors]
    labels_by_acc: dict[str, list[tuple[int, int]]] = OrderedDict()
    seq_by_acc: dict[str, str] = {}
    for rows in rows_by_cofactor:
        for seq, label, acc, _cands in rows:
            seq_by_acc.setdefault(acc, seq)
            item = (int(label[0]), int(label[1]))
            labels_by_acc.setdefault(acc, [])
            if item not in labels_by_acc[acc]:
                labels_by_acc[acc].append(item)

    examples: list[dict] = []
    if example_mode == "protein":
        cand_sets: dict[str, set[tuple[int, int]]] = {acc: set() for acc in seq_by_acc}
        for rows in rows_by_cofactor:
            for seq, _label, acc, cands in rows:
                if not include_mismatched_sequences and seq != seq_by_acc[acc]:
                    continue
                for s, e in cands:
                    cand_sets[acc].add((int(s), int(e)))
        for acc, seq in seq_by_acc.items():
            cands = sorted(cand_sets[acc])
            if merge_candidates:
                cands = merge_intervals(cands)
            examples.append({"accession": acc, "sequence": seq, "candidates": cands})
    elif example_mode == "rows":
        for fi, rows in enumerate(rows_by_cofactor):
            for ri, (seq, label, acc, cands) in enumerate(rows):
                segs = sorted((int(s), int(e)) for s, e in cands)
                if merge_candidates:
                    segs = merge_intervals(segs)
                labels = labels_by_acc[acc] if aggregate_labels else [(int(label[0]), int(label[1]))]
                examples.append(
                    {
                        "accession": acc,
                        "sequence": seq,
                        "candidates": segs,
                        "row_label": (int(label[0]), int(label[1])),
                        "labels": labels,
                        "source": f"{cofactors[fi]}:{ri}",
                    }
                )
    else:
        raise ValueError(f"unknown example_mode: {example_mode}")
    return examples, labels_by_acc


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
    """Publication "prediction-aPC" (the CCCheck_model / NLSExplorer version).

    Only accessions with at least one predicted segment take part, matching
    ``cal_apc`` in ``NLSExplorer-accmodel.py``.
    """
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
        entry = {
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


def summarize_metrics(metrics: dict[float, dict[str, float]]) -> dict:
    best_th = max(metrics, key=lambda t: metrics[t]["f1"])
    at_07 = metrics.get(0.7)
    return {
        "best_threshold": best_th,
        "best": metrics[best_th],
        "at_0.7": at_07,
    }


def build_examples_from_rows(
    rows: Sequence[Sequence],
    *,
    example_mode: str = "protein",
    aggregate_labels: bool = True,
    merge_candidates: bool = True,
) -> tuple[list[dict], dict[str, list[tuple[int, int]]]]:
    """Build training examples from an arbitrary 4-field row list."""
    labels_by_acc: dict[str, list[tuple[int, int]]] = OrderedDict()
    seq_by_acc: dict[str, str] = {}
    for seq, label, acc, _cands in rows:
        seq_by_acc.setdefault(acc, seq)
        labels_by_acc.setdefault(acc, [])
        item = (int(label[0]), int(label[1]))
        if item not in labels_by_acc[acc]:
            labels_by_acc[acc].append(item)
    examples: list[dict] = []
    if example_mode == "protein":
        cand_sets: dict[str, set[tuple[int, int]]] = {acc: set() for acc in seq_by_acc}
        for seq, _label, acc, cands in rows:
            if seq != seq_by_acc[acc]:
                continue
            for s, e in cands:
                cand_sets[acc].add((int(s), int(e)))
        for acc, seq in seq_by_acc.items():
            cands = sorted(cand_sets[acc])
            if merge_candidates:
                cands = merge_intervals(cands)
            examples.append({"accession": acc, "sequence": seq, "candidates": cands})
    elif example_mode == "rows":
        for ri, (seq, label, acc, cands) in enumerate(rows):
            segs = sorted((int(s), int(e)) for s, e in cands)
            if merge_candidates:
                segs = merge_intervals(segs)
            labels = labels_by_acc[acc] if aggregate_labels else [(int(label[0]), int(label[1]))]
            examples.append(
                {
                    "accession": acc,
                    "sequence": seq,
                    "candidates": segs,
                    "row_label": (int(label[0]), int(label[1])),
                    "labels": labels,
                    "source": str(ri),
                }
            )
    else:
        raise ValueError(f"unknown example_mode: {example_mode}")
    return examples, labels_by_acc


def show_acc_predictions(rows, score_fn):
    """Score the first occurrence of each accession's candidate list (show_acc)."""
    labels = group_labels(rows, dedupe=False)
    first = {}
    for seq, _label, acc, cands in rows:
        if acc not in first:
            first[acc] = (seq, [(int(s), int(e)) for s, e in cands])
    preds = {}
    for acc, (seq, cands) in first.items():
        probs = score_fn(seq, cands)
        preds[acc] = list(zip(cands, probs, strict=True))
    return preds, labels


def show_acc_metrics(rows, score_fn):
    preds, labels = show_acc_predictions(rows, score_fn)
    metrics = evaluate_thresholds(preds, labels)
    return summarize_metrics(metrics), metrics


def ccheck_metrics(rows, score_fn):
    """Reproduce ``CCCheck_model`` from NLSExplorer-accmodel.py."""
    labels = group_labels(rows, dedupe=False)
    results = []
    for seq, _label, acc, cands in rows:
        merged = merge_intervals([(int(s), int(e)) for s, e in cands])
        probs = score_fn(seq, merged)
        indicators = [
            1 if any(overlaps(seg, lab) for lab in labels[acc]) else 0
            for seg in merged
        ]
        results.append({"acc": acc, "segments": merged, "probabilities": probs, "indicators": indicators})
    out = {}
    for th_int in range(10, 100):
        th = th_int / 100
        nb = pb = fb = 0
        pre_result: dict[str, list] = {}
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


def prediction_apc_global(
    predictions: dict[str, list[Sequence[int]]],
    labels_by_acc: dict[str, list[tuple[int, int]]],
) -> float:
    """Paper-equation prediction-aPC over the whole recommendation set."""
    pred_len = sum(
        int(seg[1]) - int(seg[0]) + 1
        for segs in predictions.values()
        for seg in segs
    )
    nls_len = sum(
        int(lab[1]) - int(lab[0]) + 1
        for labs in labels_by_acc.values()
        for lab in labs
    )
    covered = 0
    for acc, segs in predictions.items():
        merged_labels = merge_intervals(labels_by_acc.get(acc, []))
        for seg in segs:
            for lab in merged_labels:
                start = max(int(seg[0]), int(lab[0]))
                end = min(int(seg[1]), int(lab[1]))
                if start <= end:
                    covered += end - start + 1
    denominator = pred_len + nls_len - covered
    return covered / denominator if denominator > 0 else 0.0
