"""Evaluate a recommendation checkpoint on the INSP sets.

The two evaluation protocols mirror the published research scripts:

* ``show_acc`` -- score the first occurrence of each accession's candidate
  list and report segment-level precision/recall/F1/aPC (the training-time
  evaluation of the lightning script).
* ``ccheck`` -- merge each row's candidates, score all rows and report the
  ``CCCheck_model`` metrics (the accuracy-variant evaluation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import (  # noqa: E402
    ccheck_metrics,
    legacy_path,
    load_mydict,
    load_rows,
    show_acc_metrics,
)

from nlsexplorer.recommendation import load_recommendation_model  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--source", default="genetest", choices=["for_recom", "genetest"])
    p.add_argument("--datasets", default="yeast,hybrid")
    p.add_argument("--protocols", default="ccheck,show_acc")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def dataset_rows(repo_root, source, dataset):
    if source == "for_recom":
        return load_rows(repo_root, dataset, 0.3)
    names = {"yeast": "Yeast_test", "hybrid": "Hybrid_test", "train": "INSP_training"}
    return load_mydict(
        legacy_path(repo_root, "Recommendation_system", "A2KA_genetest", f"{names[dataset]}.pkl")
    )


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    embeddings = torch.load(args.embeddings, map_location="cpu")
    model = load_recommendation_model(args.model, device=device)

    def score_fn(seq, segments):
        embedding = embeddings[seq].to(device)
        with torch.inference_mode():
            return list(
                model.predict_proba(
                    embedding, [(int(s), int(e)) for s, e in segments]
                )
            )

    results = {}
    for dataset in [name.strip() for name in args.datasets.split(",") if name.strip()]:
        rows = dataset_rows(args.repo, args.source, dataset)
        for protocol in [p.strip() for p in args.protocols.split(",") if p.strip()]:
            if protocol == "ccheck":
                summary, metrics = ccheck_metrics(rows, score_fn)
            elif protocol == "show_acc":
                summary, metrics = show_acc_metrics(rows, score_fn)
            else:
                raise ValueError(f"unknown protocol: {protocol}")
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "protocol": protocol,
                        "summary": summary,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            results[f"{dataset}/{protocol}"] = summary
    payload = {"model": args.model, "results": results}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
