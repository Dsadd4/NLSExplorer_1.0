"""Train / cross-validate the NLSExplorer recommendation system.

Works against the data files shipped in Dsadd4/NLSExplorer_1.0
(``legacy/Recommendation_system/for_recom/*.pkl`` and ``A2KA_genetest/*.pkl``) and
ESM-1b embeddings produced by ``embed_esm.py``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import (  # noqa: E402
    build_examples_from_rows,
    build_training_examples,
    ccheck_metrics,
    legacy_path,
    load_mydict,
    load_rows,
    overlaps,
    show_acc_metrics,
)

from nlsexplorer.recommendation import (  # noqa: E402
    RecommendationModel,
    save_recommendation_checkpoint,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--variant", default="lightning", choices=["lightning", "accuracy"])
    p.add_argument("--hidden-dim", type=int, default=1280)
    p.add_argument(
        "--train-source",
        default="for_recom",
        choices=["for_recom", "genetest", "union", "file"],
    )
    p.add_argument("--train-file", default="")
    p.add_argument("--eval-source", default="for_recom", choices=["for_recom", "genetest", "both"])
    p.add_argument("--cofactors", default="0.6")
    p.add_argument("--example-mode", default="protein", choices=["protein", "rows"])
    p.add_argument("--no-aggregate-labels", action="store_true")
    p.add_argument("--no-merge-candidates", action="store_true")
    p.add_argument("--no-include-labels", action="store_true")
    p.add_argument("--balance-ratio", type=float, default=0.0)
    p.add_argument("--augment-shift-prob", type=float, default=0.0)
    p.add_argument("--neg-dropout", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    p.add_argument("--lr-scheduler", default="none", choices=["none", "cosine"])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--pos-weight", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cv", type=int, default=0)
    p.add_argument("--cv-limit", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--save-model", default="")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_segments(example, labels, args, rng):
    segs = [tuple(int(x) for x in s) for s in example["candidates"]]
    if not args.no_include_labels:
        segs.extend((int(a), int(b)) for a, b in labels)
    segs = list(dict.fromkeys(segs))
    y = [1.0 if any(overlaps(s, lab) for lab in labels) else 0.0 for s in segs]

    if args.neg_dropout > 0:
        keep = []
        for s, label in zip(segs, y, strict=True):
            if label == 1.0 or rng.random() >= args.neg_dropout:
                keep.append((s, label))
        segs = [s for s, _ in keep]
        y = [label for _, label in keep]

    if args.balance_ratio > 0:
        pos = [i for i, v in enumerate(y) if v == 1.0]
        neg = [i for i, v in enumerate(y) if v == 0.0]
        if pos and neg:
            n_neg = min(len(neg), max(1, int(round(args.balance_ratio * len(pos)))))
            keep = pos + rng.sample(neg, n_neg)
            keep.sort()
            segs = [segs[i] for i in keep]
            y = [y[i] for i in keep]

    if args.augment_shift_prob > 0:
        length = len(example["sequence"])
        new_segs = []
        new_y = []
        for s, label in zip(segs, y, strict=True):
            new_segs.append(s)
            new_y.append(label)
            if label == 1.0 and rng.random() < args.augment_shift_prob:
                span = s[1] - s[0]
                delta = rng.randint(-max(1, span // 2), max(1, span // 2))
                s2 = max(0, min(length - 1, s[0] + delta))
                e2 = max(0, min(length - 1, s[1] + delta))
                if e2 < s2:
                    s2, e2 = e2, s2
                new_segs.append((s2, e2))
                new_y.append(label)
        segs, y = new_segs, new_y
    return segs, y


def build_optimizer(model, args):
    if args.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def train_model(args, examples, labels_by_acc, embeddings, device, val_fn=None):
    set_seed(args.seed)
    model = RecommendationModel(
        variant=args.variant, hidden_dim=args.hidden_dim, dropout=args.dropout
    ).to(device)
    optimizer = build_optimizer(model, args)
    pos_weight = torch.tensor([args.pos_weight], device=device) if args.pos_weight > 0 else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed * 100003 + epoch)
        order = list(range(len(examples)))
        rng.shuffle(order)
        total_loss = 0.0
        count = 0
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        t0 = time.time()
        for step, idx in enumerate(order, start=1):
            example = examples[idx]
            labels = example["labels"] if "labels" in example else labels_by_acc[example["accession"]]
            emb = embeddings[example["sequence"]].to(device)
            segs, y = make_training_segments(example, labels, args, rng)
            if not segs:
                continue
            logits = model.score_segments(
                emb.unsqueeze(0), torch.tensor([emb.size(0)], device=device), [segs]
            )[0]
            target = torch.tensor(y, dtype=torch.float32, device=device)
            loss = criterion(logits, target)
            (loss / max(1, args.grad_accum)).backward()
            total_loss += float(loss.detach())
            count += 1
            pending += 1
            if pending >= args.grad_accum or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
        record = {
            "epoch": epoch,
            "loss": total_loss / max(1, count),
            "seconds": round(time.time() - t0, 2),
            "lr": optimizer.param_groups[0]["lr"],
        }
        if scheduler is not None:
            scheduler.step()
        if val_fn is not None and args.eval_every > 0 and epoch % args.eval_every == 0:
            summary = val_fn(model)
            record["val"] = summary
            if best is None or summary["at_0.7"]["f1"] > best["at_0.7"]["f1"]:
                best = summary
        print(json.dumps(record, ensure_ascii=False), flush=True)
        history.append(record)
    return model, history, best


def score_fn_factory(model, embeddings, device):
    def score_fn(seq, segments):
        model.eval()
        with torch.inference_mode():
            emb = embeddings[seq].to(device)
            return list(
                model.predict_proba(
                    emb, [(int(s), int(e)) for s, e in segments]
                )
            )

    return score_fn


def filter_rows(rows, accessions=None):
    if accessions is None:
        return list(rows)
    return [row for row in rows if row[2] in accessions]


def dataset_rows(repo_root, source, dataset):
    if source == "for_recom":
        return load_rows(repo_root, dataset, 0.3)
    names = {"yeast": "Yeast_test", "hybrid": "Hybrid_test", "train": "INSP_training"}
    return load_mydict(
        legacy_path(repo_root, "Recommendation_system", "A2KA_genetest", f"{names[dataset]}.pkl")
    )


def eval_sources(args, model, embeddings, device, accessions=None):
    fn = score_fn_factory(model, embeddings, device)
    sources = ["for_recom", "genetest"] if args.eval_source == "both" else [args.eval_source]
    result = {}
    for source in sources:
        for dataset in ["yeast", "hybrid"]:
            rows = filter_rows(dataset_rows(args.repo, source, dataset), accessions)
            summary, metrics = show_acc_metrics(rows, fn)
            print(
                json.dumps(
                    {
                        "source": source,
                        "dataset": dataset,
                        "protocol": "show_acc",
                        "summary": summary,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            result[f"{source}/{dataset}"] = {
                "show_acc": {"summary": summary, "metrics": {str(k): v for k, v in metrics.items()}}
            }
    return result


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(args.device)
    embeddings = torch.load(args.embeddings, map_location="cpu")
    cofactors = [c.strip() for c in str(args.cofactors).split(",") if c.strip()]

    if args.train_source == "file":
        rows = load_mydict(args.train_file)
        examples, labels_by_acc = build_examples_from_rows(
            rows,
            example_mode=args.example_mode,
            aggregate_labels=not args.no_aggregate_labels,
            merge_candidates=not args.no_merge_candidates,
        )
    elif args.train_source == "for_recom":
        examples, labels_by_acc = build_training_examples(
            args.repo,
            cofactors,
            example_mode=args.example_mode,
            aggregate_labels=not args.no_aggregate_labels,
            merge_candidates=not args.no_merge_candidates,
        )
    elif args.train_source == "union":
        rows = list(dataset_rows(args.repo, "genetest", "train"))
        for cofactor in cofactors:
            rows.extend(load_rows(args.repo, "insp_train", cofactor))
        examples, labels_by_acc = build_examples_from_rows(
            rows,
            example_mode=args.example_mode,
            aggregate_labels=not args.no_aggregate_labels,
            merge_candidates=not args.no_merge_candidates,
        )
    else:
        rows = dataset_rows(args.repo, "genetest", "train")
        examples, labels_by_acc = build_examples_from_rows(
            rows,
            example_mode=args.example_mode,
            aggregate_labels=not args.no_aggregate_labels,
            merge_candidates=not args.no_merge_candidates,
        )
    examples = [e for e in examples if e["sequence"] in embeddings]
    print(
        json.dumps(
            {
                "variant": args.variant,
                "train_source": args.train_source,
                "examples": len(examples),
                "unique_accessions": len({e["accession"] for e in examples}),
                "cofactors": cofactors,
                "example_mode": args.example_mode,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.cv > 0:
        accessions = sorted({e["accession"] for e in examples})
        split_rng = random.Random(args.seed)
        split_rng.shuffle(accessions)
        folds = [set(accessions[i :: args.cv]) for i in range(args.cv)]
        if args.cv_limit > 0:
            folds = folds[: args.cv_limit]
        val_source = "for_recom" if args.eval_source == "for_recom" else "genetest"
        val_rows_all = dataset_rows(args.repo, val_source, "train")
        fold_results = []
        for fold_idx, holdout in enumerate(folds):
            fold_dir = out_dir / f"fold{fold_idx}" if out_dir else None
            if fold_dir:
                fold_dir.mkdir(parents=True, exist_ok=True)
            train_ex = [e for e in examples if e["accession"] not in holdout]
            print(f"===== fold {fold_idx + 1}/{args.cv} train={len(train_ex)} val={len(holdout)}", flush=True)
            val_rows = filter_rows(val_rows_all, holdout)
            fn_holder = {}

            def val_fn(model, rows=val_rows, holder=fn_holder):
                if "fn" not in holder:
                    holder["fn"] = score_fn_factory(model, embeddings, device)
                return show_acc_metrics(rows, holder["fn"])[0]

            model, history, best = train_model(
                args, train_ex, labels_by_acc, embeddings, device, val_fn=val_fn
            )
            summary = val_fn(model)
            result = {"fold": fold_idx, "summary": summary}
            fold_results.append(result)
            print(json.dumps({"fold_result": fold_idx, "summary": summary}, ensure_ascii=False), flush=True)
            if fold_dir:
                save_recommendation_checkpoint(model, fold_dir / "model.pt")
                (fold_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        agg = {
            "cv": len(fold_results),
            "val_source": val_source,
            "f1_at_0.7_mean": float(np.mean([r["summary"]["at_0.7"]["f1"] for r in fold_results])),
            "f1_at_0.7_std": float(np.std([r["summary"]["at_0.7"]["f1"] for r in fold_results])),
            "precision_at_0.7_mean": float(np.mean([r["summary"]["at_0.7"]["precision"] for r in fold_results])),
            "recall_at_0.7_mean": float(np.mean([r["summary"]["at_0.7"]["recall"] for r in fold_results])),
            "apc_at_0.7_mean": float(np.mean([r["summary"]["at_0.7"].get("apc", 0.0) for r in fold_results])),
            "best_f1_mean": float(np.mean([r["summary"]["best"]["f1"] for r in fold_results])),
            "best_threshold_mean": float(np.mean([r["summary"]["best_threshold"] for r in fold_results])),
            "folds": fold_results,
        }
        print("===== CV SUMMARY", json.dumps(agg, ensure_ascii=False), flush=True)
        if out_dir:
            (out_dir / "cv_summary.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2))
        return

    model, history, best = train_model(args, examples, labels_by_acc, embeddings, device)
    result = {"args": vars(args), "history": history, "best_val": best}
    if args.eval_test:
        test_outputs = eval_sources(args, model, embeddings, device)
        result["test"] = test_outputs
        if args.eval_source in ("genetest", "both"):
            fn = score_fn_factory(model, embeddings, device)
            for dataset in ["yeast", "hybrid"]:
                rows = dataset_rows(args.repo, "genetest", dataset)
                summary, metrics = ccheck_metrics(rows, fn)
                print(
                    json.dumps(
                        {
                            "source": "genetest",
                            "dataset": dataset,
                            "protocol": "ccheck",
                            "summary": summary,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                result["test"].setdefault(f"genetest/{dataset}", {})["ccheck"] = {
                    "summary": summary,
                    "metrics": {str(k): v for k, v in metrics.items()},
                }
    if args.save_model:
        save_path = Path(args.save_model)
    elif out_dir is not None:
        save_path = out_dir / "model.pt"
    else:
        save_path = None
    if save_path is not None:
        save_recommendation_checkpoint(model, save_path)
        print(f"saved model to {save_path}", flush=True)
    if out_dir:
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
