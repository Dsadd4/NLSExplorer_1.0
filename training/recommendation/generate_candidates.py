"""Generate A2KA key-segment candidates for an annotated NLS dataset.

Mirrors the candidate-generation procedure recorded in
``legacy/NLSEXplorer_A2KA/Select_prediction.py`` (cofactor top-k, gap merge, short
segment stretch), using the maintained v1.1.0 A2KA checkpoint.
"""
from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import legacy_path, load_mydict  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--a2ka-checkpoint", required=True)
    p.add_argument("--dataset", default="swiss", choices=["swiss"])
    p.add_argument("--cofactors", default="0.3,0.6")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selective", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def random_stretch(segment: tuple[int, int], target_diff: int, max_len: int, rng: random.Random) -> tuple[int, int]:
    start, end = segment
    guard = 0
    while int(end - start) != target_diff and guard < 10000:
        guard += 1
        flag = rng.choice([0, 1])
        if flag == 0 and start >= 1:
            start -= 1
        elif end < max_len:
            end += 1
        if end >= max_len and start == 0:
            break
    return start, end


def segmentize(
    attention: np.ndarray,
    cofactor: float,
    seq_len: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    y = torch.softmax(torch.tensor(np.asarray(attention)).reshape(-1), dim=0).numpy()
    length = min(seq_len, 1022)
    find_way = int(cofactor * length)
    if find_way <= 1:
        find_way = 2
    find_way = min(find_way, len(y))
    segment = np.sort(np.argsort(-y)[:find_way])
    groups: list[tuple[int, int]] = []
    begin = int(segment[0])
    for i in range(len(segment) - 1):
        if abs(int(segment[i]) - int(segment[i + 1])) > 2:
            groups.append((begin, int(segment[i])))
            begin = int(segment[i + 1])
    groups.append((begin, int(segment[-1])))

    out: list[tuple[int, int]] = []
    for seg in groups:
        if seg[1] - seg[0] < 3:
            add_len = rng.choices([0, 1, 2], weights=[0.5, 0.3, 0.2])[0]
            seg = random_stretch(seg, 3 + add_len, seq_len, rng)
        out.append((int(seg[0]), int(seg[1])))
    return out


def main(argv=None):
    args = parse_args(argv)
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "src"))
    from nlsexplorer.checkpoint import load_model
    from nlsexplorer.regions import (
        aggregate_basic_unit_attention,
        aggregate_layer_attention,
        load_selective_bau_indices,
    )

    device = torch.device(args.device)
    model = load_model(args.a2ka_checkpoint, device=device)
    model.eval()
    selective = load_selective_bau_indices() if args.selective else None

    embeddings = torch.load(args.embeddings, map_location="cpu")
    swiss = load_mydict(
        legacy_path(repo, "NLSEXplorer_A2KA", "Multi_data", "Swiss_2024_EXP_NLS_data.pkl")
    )
    cofactors = [c.strip() for c in args.cofactors.split(",") if c.strip()]

    rng = random.Random(args.seed)
    rows_by_cofactor: dict[str, list] = {c: [] for c in cofactors}
    with torch.inference_mode():
        for item in swiss:
            seq, label, acc = item[0][:1022], item[1], item[2]
            if seq not in embeddings:
                print("missing embedding", acc, flush=True)
                continue
            emb = embeddings[seq].to(device)
            output = model(emb.unsqueeze(0))
            if selective is not None:
                attention = aggregate_basic_unit_attention(output[2], selective)[0]
            else:
                attention = aggregate_layer_attention(output[1])[0]
            profile = attention.cpu().numpy()
            for c in cofactors:
                cands = segmentize(profile, float(c), len(seq), rng)
                rows_by_cofactor[c].append([seq, label, acc, cands])
    for c, rows in rows_by_cofactor.items():
        path = Path(args.out.format(cofactor=c))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(rows, f)
        print(f"wrote {path} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
