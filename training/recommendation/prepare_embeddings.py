"""Pre-compute ESM-1b residue embeddings for all NLSExplorer datasets.

Runs on CPU or GPU.  Sorts sequences by length and caps tokens per batch so
that long proteins do not exhaust GPU memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import legacy_path, load_mydict  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--esm-checkpoint", default="")
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--max-batch", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--include-swiss", action="store_true")
    return p.parse_args(argv)


def collect_sequences(repo: Path, include_swiss: bool) -> list[str]:
    seqs: dict[str, None] = {}
    for_co = legacy_path(repo, "Recommendation_system", "for_recom")
    for path in sorted(for_co.glob("insp_train_*.pkl")):
        for seq, *_ in load_mydict(path):
            seqs[seq] = None
    for prefix in ("yeast", "hybrd2"):
        for cofactor in ("0.3", "0.6"):
            path = for_co / f"{prefix}_{cofactor}.pkl"
            if path.exists():
                for seq, *_ in load_mydict(path):
                    seqs[seq] = None
    if include_swiss:
        swiss = legacy_path(repo, "NLSEXplorer_A2KA", "Multi_data", "Swiss_2024_EXP_NLS_data.pkl")
        if swiss.exists():
            for item in load_mydict(swiss):
                seqs[item[0][:1022]] = None
    # ESM-1b accepts at most 1022 residues; mirror the published truncation.
    return [seq[:1022] for seq in seqs]


def load_model(checkpoint: str, device: str):
    import esm

    if checkpoint:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        # The legacy ESM-1b checkpoint (7.8 GB) cannot be memory-mapped.
        # Load it straight to the GPU so host RAM only holds the final 650M model.
        model_data = torch.load(path, map_location=device, weights_only=False)
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            path.stem, model_data, None
        )
        del model_data
        import gc

        gc.collect()
    else:
        model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
    model = model.eval().to(device)
    return model, alphabet


def make_batches(sequences: list[str], alphabet, max_tokens: int, max_batch: int):
    ordered = sorted(sequences, key=len)
    batch: list[str] = []
    tokens = 0
    for seq in ordered:
        cost = len(seq) + 2
        if batch and (tokens + cost > max_tokens or len(batch) >= max_batch):
            yield batch
            batch = []
            tokens = 0
        batch.append(seq)
        tokens += cost
    if batch:
        yield batch


def main(argv=None):
    args = parse_args(argv)
    device = args.device
    repo = Path(args.repo)
    sequences = collect_sequences(repo, args.include_swiss)
    print(json.dumps({"sequences": len(sequences), "device": device}, ensure_ascii=False), flush=True)

    model, alphabet = load_model(args.esm_checkpoint, device)
    converter = alphabet.get_batch_converter()
    embeddings: dict[str, torch.Tensor] = {}
    t0 = time.time()
    total = 0
    with torch.inference_mode():
        for batch in make_batches(sequences, alphabet, args.max_tokens, args.max_batch):
            data = [(str(i), seq) for i, seq in enumerate(batch)]
            _, _, tokens = converter(data)
            output = model(
                tokens.to(device),
                repr_layers=[33],
                return_contacts=False,
            )
            reps = output["representations"][33].detach().float().cpu()
            for idx, seq in enumerate(batch):
                embeddings[seq] = reps[idx, 1 : len(seq) + 1].clone()
            total += len(batch)
            print(
                json.dumps(
                    {"done": total, "total": len(sequences), "seconds": round(time.time() - t0, 1)},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, out)
    print(
        json.dumps(
            {
                "saved": str(out),
                "count": len(embeddings),
                "seconds": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
