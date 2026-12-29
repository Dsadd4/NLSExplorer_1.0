"""Full reproduction of the released recommendation recipe.

Runs the complete pipeline from a repository checkout:

1. download ESM-1b if needed;
2. build the residue-embedding table;
3. train the single ``NLSExplorer-accuracy`` model with the released recipe;
4. evaluate it on the INSP yeast/hybrid benchmark and print the comparison
   with the published F1 scores.

    python training/recommendation/reproduce_full.py --device cuda

The 25-epoch training takes about 70 minutes on a T4 GPU.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from nlsexplorer.assets import default_esm_path, download_esm_files  # noqa: E402
from nlsexplorer.reproduce import reproduce_recommendation  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--repo", default=str(REPO_ROOT), help="Repository root.")
    p.add_argument("--out", default="", help="Output directory (default: runs/full_reproduction).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--embeddings", default="", help="Reuse an existing embeddings.pt.")
    p.add_argument("--esm-checkpoint", default="", help="Local ESM-1b checkpoint.")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-download", action="store_true", help="Never download missing files.")
    return p.parse_args(argv)


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo).resolve()
    out = Path(args.out).expanduser() if args.out else repo / "runs" / "full_reproduction"
    out.mkdir(parents=True, exist_ok=True)

    embeddings = Path(args.embeddings).expanduser() if args.embeddings else out / "embeddings.pt"
    if not embeddings.is_file():
        esm_path = (
            Path(args.esm_checkpoint).expanduser()
            if args.esm_checkpoint
            else default_esm_path()
        )
        if not esm_path.is_file():
            if args.no_download:
                raise FileNotFoundError(f"ESM-1b checkpoint not found: {esm_path}")
            print("Downloading ESM-1b...", flush=True)
            download_esm_files(esm_path.parent)
        run(
            [
                sys.executable,
                str(HERE / "prepare_embeddings.py"),
                "--repo",
                str(repo),
                "--out",
                str(embeddings),
                "--esm-checkpoint",
                str(esm_path),
                "--device",
                args.device,
            ]
        )
    else:
        print(f"Using existing embeddings: {embeddings}", flush=True)

    run(
        [
            sys.executable,
            str(HERE / "train_recommendation.py"),
            "--repo",
            str(repo),
            "--embeddings",
            str(embeddings),
            "--variant",
            "accuracy",
            "--train-source",
            "union",
            "--cofactors",
            "0.3,0.6",
            "--eval-source",
            "genetest",
            "--example-mode",
            "rows",
            "--balance-ratio",
            "1.0",
            "--dropout",
            "0.1",
            "--epochs",
            str(args.epochs),
            "--lr",
            "1e-5",
            "--seed",
            str(args.seed),
            "--eval-test",
            "--device",
            args.device,
            "--out",
            str(out),
        ]
    )

    result = reproduce_recommendation(
        device=args.device,
        checkpoint=out / "model.pt",
        embeddings=embeddings,
        download=False,
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
