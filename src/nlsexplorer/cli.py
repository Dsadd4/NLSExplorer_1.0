"""Command-line interface for NLSExplorer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .assets import (
    DEFAULT_RECOMMENDATION_URL,
    default_checkpoint_path,
    default_esm_path,
    default_recommendation_path,
    download_esm_files,
)
from .assets import (
    progress as _progress,
)
from .checkpoint import (
    DEFAULT_CHECKPOINT_URL,
    CheckpointKind,
    download_checkpoint,
    inspect_checkpoint,
    optimize_checkpoint,
    repack_extracted_checkpoint,
)
from .io import SequenceRecord, read_csv_sequences, read_fasta, write_predictions
from .predictor import NLSExplorerPredictor


def _download(args: argparse.Namespace) -> int:
    destination = Path(args.output).expanduser()
    result = download_checkpoint(
        destination,
        url=args.url,
        overwrite=args.overwrite,
        progress=_progress,
    )
    print(file=sys.stderr)
    print(result)
    return 0


def _download_esm(args: argparse.Namespace) -> int:
    model_path, _regression_path = download_esm_files(
        args.output_directory, overwrite=args.overwrite
    )
    print(model_path)
    return 0


def _download_recommendation(args: argparse.Namespace) -> int:
    destination = Path(args.output).expanduser()
    result = download_checkpoint(
        destination,
        url=args.url,
        overwrite=args.overwrite,
        progress=_progress,
    )
    print(file=sys.stderr)
    print(result)
    return 0


def _check(args: argparse.Namespace) -> int:
    inspection = inspect_checkpoint(args.checkpoint)
    print(f"path: {inspection.path}")
    print(f"kind: {inspection.kind.value}")
    print(f"message: {inspection.message}")
    if inspection.member_count is not None:
        print(f"members: {inspection.member_count}")
    if inspection.storage_count is not None:
        print(f"tensor storages: {inspection.storage_count}")
    return 0 if inspection.kind is CheckpointKind.INTACT else 2


def _recover(args: argparse.Namespace) -> int:
    result = repack_extracted_checkpoint(
        args.source,
        output=args.output,
        overwrite=args.overwrite,
    )
    print(result)
    return 0


def _optimize(args: argparse.Namespace) -> int:
    result = optimize_checkpoint(
        args.source,
        output=args.output,
        overwrite=args.overwrite,
    )
    print(result)
    return 0


def _prediction_records(args: argparse.Namespace) -> list[SequenceRecord]:
    if args.sequence:
        return [
            SequenceRecord(f"sequence_{index + 1}", sequence)
            for index, sequence in enumerate(args.sequence)
        ]
    if args.fasta:
        return read_fasta(args.fasta)
    return read_csv_sequences(
        args.csv,
        sequence_column=args.sequence_column,
        id_column=args.id_column,
    )


def _predict(args: argparse.Namespace) -> int:
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.exists():
        if not args.download:
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}. Run `nlsexplorer download-model` "
                "or add --download. The downloaded file must not be extracted."
            )
        download_checkpoint(checkpoint, progress=_progress)
        print(file=sys.stderr)

    esm_checkpoint = Path(args.esm_checkpoint).expanduser() if args.esm_checkpoint else None
    if esm_checkpoint is None and args.download:
        esm_checkpoint = default_esm_path()
        if not esm_checkpoint.exists():
            namespace = argparse.Namespace(
                output_directory=str(esm_checkpoint.parent),
                overwrite=False,
            )
            _download_esm(namespace)

    recommendation_checkpoint = args.recommendation_checkpoint
    if args.recommendation and recommendation_checkpoint is None:
        recommendation_checkpoint = default_recommendation_path()
    if recommendation_checkpoint is not None:
        recommendation_path = Path(recommendation_checkpoint).expanduser()
        if not recommendation_path.exists():
            if not args.download:
                raise FileNotFoundError(
                    f"Recommendation checkpoint not found: {recommendation_path}. "
                    "Run `nlsexplorer download-recommendation` or add --download."
                )
            download_checkpoint(
                recommendation_path, url=DEFAULT_RECOMMENDATION_URL, progress=_progress
            )
            print(file=sys.stderr)
        recommendation_checkpoint = recommendation_path

    records = _prediction_records(args)
    predictor = NLSExplorerPredictor.from_checkpoint(
        checkpoint,
        device=args.device,
        esm_checkpoint=esm_checkpoint,
        recommendation_checkpoint=recommendation_checkpoint,
        recommendation_threshold=args.recommendation_threshold,
        recommendation_attention_fraction=args.recommendation_fraction,
    )
    predictions = predictor.predict(
        [record.sequence for record in records],
        identifiers=[record.identifier for record in records],
        batch_size=args.batch_size,
        attention_fraction=args.attention_fraction,
    )
    write_predictions(
        [prediction.to_dict() for prediction in predictions],
        output=args.output,
        output_format=args.format,
    )
    return 0


def _reproduce(args: argparse.Namespace) -> int:
    from .reproduce import reproduce_recommendation

    result = reproduce_recommendation(
        device=args.device,
        protocol=args.protocol,
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        esm_checkpoint=args.esm_checkpoint,
        embeddings=args.embeddings,
        download=not args.no_download,
        threshold=args.threshold,
        output=args.output,
    )
    return 0 if result.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nlsexplorer",
        description="Nuclear localization prediction and interpretable A2KA analysis.",
    )
    parser.add_argument("--version", action="version", version="NLSExplorer 1.3.0")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser(
        "download-model", help="Download the lean NLSExplorer checkpoint with resume support."
    )
    download.add_argument("--output", default=str(default_checkpoint_path()))
    download.add_argument(
        "--url",
        default=DEFAULT_CHECKPOINT_URL,
    )
    download.add_argument("--overwrite", action="store_true")
    download.set_defaults(handler=_download)

    download_esm = commands.add_parser(
        "download-esm", help="Download ESM-1b and contact weights with resume support."
    )
    download_esm.add_argument(
        "--output-directory",
        default=str(default_checkpoint_path().parent),
    )
    download_esm.add_argument("--overwrite", action="store_true")
    download_esm.set_defaults(handler=_download_esm)

    download_recommendation = commands.add_parser(
        "download-recommendation",
        help="Download the NLS recommendation-system checkpoint with resume support.",
    )
    download_recommendation.add_argument(
        "--output", default=str(default_recommendation_path())
    )
    download_recommendation.add_argument("--url", default=DEFAULT_RECOMMENDATION_URL)
    download_recommendation.add_argument("--overwrite", action="store_true")
    download_recommendation.set_defaults(handler=_download_recommendation)

    check = commands.add_parser(
        "check-model", help="Identify intact, incomplete, or accidentally extracted checkpoints."
    )
    check.add_argument("checkpoint")
    check.set_defaults(handler=_check)

    recover = commands.add_parser(
        "recover-checkpoint", help="Repack an accidentally extracted checkpoint directory."
    )
    recover.add_argument("source")
    recover.add_argument("--output")
    recover.add_argument("--overwrite", action="store_true")
    recover.set_defaults(handler=_recover)

    optimize = commands.add_parser(
        "optimize-checkpoint",
        help="Remove only the published model's forward-unused ll weights.",
    )
    optimize.add_argument("source")
    optimize.add_argument("--output")
    optimize.add_argument("--overwrite", action="store_true")
    optimize.set_defaults(handler=_optimize)

    predict = commands.add_parser(
        "predict", help="Predict nuclear localization and candidate NLS regions."
    )
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sequence", action="append", help="Protein sequence; repeatable.")
    inputs.add_argument("--fasta", help="Input FASTA file.")
    inputs.add_argument("--csv", help="Input CSV file.")
    predict.add_argument("--sequence-column", default="sequence")
    predict.add_argument("--id-column", default="id")
    predict.add_argument("--checkpoint", default=str(default_checkpoint_path()))
    predict.add_argument("--download", action="store_true")
    predict.add_argument("--esm-checkpoint", help="Local ESM-1b checkpoint for offline use.")
    predict.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    predict.add_argument("--batch-size", type=int, default=1)
    predict.add_argument("--attention-fraction", type=float, default=0.10)
    predict.add_argument(
        "--recommendation",
        action="store_true",
        help="Score candidate NLS regions with the released recommendation model.",
    )
    predict.add_argument(
        "--recommendation-checkpoint",
        help="NLS recommendation-system checkpoint; scores A2KA key segments as NLSs.",
    )
    predict.add_argument(
        "--recommendation-threshold",
        type=float,
        default=None,
        help="Minimum recommendation probability (defaults to the checkpoint threshold).",
    )
    predict.add_argument(
        "--recommendation-fraction",
        type=float,
        default=0.3,
        help="Attention fraction used to generate recommendation candidates.",
    )
    predict.add_argument("--output")
    predict.add_argument("--format", choices=("json", "tsv"), default="json")
    predict.set_defaults(handler=_predict)

    reproduce = commands.add_parser(
        "reproduce",
        help="Reproduce the published INSP recommendation benchmark in one command.",
    )
    reproduce.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    reproduce.add_argument("--protocol", choices=("ccheck", "show_acc"), default="ccheck")
    reproduce.add_argument("--batch-size", type=int, default=1)
    reproduce.add_argument("--checkpoint", help="Recommendation checkpoint path.")
    reproduce.add_argument("--esm-checkpoint", help="Local ESM-1b checkpoint.")
    reproduce.add_argument("--embeddings", help="Precomputed benchmark embedding table.")
    reproduce.add_argument("--threshold", type=float, default=None)
    reproduce.add_argument(
        "--no-download",
        action="store_true",
        help="Use only local files; never download missing checkpoints.",
    )
    reproduce.add_argument("--output", help="Write the results as JSON.")
    reproduce.set_defaults(handler=_reproduce)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
