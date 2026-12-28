"""Default checkpoint locations and resumable downloads."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

from .checkpoint import (
    DEFAULT_CHECKPOINT_URL,
    download_checkpoint,
    require_intact_checkpoint,
)
from .embedding import (
    ESM1B_FILENAME,
    ESM1B_REGRESSION_FILENAME,
    ESM1B_REGRESSION_URL,
    ESM1B_URL,
)

DEFAULT_RECOMMENDATION_FILENAME = "NLSExplorer_recommendation_v1.3.0.pt"
DEFAULT_RECOMMENDATION_URL = (
    "https://github.com/Dsadd4/NLSExplorer_1.0/releases/download/"
    "v1.3.0/NLSExplorer_recommendation_v1.3.0.pt"
)
DEFAULT_BENCHMARK_EMBEDDINGS_FILENAME = "NLSExplorer_insp_benchmark_embeddings.pt"
DEFAULT_BENCHMARK_EMBEDDINGS_URL = (
    "https://github.com/Dsadd4/NLSExplorer_1.0/releases/download/"
    "v1.3.0/NLSExplorer_insp_benchmark_embeddings.pt"
)


def cache_directory() -> Path:
    """Return the user cache directory that holds downloaded checkpoints."""

    cache_root = Path(
        os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    ).expanduser()
    return cache_root / "nlsexplorer"


def default_checkpoint_path() -> Path:
    return cache_directory() / "NLS_loc_modeltes.pt"


def default_esm_path() -> Path:
    return cache_directory() / ESM1B_FILENAME


def default_recommendation_path() -> Path:
    return cache_directory() / DEFAULT_RECOMMENDATION_FILENAME


def default_benchmark_embeddings_path() -> Path:
    return cache_directory() / DEFAULT_BENCHMARK_EMBEDDINGS_FILENAME


def progress(downloaded: int, total: int | None) -> None:
    """Print a one-line download progress indicator to stderr."""

    if total:
        message = (
            f"\rDownloading: {downloaded / 1e9:.2f}/{total / 1e9:.2f} GB "
            f"({100 * downloaded / total:.1f}%)"
        )
    else:
        message = f"\rDownloading: {downloaded / 1e9:.2f} GB"
    print(message, end="", file=sys.stderr, flush=True)


def download_esm_files(
    output_directory: str | Path, *, overwrite: bool = False
) -> tuple[Path, Path]:
    """Download ESM-1b and its contact-regression file into ``output_directory``."""

    output_directory = Path(output_directory).expanduser()
    model_path = output_directory / ESM1B_FILENAME
    regression_path = output_directory / ESM1B_REGRESSION_FILENAME
    download_checkpoint(
        model_path,
        url=ESM1B_URL,
        overwrite=overwrite,
        progress=progress,
        validator=None,
    )
    print(file=sys.stderr)
    download_checkpoint(
        regression_path,
        url=ESM1B_REGRESSION_URL,
        overwrite=overwrite,
        progress=progress,
        validator=None,
    )
    print(file=sys.stderr)
    return model_path, regression_path


def ensure_checkpoint(
    path: str | Path,
    url: str,
    *,
    download: bool,
    overwrite: bool = False,
    validator: Callable[[Path], object] | None = require_intact_checkpoint,
) -> Path:
    """Return ``path``, downloading it from ``url`` when it is missing."""

    destination = Path(path).expanduser()
    if destination.is_file() and not overwrite:
        return destination
    if not download:
        raise FileNotFoundError(
            f"{destination} is missing. Re-run with download enabled or "
            f"call `nlsexplorer download-...` first."
        )
    return download_checkpoint(
        destination,
        url=url,
        overwrite=overwrite,
        progress=progress,
        validator=validator,
    )


__all__ = [
    "DEFAULT_BENCHMARK_EMBEDDINGS_URL",
    "DEFAULT_BENCHMARK_EMBEDDINGS_FILENAME",
    "DEFAULT_CHECKPOINT_URL",
    "DEFAULT_RECOMMENDATION_FILENAME",
    "DEFAULT_RECOMMENDATION_URL",
    "cache_directory",
    "default_benchmark_embeddings_path",
    "default_checkpoint_path",
    "default_esm_path",
    "default_recommendation_path",
    "download_esm_files",
    "ensure_checkpoint",
    "progress",
]
