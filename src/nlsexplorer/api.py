"""High-level, batteries-included interface for NLSExplorer prediction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .assets import (
    DEFAULT_RECOMMENDATION_URL,
    default_checkpoint_path,
    default_esm_path,
    default_recommendation_path,
    download_esm_files,
    ensure_checkpoint,
)
from .checkpoint import DEFAULT_CHECKPOINT_URL
from .predictor import NLSExplorerPredictor, Prediction


class NLSExplorer:
    """Two-stage NLSExplorer: A2KA attention regions plus NLS recommendation.

    ``from_pretrained`` resolves the released checkpoints from the local cache
    and downloads anything that is missing.

    Examples
    --------
    >>> from nlsexplorer import NLSExplorer
    >>> explorer = NLSExplorer.from_pretrained()  # doctest: +SKIP
    >>> prediction = explorer.predict("MSSAKRRKKLSSSSKVR")[0]  # doctest: +SKIP
    >>> prediction.nuclear_probability  # doctest: +SKIP
    """

    def __init__(self, predictor: NLSExplorerPredictor) -> None:
        self.predictor = predictor

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str = "auto",
        download: bool = True,
        with_recommendation: bool = True,
        checkpoint: str | Path | None = None,
        esm_checkpoint: str | Path | None = None,
        recommendation_checkpoint: str | Path | None = None,
        recommendation_threshold: float | None = None,
    ) -> NLSExplorer:
        """Load the released models, downloading missing files when allowed."""

        checkpoint_path = ensure_checkpoint(
            Path(checkpoint).expanduser()
            if checkpoint is not None
            else default_checkpoint_path(),
            DEFAULT_CHECKPOINT_URL,
            download=download,
        )
        esm_path = (
            Path(esm_checkpoint).expanduser()
            if esm_checkpoint is not None
            else default_esm_path()
        )
        if not esm_path.is_file():
            if not download:
                raise FileNotFoundError(
                    f"ESM-1b checkpoint not found: {esm_path}. Run "
                    "`nlsexplorer download-esm` or pass download=True."
                )
            download_esm_files(esm_path.parent)

        recommendation_path: Path | None = None
        if with_recommendation:
            recommendation_path = ensure_checkpoint(
                Path(recommendation_checkpoint).expanduser()
                if recommendation_checkpoint is not None
                else default_recommendation_path(),
                DEFAULT_RECOMMENDATION_URL,
                download=download,
            )

        predictor = NLSExplorerPredictor.from_checkpoint(
            checkpoint_path,
            device=device,
            esm_checkpoint=esm_path,
            recommendation_checkpoint=recommendation_path,
            recommendation_threshold=recommendation_threshold,
        )
        return cls(predictor)

    def predict(
        self,
        sequences: str | Sequence[str],
        *,
        identifiers: Sequence[str] | None = None,
        batch_size: int = 1,
        attention_fraction: float = 0.10,
    ) -> list[Prediction]:
        """Predict nuclear localization and regions for one or more sequences."""

        if isinstance(sequences, str):
            sequences = [sequences]
        return self.predictor.predict(
            sequences,
            identifiers=identifiers,
            batch_size=batch_size,
            attention_fraction=attention_fraction,
        )


__all__ = ["NLSExplorer"]
