"""NLS recommendation-system module for NLSExplorer.

The second stage of NLSExplorer scores the key segments produced by A2KA and
returns the probability that each segment is a nuclear localization signal
(NLS).  The architecture matches the published recommendation models:

* ``lightning`` -- BiLSTM + 12-layer Mamba + Att_mlp
* ``accuracy``  -- an additional 3-layer Mamba over the full-protein embedding
  (the NLSExplorer-accuracy variant), followed by the same sequence stack.

Both variants are stored with the same parameter names as the original research
scripts so existing weights remain loadable.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.checkpoint import checkpoint as _checkpoint

from ._mamba import Mamba, MambaConfig
from .device import resolve_device

DEFAULT_HIDDEN_DIM = 1280
DEFAULT_VARIANT = "accuracy"
DEFAULT_THRESHOLD = 0.7
DEFAULT_ATTENTION_FRACTION = 0.3
DEFAULT_MERGE_GAP = 2
DEFAULT_MIN_REGION_LENGTH = 4
RECOMMENDATION_FORMAT = "nlsexplorer-recommendation"
RECOMMENDATION_FORMAT_VERSION = 2


@dataclass(frozen=True)
class RecommendedSegment:
    """A candidate NLS segment with the recommendation model's probability.

    Coordinates are zero-based and half-open, like :class:`~nlsexplorer.regions.Region`.
    """

    start: int
    end: int
    probability: float

    def to_dict(self, *, one_based: bool = True) -> dict[str, Any]:
        return {
            "start": self.start + 1 if one_based else self.start,
            "end": self.end if one_based else self.end - 1,
            "probability": self.probability,
        }


class SegmentAttention(nn.Module):
    """Attention pooling head used by the published ``Att_mlp`` classifier."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.atten_Matrix = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, embedding: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        rate_matrix = self.relu(self.atten_Matrix(embedding)).squeeze(-1)
        positions = torch.arange(embedding.size(1), device=embedding.device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)
        rate_matrix = rate_matrix.masked_fill(mask, float("-inf"))
        attention = torch.softmax(rate_matrix, dim=1)
        summary = (embedding * attention.unsqueeze(-1)).sum(1)
        summary = summary / torch.sqrt(lengths.to(summary.dtype)).unsqueeze(1)
        return self.layer_norm(summary), attention


class RecommendationModel(nn.Module):
    """NLSExplorer lightning / accuracy segment classifier."""

    def __init__(
        self,
        variant: str = DEFAULT_VARIANT,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if variant not in {"lightning", "accuracy"}:
            raise ValueError("variant must be 'lightning' or 'accuracy'")
        if hidden_dim < 4:
            raise ValueError("hidden_dim must be at least 4")
        self.variant = variant
        self.hidden_dim = hidden_dim
        lstm_dim = hidden_dim // 4
        self.lstm = nn.LSTM(
            hidden_dim, lstm_dim, 1, bidirectional=True, batch_first=True
        )
        self.cls = nn.Linear(lstm_dim * 2, 1)
        self.att_fu = SegmentAttention(lstm_dim * 2)
        self.mamb = Mamba(MambaConfig(d_model=hidden_dim // 2, n_layers=12))
        if variant == "accuracy":
            self.mamb1 = Mamba(MambaConfig(d_model=hidden_dim, n_layers=3))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @staticmethod
    def _normalize_segment(segment: Sequence[int], length: int) -> tuple[int, int]:
        start = max(0, min(int(segment[0]), length - 1))
        end = max(0, min(int(segment[1]), length - 1))
        if end < start:
            end = start
        return start, end

    def score_segments(
        self,
        embeddings: Tensor,
        lengths: Tensor,
        segments: Sequence[Sequence[Sequence[int]]],
        *,
        padded_token_budget: int = 768,
        use_checkpoint: bool = True,
    ) -> list[Tensor]:
        """Return per-protein logits for each protein's inclusive-end segments."""
        if self.variant == "accuracy":
            if use_checkpoint and self.training and torch.is_grad_enabled():
                embeddings = _checkpoint(
                    lambda value: self.mamb1(value) + value,
                    embeddings,
                    use_reentrant=False,
                )
            else:
                embeddings = self.mamb1(embeddings) + embeddings

        outputs: list[Tensor] = []
        for batch_index in range(embeddings.size(0)):
            length = int(lengths[batch_index])
            normalized = [
                self._normalize_segment(segment, length)
                for segment in segments[batch_index]
            ]
            if not normalized:
                outputs.append(embeddings.new_empty(0))
                continue
            items = sorted(
                ((start, end, index) for index, (start, end) in enumerate(normalized)),
                key=lambda item: item[1] - item[0],
            )
            chunks: list[list[tuple[int, int, int]]] = []
            current: list[tuple[int, int, int]] = []
            current_max = 0
            for item in items:
                segment_length = item[1] - item[0] + 1
                if (
                    current
                    and (len(current) + 1) * max(current_max, segment_length)
                    > padded_token_budget
                ):
                    chunks.append(current)
                    current = []
                    current_max = 0
                current.append(item)
                current_max = max(current_max, segment_length)
            if current:
                chunks.append(current)

            logits = embeddings.new_empty(len(normalized))
            for chunk in chunks:
                parts = [embeddings[batch_index, start : end + 1, :] for start, end, _ in chunk]
                lengths_tensor = torch.tensor(
                    [end - start + 1 for start, end, _ in chunk],
                    device=embeddings.device,
                )
                padded = pad_sequence(parts, batch_first=True)
                packed = pack_padded_sequence(
                    padded, lengths_tensor.cpu(), batch_first=True, enforce_sorted=False
                )
                output, _ = self.lstm(packed)
                output, _ = pad_packed_sequence(output, batch_first=True)
                if use_checkpoint and self.training and torch.is_grad_enabled():
                    output = _checkpoint(
                        lambda value: self.mamb(value) + value,
                        output,
                        use_reentrant=False,
                    )
                else:
                    output = self.mamb(output) + output
                summary, _ = self.att_fu(output, lengths_tensor)
                summary = self.dropout(summary)
                chunk_logits = self.cls(torch.relu(summary)).squeeze(-1)
                index = torch.tensor(
                    [item[2] for item in chunk], device=logits.device
                )
                logits.index_copy_(0, index, chunk_logits)
            outputs.append(logits)
        return outputs

    @torch.inference_mode()
    def predict_proba(
        self,
        embedding: Tensor,
        segments: Sequence[Sequence[int]],
        *,
        device: torch.device | None = None,
    ) -> tuple[float, ...]:
        """Score one protein's segments; returns probabilities in input order."""
        if embedding.ndim != 2:
            raise ValueError("embedding must have shape (sequence_length, hidden_dim)")
        if embedding.size(-1) != self.hidden_dim:
            raise ValueError(
                f"expected embedding dimension {self.hidden_dim}, "
                f"got {embedding.size(-1)}"
            )
        target = device or next(self.parameters()).device
        tensor = embedding.to(target)
        lengths = torch.tensor([tensor.size(0)], device=target)
        logits = self.score_segments(
            tensor.unsqueeze(0),
            lengths,
            [
                [
                    self._normalize_segment(segment, tensor.size(0))
                    for segment in segments
                ]
            ],
        )[0]
        return tuple(float(value) for value in torch.sigmoid(logits).cpu())


class RecommendationEnsemble:
    """Weighted probability average of several recommendation models."""

    def __init__(
        self,
        models: Sequence[RecommendationModel],
        weights: Sequence[float] | None = None,
    ) -> None:
        if not models:
            raise ValueError("at least one recommendation model is required")
        self.models = list(models)
        if weights is None:
            weights = [1.0] * len(self.models)
        if len(weights) != len(self.models):
            raise ValueError("weights must have the same length as models")
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("weights must have a positive sum")
        self.weights = [float(weight) / total for weight in weights]
        self.variant = "ensemble"
        self.hidden_dim = self.models[0].hidden_dim

    def to(self, device: str | torch.device) -> RecommendationEnsemble:
        for model in self.models:
            model.to(device)
        return self

    def eval(self) -> RecommendationEnsemble:
        for model in self.models:
            model.eval()
        return self

    @torch.inference_mode()
    def predict_proba(
        self,
        embedding: Tensor,
        segments: Sequence[Sequence[int]],
    ) -> tuple[float, ...]:
        stacked = torch.stack(
            [
                torch.tensor(
                    model.predict_proba(embedding, segments), dtype=torch.float32
                )
                for model in self.models
            ]
        )
        weights = torch.tensor(self.weights, dtype=torch.float32)
        combined = (stacked * weights[:, None]).sum(0)
        return tuple(float(value) for value in combined)


def load_recommendation_model(
    checkpoint: str | Path,
    *,
    device: str | torch.device | None = "auto",
) -> RecommendationModel | RecommendationEnsemble:
    """Load a published recommendation checkpoint (single model or ensemble)."""
    path = Path(checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"recommendation checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != RECOMMENDATION_FORMAT:
        raise ValueError(
            "not an NLSExplorer recommendation checkpoint: expected format "
            f"{RECOMMENDATION_FORMAT!r}"
        )
    if int(payload.get("format_version", 0)) > RECOMMENDATION_FORMAT_VERSION:
        raise ValueError(
            "unsupported NLSExplorer recommendation checkpoint version: "
            f"{payload.get('format_version')}"
        )
    version = int(payload.get("format_version", 0))
    target = resolve_device(device) if device is not None else resolve_device("auto")
    if version >= 2 and isinstance(payload.get("models"), list):
        models: list[RecommendationModel] = []
        weights: list[float] = []
        for entry in payload["models"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("state_dict"), dict):
                raise ValueError("recommendation ensemble entry is missing state_dict")
            model = RecommendationModel(
                variant=str(entry.get("variant", DEFAULT_VARIANT)),
                hidden_dim=int(entry.get("hidden_dim", DEFAULT_HIDDEN_DIM)),
            )
            model.load_state_dict(entry["state_dict"])
            models.append(model)
            weights.append(float(entry.get("weight", 1.0)))
        ensemble = RecommendationEnsemble(models, weights)
        ensemble.default_threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
        return ensemble.eval().to(target)
    variant = str(payload.get("variant", DEFAULT_VARIANT))
    hidden_dim = int(payload.get("hidden_dim", DEFAULT_HIDDEN_DIM))
    model = RecommendationModel(variant=variant, hidden_dim=hidden_dim)
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("recommendation checkpoint has no state_dict")
    model.load_state_dict(state_dict)
    model.default_threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
    model = model.eval().to(target)
    return model


def save_recommendation_checkpoint(
    model: RecommendationModel | RecommendationEnsemble,
    path: str | Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    attention_fraction: float = DEFAULT_ATTENTION_FRACTION,
    merge_gap: int = DEFAULT_MERGE_GAP,
    min_region_length: int = DEFAULT_MIN_REGION_LENGTH,
) -> None:
    """Write the standard checkpoint payload used by :func:`load_recommendation_model`."""
    if isinstance(model, RecommendationEnsemble):
        payload = {
            "format": RECOMMENDATION_FORMAT,
            "format_version": 2,
            "models": [
                {
                    "variant": submodel.variant,
                    "hidden_dim": submodel.hidden_dim,
                    "weight": float(weight),
                    "state_dict": submodel.state_dict(),
                }
                for submodel, weight in zip(model.models, model.weights, strict=True)
            ],
            "threshold": float(threshold),
            "attention_fraction": float(attention_fraction),
            "merge_gap": int(merge_gap),
            "min_region_length": int(min_region_length),
        }
    else:
        payload = {
            "format": RECOMMENDATION_FORMAT,
            "format_version": RECOMMENDATION_FORMAT_VERSION,
            "variant": model.variant,
            "hidden_dim": model.hidden_dim,
            "threshold": float(threshold),
            "attention_fraction": float(attention_fraction),
            "merge_gap": int(merge_gap),
            "min_region_length": int(min_region_length),
            "state_dict": model.state_dict(),
        }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
