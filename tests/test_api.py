from __future__ import annotations

import pytest

from nlsexplorer.api import NLSExplorer
from nlsexplorer.predictor import Prediction


class _DummyPredictor:
    def predict(
        self,
        sequences,
        *,
        identifiers=None,
        batch_size=1,
        attention_fraction=0.10,
    ):
        if identifiers is None:
            identifiers = [f"sequence_{index + 1}" for index in range(len(sequences))]
        return [
            Prediction(
                identifier=str(identifier),
                sequence=sequence,
                nuclear_probability=0.5,
                attention=(0.5, 0.5),
                predicted_regions=(),
                recommended_regions=(),
            )
            for identifier, sequence in zip(identifiers, sequences, strict=True)
        ]


def test_nlsexplorer_accepts_single_sequence():
    explorer = NLSExplorer(_DummyPredictor())
    predictions = explorer.predict("MSSAKRRKK")
    assert len(predictions) == 1
    assert predictions[0].sequence == "MSSAKRRKK"


def test_from_pretrained_requires_local_files_without_download(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        NLSExplorer.from_pretrained(download=False)
