import pytest
import torch

from nlsexplorer.model import NLSExplorerModel
from nlsexplorer.predictor import NLSExplorerPredictor
from nlsexplorer.recommendation import (
    RecommendationEnsemble,
    RecommendationModel,
    RecommendedSegment,
    load_recommendation_model,
    save_recommendation_checkpoint,
)


def _lightning(hidden_dim: int = 8) -> RecommendationModel:
    torch.manual_seed(3)
    return RecommendationModel("lightning", hidden_dim=hidden_dim).eval()


def test_lightning_scores_short_segments():
    model = _lightning()
    embedding = torch.randn(12, 8)
    segments = [(0, 3), (4, 11), (2, 2)]
    probabilities = model.predict_proba(embedding, segments)
    assert len(probabilities) == len(segments)
    assert all(0.0 <= value <= 1.0 for value in probabilities)


def test_accuracy_variant_has_initial_mamba():
    lightning = RecommendationModel("lightning", hidden_dim=8)
    accuracy = RecommendationModel("accuracy", hidden_dim=8)
    assert any(key.startswith("mamb1.") for key in accuracy.state_dict())
    assert not any(key.startswith("mamb1.") for key in lightning.state_dict())


def test_state_dict_uses_published_names():
    model = RecommendationModel("lightning", hidden_dim=8)
    keys = set(model.state_dict())
    assert "lstm.weight_ih_l0" in keys
    assert "att_fu.atten_Matrix.weight" in keys
    assert "cls.weight" in keys
    assert any(key.startswith("mamb.layers.") for key in keys)


def test_checkpoint_round_trip(tmp_path):
    model = _lightning()
    path = tmp_path / "recommendation.pt"
    save_recommendation_checkpoint(model, path, threshold=0.65)
    loaded = load_recommendation_model(path, device="cpu")
    assert loaded.variant == "lightning"
    assert loaded.hidden_dim == 8
    embedding = torch.randn(12, 8)
    assert loaded.predict_proba(embedding, [(0, 5)]) == model.predict_proba(embedding, [(0, 5)])


def test_checkpoint_rejects_other_formats(tmp_path):
    path = tmp_path / "other.pt"
    torch.save({"weight": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="not an NLSExplorer recommendation checkpoint"):
        load_recommendation_model(path, device="cpu")


def test_recommended_segment_one_based_coordinates():
    segment = RecommendedSegment(start=2, end=10, probability=0.9)
    assert segment.to_dict() == {"start": 3, "end": 10, "probability": 0.9}
    assert segment.to_dict(one_based=False) == {
        "start": 2,
        "end": 9,
        "probability": 0.9,
    }


class FakeEmbedder:
    def embed(self, sequences, *, batch_size=1):
        return list(sequences), [torch.randn(len(sequence), 8) for sequence in sequences]


def test_predictor_with_recommendation_model():
    torch.manual_seed(1)
    a2ka = NLSExplorerModel(hidden_dim=8, attention_config=(2,)).eval()
    recommendation = _lightning()
    predictor = NLSExplorerPredictor(
        a2ka,
        FakeEmbedder(),
        device="cpu",
        recommendation_model=recommendation,
        recommendation_threshold=0.0,
    )

    results = predictor.predict(["MSSAKRRKK", "AAAA"], identifiers=["p1", "p2"])
    assert all(result.recommended_regions for result in results)
    for result in results:
        for region in result.recommended_regions:
            assert 0 <= region.start < region.end <= len(result.sequence)
            assert 0.0 <= region.probability <= 1.0
        payload = result.to_dict()
        assert "recommended_regions" in payload
    # probabilities are sorted descending
    probabilities = [region.probability for region in results[0].recommended_regions]
    assert probabilities == sorted(probabilities, reverse=True)


def test_ensemble_weighted_probability_average():
    torch.manual_seed(11)
    first = RecommendationModel("lightning", hidden_dim=8).eval()
    torch.manual_seed(12)
    second = RecommendationModel("lightning", hidden_dim=8).eval()
    ensemble = RecommendationEnsemble([first, second], [1.0, 3.0]).eval()
    embedding = torch.randn(12, 8)
    segments = [(0, 5), (2, 9)]
    expected = [
        0.25 * a + 0.75 * b
        for a, b in zip(
            first.predict_proba(embedding, segments),
            second.predict_proba(embedding, segments),
            strict=True,
        )
    ]
    actual = ensemble.predict_proba(embedding, segments)
    assert all(abs(a - b) < 1e-6 for a, b in zip(actual, expected, strict=True))


def test_ensemble_checkpoint_round_trip(tmp_path):
    torch.manual_seed(11)
    first = RecommendationModel("lightning", hidden_dim=8).eval()
    torch.manual_seed(12)
    second = RecommendationModel("accuracy", hidden_dim=8).eval()
    ensemble = RecommendationEnsemble([first, second], [1.0, 2.0]).eval()
    path = tmp_path / "recommendation_ensemble.pt"
    save_recommendation_checkpoint(ensemble, path, threshold=0.96)
    loaded = load_recommendation_model(path, device="cpu")
    assert isinstance(loaded, RecommendationEnsemble)
    assert len(loaded.models) == 2
    assert [model.variant for model in loaded.models] == ["lightning", "accuracy"]
    assert loaded.weights == [1.0 / 3.0, 2.0 / 3.0]
    embedding = torch.randn(12, 8)
    actual = loaded.predict_proba(embedding, [(0, 5)])
    expected = ensemble.predict_proba(embedding, [(0, 5)])
    assert all(abs(a - b) < 1e-6 for a, b in zip(actual, expected, strict=True))


def test_checkpoint_exposes_default_threshold(tmp_path):
    model = _lightning()
    path = tmp_path / "threshold.pt"
    save_recommendation_checkpoint(model, path, threshold=0.96)
    loaded = load_recommendation_model(path, device="cpu")
    assert loaded.default_threshold == 0.96
