import torch
import pytest

from src.models.cnn_gru import CNNGRUModel

CNN_CONFIG = {
    "conv1_out": 16, "conv1_kernel": 5, "conv1_stride": 1,
    "conv2_out": 32, "conv2_kernel": 3, "conv2_stride": 2,
    "conv3_out": 64, "conv3_kernel": 3, "conv3_stride": 2,
    "adaptive_pool_width": 8, "embedding_size": 64,
    "activation": "GELU", "normalization": "GroupNorm",
}
GRU_CONFIG = {"hidden_size": 64, "layers": 1, "bidirectional": False}
HEAD_CONFIG = {"hidden_size": 64, "dropout": 0.10, "output_classes": 3}


def _model(**overrides):
    gru_config = {**GRU_CONFIG, **overrides.pop("gru_config", {})}
    return CNNGRUModel(profile_channels=2, cnn_config=CNN_CONFIG, num_scalars=16,
                       scalar_encoder_output_size=16, gru_config=gru_config,
                       head_config=HEAD_CONFIG, **overrides)


def test_output_shape_matches_spec():
    model = _model()
    scalars = torch.randn(4, 32, 16)
    footprint = torch.randn(4, 32, 2, 65)
    logits = model(scalars, footprint)
    assert logits.shape == (4, 3)


def test_no_softmax_applied_inside_model():
    # 19.8: logits, not probabilities - values should be able to fall outside [0, 1] and rows
    # should not sum to 1.
    model = _model()
    model.eval()
    scalars = torch.randn(8, 16, 16)
    footprint = torch.randn(8, 16, 2, 65)
    with torch.no_grad():
        logits = model(scalars, footprint)
    row_sums = logits.sum(dim=1)
    assert not torch.allclose(row_sums, torch.ones(8), atol=1e-3)


def test_candle_token_size_is_80():
    model = _model()
    assert model.candle_token_size == 64 + 16  # footprint embedding + scalar embedding


def test_bidirectional_gru_rejected():
    # 19.6 explicitly requires bidirectional=false - a bidirectional GRU would look at future
    # candles inside the sequence, which is a causality violation for a streaming model.
    with pytest.raises(ValueError):
        _model(gru_config={"bidirectional": True})


def test_latest_token_skip_connection_changes_output_dimension_path():
    with_skip = CNNGRUModel(profile_channels=2, cnn_config=CNN_CONFIG, num_scalars=16,
                            scalar_encoder_output_size=16, gru_config=GRU_CONFIG,
                            head_config=HEAD_CONFIG, latest_token_skip_connection=True)
    without_skip = CNNGRUModel(profile_channels=2, cnn_config=CNN_CONFIG, num_scalars=16,
                               scalar_encoder_output_size=16, gru_config=GRU_CONFIG,
                               head_config=HEAD_CONFIG, latest_token_skip_connection=False)
    assert with_skip.head.input_norm.normalized_shape == (144,)
    assert without_skip.head.input_norm.normalized_shape == (64,)


def test_varying_sequence_length_supported():
    model = _model()
    for t in (8, 16, 32, 64):
        scalars = torch.randn(2, t, 16)
        footprint = torch.randn(2, t, 2, 65)
        logits = model(scalars, footprint)
        assert logits.shape == (2, 3)


def test_different_batches_are_independent():
    # A GRU processed with batch_first should not leak information across the batch dimension.
    model = _model()
    model.eval()
    scalars = torch.randn(3, 8, 16)
    footprint = torch.randn(3, 8, 2, 65)
    with torch.no_grad():
        full_batch = model(scalars, footprint)
        single = model(scalars[1:2], footprint[1:2])
    assert torch.allclose(full_batch[1], single[0], atol=1e-5)
