"""Milestone 5 review, blocking fix 3: the shared CNN/scalar/head blocks must match the
approved architecture exactly, since Milestone 6's CNN-GRU reuses FootprintCNNEncoder as-is."""
import torch
from torch import nn

from src.models.blocks import ClassifierHead, FootprintCNNEncoder, ScalarEncoder

CNN_CONFIG = {
    "conv1_out": 16, "conv1_kernel": 5, "conv1_stride": 1,
    "conv2_out": 32, "conv2_kernel": 3, "conv2_stride": 2,
    "conv3_out": 64, "conv3_kernel": 3, "conv3_stride": 2,
    "adaptive_pool_width": 8, "embedding_size": 64,
    "activation": "GELU", "normalization": "GroupNorm",
}


def test_projection_head_ends_with_layernorm_then_gelu():
    encoder = FootprintCNNEncoder(profile_channels=2, cnn_config=CNN_CONFIG)
    modules = list(encoder.project)
    assert isinstance(modules[0], nn.Linear)
    assert isinstance(modules[1], nn.LayerNorm)
    assert isinstance(modules[2], nn.GELU)


def test_first_conv_groupnorm_uses_four_groups():
    encoder = FootprintCNNEncoder(profile_channels=2, cnn_config=CNN_CONFIG)
    # conv block layout: Conv1d, GroupNorm, GELU, Conv1d, GroupNorm, GELU, Conv1d, GroupNorm, GELU
    first_norm = encoder.conv[1]
    assert isinstance(first_norm, nn.GroupNorm)
    assert first_norm.num_groups == 4
    assert first_norm.num_channels == 16


def test_groupnorm_layer_counts_match_frozen_per_layer_spec():
    # systemplan.txt 19.2: layer 1 = 4 groups, layers 2 and 3 = 8 groups - NOT uniform. Caught
    # during Milestone 6 (CNN-GRU reuses this exact encoder) against the actual spec text; a
    # prior fix had incorrectly generalized "prefer 4 groups" to every layer.
    encoder = FootprintCNNEncoder(profile_channels=2, cnn_config=CNN_CONFIG)
    group_norms = [m for m in encoder.conv if isinstance(m, nn.GroupNorm)]
    assert len(group_norms) == 3
    assert [gn.num_groups for gn in group_norms] == [4, 8, 8]


def test_scalar_encoder_has_input_layernorm():
    encoder = ScalarEncoder(num_scalars=16, output_size=16)
    assert isinstance(encoder.input_norm, nn.LayerNorm)
    assert encoder.input_norm.normalized_shape == (16,)
    x = torch.randn(4, 16)
    out = encoder(x)
    assert out.shape == (4, 16)


def test_classifier_head_has_input_layernorm():
    head = ClassifierHead(input_size=32, hidden_size=16, dropout=0.1, output_classes=3)
    assert isinstance(head.input_norm, nn.LayerNorm)
    assert head.input_norm.normalized_shape == (32,)
    x = torch.randn(4, 32)
    out = head(x)
    assert out.shape == (4, 3)


def test_groupnorm_falls_back_when_not_divisible_by_four():
    cfg = {**CNN_CONFIG, "conv1_out": 6}  # not divisible by 4, but by 2
    encoder = FootprintCNNEncoder(profile_channels=2, cnn_config=cfg)
    first_norm = encoder.conv[1]
    assert first_norm.num_groups == 2
