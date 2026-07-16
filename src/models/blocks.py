"""Shared neural building blocks (systemplan.txt section 19 architecture pieces), used by both
the Milestone 5 one-candle CNN baseline (22.5, "CNN encoder, No GRU") and Milestone 6's full
CNN-GRU (22.6, same CNN encoder + a GRU on top) - one implementation of the footprint encoder,
not two that could silently drift apart.
"""
from __future__ import annotations

import torch
from torch import nn


class FootprintCNNEncoder(nn.Module):
    """Encodes one candle's [2, K] signed volume-profile footprint (K price bins, 2 channels:
    normalized total quote volume + normalized delta quote volume) into an embedding vector.
    Config keys match config/base.yaml's model.cnn section exactly."""

    def __init__(self, profile_channels: int, cnn_config: dict):
        super().__init__()
        c1, c2, c3 = cnn_config["conv1_out"], cnn_config["conv2_out"], cnn_config["conv3_out"]
        act = self._activation(cnn_config["activation"])
        # systemplan.txt 19.2 (frozen architecture): layer 1 uses 4 GroupNorm groups, layers 2
        # and 3 use 8 - NOT a uniform group count. A Milestone 5 review fix incorrectly
        # generalized this to "prefer 4 groups everywhere"; caught while implementing
        # Milestone 6's CNN-GRU (which reuses this exact encoder) against the actual spec text.
        self.conv = nn.Sequential(
            nn.Conv1d(profile_channels, c1, kernel_size=cnn_config["conv1_kernel"],
                      stride=cnn_config["conv1_stride"], padding=cnn_config["conv1_kernel"] // 2),
            self._norm(cnn_config["normalization"], c1, intended_groups=4), act,
            nn.Conv1d(c1, c2, kernel_size=cnn_config["conv2_kernel"],
                      stride=cnn_config["conv2_stride"], padding=cnn_config["conv2_kernel"] // 2),
            self._norm(cnn_config["normalization"], c2, intended_groups=8), act,
            nn.Conv1d(c2, c3, kernel_size=cnn_config["conv3_kernel"],
                      stride=cnn_config["conv3_stride"], padding=cnn_config["conv3_kernel"] // 2),
            self._norm(cnn_config["normalization"], c3, intended_groups=8), act,
        )
        self.pool = nn.AdaptiveAvgPool1d(cnn_config["adaptive_pool_width"])
        # Approved architecture (Milestone 5 review): the projection is followed by its own
        # LayerNorm + GELU, not a bare Linear - the embedding handed to the scalar-fusion head
        # is normalized and nonlinear, exactly like every other block's output here.
        self.project = nn.Sequential(
            nn.Linear(c3 * cnn_config["adaptive_pool_width"], cnn_config["embedding_size"]),
            nn.LayerNorm(cnn_config["embedding_size"]),
            nn.GELU(),
        )
        self.output_size = cnn_config["embedding_size"]

    @staticmethod
    def _activation(name: str) -> nn.Module:
        return {"GELU": nn.GELU, "ReLU": nn.ReLU}[name]()

    @staticmethod
    def _norm(name: str, channels: int, intended_groups: int) -> nn.Module:
        if name == "GroupNorm":
            # intended_groups is the frozen per-layer spec value (19.2); only fall back to a
            # smaller divisor if a non-default channel config genuinely isn't divisible by it.
            if channels % intended_groups == 0:
                groups = intended_groups
            elif channels % 4 == 0:
                groups = 4
            elif channels % 2 == 0:
                groups = 2
            else:
                groups = 1
            return nn.GroupNorm(groups, channels)
        return nn.BatchNorm1d(channels)

    def forward(self, footprint: torch.Tensor) -> torch.Tensor:
        """footprint: [B, 2, K] -> [B, embedding_size]."""
        x = self.conv(footprint)
        x = self.pool(x)
        x = x.flatten(1)
        return self.project(x)


class ScalarEncoder(nn.Module):
    """Projects the 16 scaled scalar features into an embedding of scalar_encoder.output_size."""

    def __init__(self, num_scalars: int, output_size: int):
        super().__init__()
        # Approved architecture (Milestone 5 review): normalize the raw input features before
        # projecting - a candle's scalar vector arrives already-scaled (src.features.scaling)
        # but per-feature LayerNorm at the encoder boundary is still part of the spec block.
        self.input_norm = nn.LayerNorm(num_scalars)
        self.net = nn.Sequential(nn.Linear(num_scalars, output_size), nn.GELU())
        self.output_size = output_size

    def forward(self, scalars: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_norm(scalars))


class ClassifierHead(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float, output_classes: int):
        super().__init__()
        # Approved architecture (Milestone 5 review): LayerNorm on the concatenated embedding
        # before the first Linear - the CNN and scalar encoders each emit differently-scaled
        # embeddings, so the head normalizes their concatenation rather than assuming they're
        # already comparable.
        self.input_norm = nn.LayerNorm(input_size)
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, output_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_norm(x))
