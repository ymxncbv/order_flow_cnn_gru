"""CNNGRUTrainer's model (systemplan.txt component 14; Milestone 6, section 19).

Reuses the exact FootprintCNNEncoder/ScalarEncoder/ClassifierHead blocks from
src.models.blocks (already exercised by Milestone 5's one-candle CNN baseline, 22.5) and adds
the temporal GRU + latest-candle skip connection (19.6-19.7) on top - "same CNN encoder, add a
GRU" is the literal relationship between 22.5 and 22.6.

No softmax inside this model (19.8): it returns raw logits. Apply softmax only where
probabilities are required (calibration, metrics, reporting) - src.models.calibration and
src.models.metrics do this explicitly, never this module.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.blocks import ClassifierHead, FootprintCNNEncoder, ScalarEncoder


class CNNGRUModel(nn.Module):
    """Input: profiles [B, T, C, K], scalars [B, T, num_scalars]. Output: logits [B, 3]."""

    def __init__(self, profile_channels: int, cnn_config: dict, num_scalars: int,
                 scalar_encoder_output_size: int, gru_config: dict, head_config: dict,
                 latest_token_skip_connection: bool = True):
        super().__init__()
        self.cnn = FootprintCNNEncoder(profile_channels, cnn_config)
        self.scalar_encoder = ScalarEncoder(num_scalars, scalar_encoder_output_size)
        self.candle_token_size = self.cnn.output_size + self.scalar_encoder.output_size

        if gru_config["bidirectional"]:
            raise ValueError(
                "systemplan.txt 19.6 specifies bidirectional=false - a bidirectional GRU would "
                "look at future candles, violating causality for a live/streaming model"
            )
        self.gru = nn.GRU(
            input_size=self.candle_token_size, hidden_size=gru_config["hidden_size"],
            num_layers=gru_config["layers"], bidirectional=False, batch_first=True,
        )
        self.latest_token_skip_connection = latest_token_skip_connection
        final_size = gru_config["hidden_size"] + (self.candle_token_size if latest_token_skip_connection else 0)
        self.head = ClassifierHead(final_size, head_config["hidden_size"], head_config["dropout"],
                                    head_config["output_classes"])

    def forward(self, scalars: torch.Tensor, footprint: torch.Tensor) -> torch.Tensor:
        """scalars: [B, T, num_scalars], footprint: [B, T, C, K] -> logits [B, 3]."""
        b, t = footprint.shape[0], footprint.shape[1]
        # 19.2: reshape [B, T, C, K] -> [B*T, C, K] through the shared per-candle CNN, then
        # back to [B, T, embedding] - one encoder call per candle, batched across time.
        footprint_flat = footprint.reshape(b * t, footprint.shape[2], footprint.shape[3])
        footprint_emb = self.cnn(footprint_flat).reshape(b, t, self.cnn.output_size)

        scalar_flat = scalars.reshape(b * t, scalars.shape[2])
        scalar_emb = self.scalar_encoder(scalar_flat).reshape(b, t, self.scalar_encoder.output_size)

        candle_tokens = torch.cat([footprint_emb, scalar_emb], dim=2)  # [B, T, 80]

        gru_output, _ = self.gru(candle_tokens)
        gru_context = gru_output[:, -1, :]  # [B, hidden_size]

        if self.latest_token_skip_connection:
            latest_token = candle_tokens[:, -1, :]  # [B, 80]
            final_representation = torch.cat([gru_context, latest_token], dim=1)  # [B, 144]
        else:
            final_representation = gru_context

        return self.head(final_representation)
