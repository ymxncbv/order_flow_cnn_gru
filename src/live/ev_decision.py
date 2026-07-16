"""Milestone 9's frozen inference + EV decision glue (systemplan.txt section 25, FR-D/FR-E).

Every model/calibration/policy artifact here is loaded VERBATIM from the frozen
study-generation record (frozen_decisions) - never refit, never re-derived: the same
load_cnn_gru_checkpoint / apply_temperature / compute_ev_bps / decide_directions building
blocks Milestone 7's backtester and Milestone 8's frozen final-test runner already use, just
called once per new decision candle instead of over a whole batch.

Barrier distances (U_t = L_t = barrier_bps, section 25.2) are computed directly from the
decision candle's own sigma_label via triple_barrier.compute_barrier_bps_from_sigma - the same
formula label-building itself uses - since at decision time (before latency/entry search) the
real entry price is not yet known, but the barrier is symmetric in log-price space around
whatever that entry price turns out to be, so its bps distance is knowable immediately.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.backtest.policy import NeutralReturnEstimates, compute_ev_bps, decide_directions
from src.common.paths import LABELS_ROOT, REPORTS_ROOT
from src.labels.build import LABEL_CONFIG_FILENAME, label_artifact_dir
from src.labels.triple_barrier import LabelConfig, compute_barrier_bps_from_sigma
from src.models.calibration import TemperatureCalibration, apply_temperature
from src.models.inference import LoadedCheckpoint, load_cnn_gru_checkpoint
from src.models.training_loop import predict_logits, select_device


@dataclass(frozen=True)
class Decision:
    direction: str          # "long", "short", or "none" (src.backtest.policy.DIRECTION_NONE)
    ev_long_bps: float
    ev_short_bps: float
    p_up: float
    p_down: float
    p_neutral: float
    barrier_bps: float


def load_frozen_label_config(symbol: str, label_artifact_id: str,
                              labels_root: Path = LABELS_ROOT) -> LabelConfig:
    config_path = label_artifact_dir(labels_root, symbol, label_artifact_id) / LABEL_CONFIG_FILENAME
    raw = json.loads(config_path.read_text())["label_config"]
    return LabelConfig(**raw)


class FrozenModel:
    """Loads and holds every frozen decision artifact needed for live inference - constructed
    once per collector run (or per recovery), never refit."""

    def __init__(self, symbol: str, frozen_decisions: dict, *,
                 reports_root: Path = REPORTS_ROOT, labels_root: Path = LABELS_ROOT):
        self.symbol = symbol
        self.frozen_decisions = frozen_decisions
        self.class_order = list(frozen_decisions["class_order"])
        self.idx_up = self.class_order.index("UP")
        self.idx_down = self.class_order.index("DOWN")
        self.idx_neutral = self.class_order.index("NEUTRAL")

        loaded: LoadedCheckpoint = load_cnn_gru_checkpoint(
            symbol, frozen_decisions["cnn_gru_artifact_id"], frozen_decisions["variant"],
            frozen_decisions["seed"], reports_root=reports_root,
        )
        self.model = loaded.model
        self.device = select_device()
        self.temperature = TemperatureCalibration(temperature=frozen_decisions["temperature"])
        self.neutral = NeutralReturnEstimates(
            neutral_long_return_bps=frozen_decisions["neutral_long_return_bps"],
            neutral_short_return_bps=frozen_decisions["neutral_short_return_bps"],
            n_neutral_samples=frozen_decisions["n_neutral_samples"],
        )
        self.round_trip_cost_bps = frozen_decisions["round_trip_cost_bps"]
        self.minimum_ev_bps = frozen_decisions["minimum_ev_bps"]
        self.cost_values = frozen_decisions["cost_values"]
        self.label_config = load_frozen_label_config(
            symbol, frozen_decisions["label_artifact_id"], labels_root=labels_root)

    def decide(self, scalar_scaled_window: np.ndarray, footprint_window: np.ndarray,
               sigma_label: float) -> Decision:
        """scalar_scaled_window: [T, 16] float32; footprint_window: [T, 2, K] float32 - the
        exact model-input shapes assemble_sequence_dataset produces, batch size 1."""
        x_scalar = scalar_scaled_window[None, ...]
        x_footprint = footprint_window[None, ...]
        logits = predict_logits(self.model, x_scalar, x_footprint, device=self.device)
        proba = apply_temperature(logits, self.temperature)[0]

        barrier_bps = compute_barrier_bps_from_sigma(sigma_label, self.label_config)
        ev_long, ev_short = compute_ev_bps(
            np.array([proba[self.idx_up]]), np.array([proba[self.idx_down]]),
            np.array([proba[self.idx_neutral]]), np.array([barrier_bps]), np.array([barrier_bps]),
            self.neutral, self.round_trip_cost_bps,
        )
        direction = decide_directions(ev_long, ev_short, self.minimum_ev_bps)[0]
        return Decision(
            direction=direction, ev_long_bps=float(ev_long[0]), ev_short_bps=float(ev_short[0]),
            p_up=float(proba[self.idx_up]), p_down=float(proba[self.idx_down]),
            p_neutral=float(proba[self.idx_neutral]), barrier_bps=barrier_bps,
        )
