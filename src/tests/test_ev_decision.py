"""Milestone 9: FrozenModel.decide() glue - loads a frozen checkpoint/temperature/policy
verbatim and produces an EV decision, without ever refitting temperature or the EV policy
(that would defeat the entire point of freezing them at Milestone 8)."""
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.common.hashing import file_sha256
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.labels.build import LABEL_CONFIG_FILENAME, label_artifact_dir
from src.labels.triple_barrier import LabelConfig, compute_barrier_bps_from_sigma
from src.models.cnn_gru import CNNGRUModel
from src.models.cnn_gru_trainer import CNN_GRU_REPORT_FILENAME, cnn_gru_artifact_dir
from src.live import ev_decision as evd

CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]
MODEL_CONFIG = {
    "profile_channels": 2,
    "cnn": {
        "conv1_out": 4, "conv1_kernel": 5, "conv1_stride": 1,
        "conv2_out": 8, "conv2_kernel": 3, "conv2_stride": 2,
        "conv3_out": 8, "conv3_kernel": 3, "conv3_stride": 2,
        "adaptive_pool_width": 4, "embedding_size": 8,
        "activation": "GELU", "normalization": "GroupNorm",
    },
    "scalar_encoder": {"output_size": 8},
    "gru": {"hidden_size": 8, "layers": 1, "bidirectional": False},
    "latest_token_skip_connection": True,
    "head": {"hidden_size": 8, "dropout": 0.1, "output_classes": 3},
}
SEQUENCE_LENGTH = 6
K_BINS = 9

LABEL_CONFIG = LabelConfig(
    horizon_candles=4, barrier_multiplier=2.0, edge_buffer_bps=1.0, entry_latency_ms=100,
    candle_close_grace_ms=50, maximum_entry_delay_ms=5000, round_trip_cost_bps=2.0,
    label_volatility_half_life=20, interval_ms=300_000,
)


def _write_fake_cnn_gru_artifact(reports_root, symbol, artifact_id, variant, seed):
    model = CNNGRUModel(
        profile_channels=MODEL_CONFIG["profile_channels"], cnn_config=MODEL_CONFIG["cnn"],
        num_scalars=len(SCALAR_FEATURE_NAMES),
        scalar_encoder_output_size=MODEL_CONFIG["scalar_encoder"]["output_size"],
        gru_config=MODEL_CONFIG["gru"], head_config=MODEL_CONFIG["head"],
        latest_token_skip_connection=MODEL_CONFIG["latest_token_skip_connection"],
    )
    final_dir = cnn_gru_artifact_dir(reports_root, symbol, artifact_id)
    final_dir.mkdir(parents=True)
    checkpoint_filename = f"model_seed_{seed}_{variant}.pt"
    torch.save(model.state_dict(), final_dir / checkpoint_filename)

    report = {
        "symbol": symbol, "artifact_id": artifact_id, "model_config": MODEL_CONFIG,
        "seed_runs": {variant: [{"seed": seed, "checkpoint_filename": checkpoint_filename,
                                  "temperature": 1.7}]},
    }
    (final_dir / CNN_GRU_REPORT_FILENAME).write_text(json.dumps(report))
    return final_dir


def _write_fake_label_artifact(labels_root, symbol, label_artifact_id):
    label_dir = label_artifact_dir(labels_root, symbol, label_artifact_id)
    label_dir.mkdir(parents=True)
    (label_dir / LABEL_CONFIG_FILENAME).write_text(
        json.dumps({"label_config": asdict(LABEL_CONFIG)}))
    return label_dir


def test_decide_returns_consistent_barrier_and_valid_direction(tmp_path, monkeypatch):
    reports_root = tmp_path / "reports"
    labels_root = tmp_path / "labels"
    symbol = "TEST"
    cnn_gru_artifact_id = "fakecnn"
    label_artifact_id = "fakelabel"
    variant, seed = "unweighted", 11

    _write_fake_cnn_gru_artifact(reports_root, symbol, cnn_gru_artifact_id, variant, seed)
    _write_fake_label_artifact(labels_root, symbol, label_artifact_id)
    monkeypatch.setattr(evd, "load_cnn_gru_checkpoint", evd.load_cnn_gru_checkpoint)
    monkeypatch.setattr("src.models.inference.verify_bundle", lambda path, artifact_id: True)

    frozen_decisions = {
        "class_order": CLASS_ORDER, "cnn_gru_artifact_id": cnn_gru_artifact_id,
        "variant": variant, "seed": seed, "temperature": 1.7,
        "neutral_long_return_bps": 3.0, "neutral_short_return_bps": -3.0, "n_neutral_samples": 42,
        "round_trip_cost_bps": 4.0, "minimum_ev_bps": 1.0,
        "cost_values": {"fee_entry_bps": 1.0, "fee_exit_bps": 1.0, "half_spread_entry_bps": 0.5,
                        "half_spread_exit_bps": 0.5, "market_impact_entry_bps": 0.2,
                        "market_impact_exit_bps": 0.2, "funding_allowance_bps": 0.0},
        "label_artifact_id": label_artifact_id,
    }

    model = evd.FrozenModel(symbol, frozen_decisions, reports_root=reports_root,
                            labels_root=labels_root)

    rng = np.random.default_rng(0)
    scalar_window = rng.normal(size=(SEQUENCE_LENGTH, len(SCALAR_FEATURE_NAMES))).astype(np.float32)
    footprint_window = rng.random(size=(SEQUENCE_LENGTH, 2, K_BINS)).astype(np.float32)
    sigma_label = 0.0015

    decision = model.decide(scalar_window, footprint_window, sigma_label)

    assert decision.direction in ("long", "short", "none")
    assert np.isfinite(decision.ev_long_bps) and np.isfinite(decision.ev_short_bps)
    assert 0.0 <= decision.p_up <= 1.0
    assert 0.0 <= decision.p_down <= 1.0
    assert 0.0 <= decision.p_neutral <= 1.0
    assert decision.p_up + decision.p_down + decision.p_neutral == pytest.approx(1.0, abs=1e-5)
    assert decision.barrier_bps == pytest.approx(
        compute_barrier_bps_from_sigma(sigma_label, LABEL_CONFIG))

    # Never refit temperature/policy live - the frozen values must be used verbatim.
    assert model.temperature.temperature == 1.7
    assert model.minimum_ev_bps == 1.0
