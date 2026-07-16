"""Reload a specific trained CNN-GRU checkpoint for downstream inference (Milestone 7's
BacktestRunner; Milestone 8's frozen final test will need the identical capability - one
implementation of "load a trained model back off disk", not a second one invented later).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from src.common.artifacts import verify_bundle
from src.common.paths import REPORTS_ROOT
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.models.cnn_gru import CNNGRUModel
from src.models.cnn_gru_trainer import CNN_GRU_REPORT_FILENAME, cnn_gru_artifact_dir


class CheckpointNotFoundError(RuntimeError):
    """The requested CNN-GRU artifact/variant/seed does not exist or fails hash verification."""


@dataclass
class LoadedCheckpoint:
    model: CNNGRUModel
    report: dict
    run: dict  # the specific seed/variant's entry from report["seed_runs"][variant]


def peek_cnn_gru_report(symbol: str, cnn_gru_artifact_id: str, *,
                         reports_root: Path = REPORTS_ROOT) -> dict:
    """Cheap JSON-only read (no model construction, no torch.load) - used when a caller needs
    the report's metadata (e.g. fold_artifact_id, to resolve identity-relevant lookups like
    funding coverage) before deciding whether the heavier full checkpoint load is even needed."""
    final_dir = cnn_gru_artifact_dir(reports_root, symbol, cnn_gru_artifact_id)
    if not verify_bundle(final_dir, cnn_gru_artifact_id):
        raise CheckpointNotFoundError(
            f"CNN-GRU artifact {cnn_gru_artifact_id} at {final_dir} is missing or fails hash "
            "verification - rebuild it before backtesting against it"
        )
    return json.loads((final_dir / CNN_GRU_REPORT_FILENAME).read_text())


def load_cnn_gru_checkpoint(
    symbol: str, cnn_gru_artifact_id: str, variant: str, seed: int, *,
    reports_root: Path = REPORTS_ROOT,
) -> LoadedCheckpoint:
    final_dir = cnn_gru_artifact_dir(reports_root, symbol, cnn_gru_artifact_id)
    report = peek_cnn_gru_report(symbol, cnn_gru_artifact_id, reports_root=reports_root)
    runs = report.get("seed_runs", {}).get(variant)
    if not runs:
        raise CheckpointNotFoundError(
            f"loss variant {variant!r} not present in artifact {cnn_gru_artifact_id} "
            f"(available: {list(report.get('seed_runs', {}).keys())})"
        )
    run = next((r for r in runs if r["seed"] == seed), None)
    if run is None:
        raise CheckpointNotFoundError(
            f"seed {seed} not present for variant {variant!r} in artifact {cnn_gru_artifact_id} "
            f"(available seeds: {[r['seed'] for r in runs]})"
        )

    model_config = report["model_config"]
    model = CNNGRUModel(
        profile_channels=model_config["profile_channels"], cnn_config=model_config["cnn"],
        num_scalars=len(SCALAR_FEATURE_NAMES),
        scalar_encoder_output_size=model_config["scalar_encoder"]["output_size"],
        gru_config=model_config["gru"], head_config=model_config["head"],
        latest_token_skip_connection=model_config["latest_token_skip_connection"],
    )
    state_dict = torch.load(final_dir / run["checkpoint_filename"], map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    return LoadedCheckpoint(model=model, report=report, run=run)
