"""Helpers that derive the project's versioned-artifact identifiers from their defining inputs.

Each id is a short content hash of exactly the inputs that determine the artifact's meaning,
per systemplan.txt section 38 ("important implementation decisions that must not be made
silently"): changing any of these inputs must change the id.
"""
from __future__ import annotations

from typing import Any, Mapping

from src.common.hashing import short_hash


def feature_version(footprint_config: Mapping[str, Any], rolling_config: Mapping[str, Any],
                     scalar_config: Mapping[str, Any], code_version: str) -> str:
    return short_hash({
        "footprint": footprint_config,
        "rolling": rolling_config,
        "scalars": scalar_config,
        "code_version": code_version,
    })


def label_version(labels_config: Mapping[str, Any], costs_config: Mapping[str, Any], code_version: str) -> str:
    return short_hash({
        "labels": labels_config,
        "costs": costs_config,
        "code_version": code_version,
    })


def dataset_version(feature_version_id: str, label_version_id: str, splits_config: Mapping[str, Any],
                     dataset_config: Mapping[str, Any]) -> str:
    return short_hash({
        "feature_version": feature_version_id,
        "label_version": label_version_id,
        "splits": splits_config,
        "dataset": dataset_config,
    })


def experiment_id(dataset_version_id: str, model_config: Mapping[str, Any],
                   training_config: Mapping[str, Any], seed: int) -> str:
    return short_hash({
        "dataset_version": dataset_version_id,
        "model": model_config,
        "training": training_config,
        "seed": seed,
    })


def study_generation_id(experiment_id_: str, calibration_config: Mapping[str, Any],
                         policy_config: Mapping[str, Any], holdout_range: Mapping[str, Any],
                         code_commit: str) -> str:
    return short_hash({
        "experiment_id": experiment_id_,
        "calibration": calibration_config,
        "policy": policy_config,
        "holdout_range": holdout_range,
        "code_commit": code_commit,
    })
