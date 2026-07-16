"""CNNGRUTrainer (systemplan.txt component 14; Milestone 6, sections 19-21).

Trains the full CNN-GRU model (src.models.cnn_gru.CNNGRUModel) on one fold's assembled
sequence dataset, per systemplan.txt's staged-promotion plan (milestone plan, Milestone 6):

    Stage 1 Smoke        - 1 seed, reduced epochs
    Stage 2 Screening    - 3 seeds, full epoch budget
    Stage 3 Confirmation - 5 seeds, full epoch budget

("1-2 folds" for smoke and "all development folds"/"shortlisted configs" for the later stages
are orchestration-level choices - which fold_artifact_id/feature_artifact_id/model_config the
caller submits - not something this trainer decides internally.) Stage 4 "Frozen candidate"
(full pre-test fit + calibration tail, single seed) reuses this exact same function unchanged -
the caller just submits Milestone 8's final-fold/final-fold-feature artifact ids instead of a
regular dev fold's, with stage="frozen_candidate" (src.final_test.final_fold).

Per FR-D: early stopping, LR scheduling, and temperature calibration are all fit strictly on
inner_calibration; outer_evaluation is scored exactly once per trained model, after
calibration, and never used to pick anything.

Per 20.4/20.5: every stage always trains BOTH an unweighted-loss run (mandatory ablation) and,
if training_config.use_class_weights, a class-weighted run - each independently swept across
the stage's seed count and reported as median/best/worst/std, never only the best seed.
"""
from __future__ import annotations

import datetime as dt
import json
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.git_info import git_commit
from src.common.hashing import file_sha256, short_hash
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, REPORTS_ROOT
from src.labels.purged_folds import FOLD_DEFINITION_FILENAME, SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER
from src.labels.purged_folds import fold_artifact_dir as _fold_artifact_dir
from src.features.build import FEATURE_TRANSFORM_FILENAME
from src.features.build import artifact_dir as _feature_artifact_dir
from src.models.calibration import apply_temperature, fit_temperature
from src.models.class_weights import compute_class_weights
from src.models.cnn_gru import CNNGRUModel
from src.models.dataset import (
    ASSEMBLED_SEGMENTS,
    AssembledSequenceDataset,
    IncompatibleAssemblyError,
    assemble_sequence_dataset,
)
from src.models.metrics import aggregate_metrics_across_seeds, compute_classification_metrics
from src.models.training_loop import derived_seed, predict_logits, select_device, train_classifier

STAGE_SEED_COUNTS = {"smoke": 1, "screening": 3, "confirmation": 5, "frozen_candidate": 1}
STAGE_MAX_EPOCHS_OVERRIDE = {"smoke": 5}
VALID_STAGES = tuple(STAGE_SEED_COUNTS)

CNN_GRU_REPORT_FILENAME = "cnn_gru_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

UNWEIGHTED = "unweighted"
WEIGHTED = "weighted"


class InvalidStageError(RuntimeError):
    """training_config['stage'] (or an explicit stage override) is not a supported value."""


class InsufficientSeedsError(RuntimeError):
    """systemplan.txt 20.5 requires at least N seeds for the requested stage
    (screening >= 3, confirmation >= 5) - training_config['seeds'] has fewer than that, so
    silently truncating to whatever is configured would under-report the seed sweep."""


class InsufficientTrainingDataError(RuntimeError):
    """A required segment has zero assembled sequences for the requested sequence_length."""


class CNNGRUArtifactValidationError(RuntimeError):
    """The staged CNN-GRU bundle failed reload/consistency validation - never published."""


@dataclass
class SeedRunReport:
    seed: int
    derived_seed: int
    loss_variant: str  # "weighted" | "unweighted"
    best_epoch: int
    training_history: list[dict]
    temperature: float
    inner_calibration_metrics_raw: dict
    inner_calibration_metrics_calibrated: dict
    outer_evaluation_metrics_raw: dict
    outer_evaluation_metrics_calibrated: dict
    reproducibility_record: dict
    model_checksum: str
    checkpoint_filename: str


@dataclass
class CNNGRUBuildResult:
    symbol: str
    fold_id: int
    artifact_id: str
    fold_artifact_id: str
    feature_artifact_id: str
    stage: str
    sequence_length: int
    seed_runs: dict[str, list[SeedRunReport]] = field(default_factory=dict)  # variant -> runs
    aggregates: dict[str, dict] = field(default_factory=dict)  # variant -> aggregate metrics
    reused_existing: bool = False


def cnn_gru_artifact_dir(reports_root: Path, symbol: str, artifact_id: str) -> Path:
    return reports_root / "cnn_gru" / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_cnn_gru_artifact_id(fold_artifact_id: str, feature_artifact_id: str,
                                 class_order: list[str], sequence_length: int,
                                 model_config: dict, training_config: dict, stage: str,
                                 code_version: str, *,
                                 reject_sequences_with_invalid_candles: bool = True) -> str:
    """Milestone 6 review, blocking fix 2: every sequence-assembly policy that can change the
    actual assembled dataset must be part of identity - reject_sequences_with_invalid_candles
    changes which sequences are included/excluded (src.models.dataset.assemble_sequence_dataset),
    so two runs that differ only in that flag must never collide on the same artifact_id."""
    return short_hash({
        "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id,
        "class_order": class_order,
        "sequence_length": sequence_length,
        "reject_sequences_with_invalid_candles": reject_sequences_with_invalid_candles,
        "model_config": model_config,
        "training_config": training_config,
        "stage": stage,
        "code_version": code_version,
    })


def estimate_cnn_gru_run(stage: str, sequence_length: int, model_config: dict,
                          training_config: dict) -> dict:
    """Pure, no-I/O estimate for the web app's launch form (milestone plan: "estimated job
    count/GPU runs/storage shown before submission", FR-C). Parameter-count-based checkpoint
    size is approximate (float32 state_dict, no optimizer state persisted)."""
    if stage not in VALID_STAGES:
        raise InvalidStageError(f"stage must be one of {VALID_STAGES}, got {stage!r}")
    seed_count = STAGE_SEED_COUNTS[stage]
    variant_count = 2 if training_config.get("use_class_weights", True) else 1
    max_epochs = STAGE_MAX_EPOCHS_OVERRIDE.get(stage, training_config["maximum_epochs"])

    cnn = model_config["cnn"]
    param_count = (
        model_config["profile_channels"] * cnn["conv1_out"] * cnn["conv1_kernel"]
        + cnn["conv1_out"] * cnn["conv2_out"] * cnn["conv2_kernel"]
        + cnn["conv2_out"] * cnn["conv3_out"] * cnn["conv3_kernel"]
        + cnn["conv3_out"] * cnn["adaptive_pool_width"] * cnn["embedding_size"]
        + 16 * model_config["scalar_encoder"]["output_size"]
        + (cnn["embedding_size"] + model_config["scalar_encoder"]["output_size"]) * 3
          * model_config["gru"]["hidden_size"]  # rough GRU gate parameter count
        + model_config["head"]["hidden_size"] * (144 + model_config["head"]["output_classes"])
    )
    estimated_checkpoint_bytes = int(param_count * 4)  # float32

    return {
        "stage": stage,
        "seed_count": seed_count,
        "variant_count": variant_count,
        "total_training_runs": seed_count * variant_count,
        "max_epochs": max_epochs,
        "sequence_length": sequence_length,
        "estimated_checkpoint_bytes_per_run": estimated_checkpoint_bytes,
        "estimated_total_checkpoint_bytes": estimated_checkpoint_bytes * seed_count * variant_count,
        "gpu_available": torch.cuda.is_available(),
    }


def _build_reproducibility_record(
    *, seed: int, derived: int, best_epoch: int, started_at: str, finished_at: str,
    model_checksum: str, fold_artifact_id: str, feature_artifact_id: str,
    label_artifact_id: str, label_config_hash: str, feature_version: str,
    input_hashes: dict, config_revision_id: str | None, device: torch.device,
    mixed_precision_requested: bool, mixed_precision_used: bool,
) -> dict:
    """systemplan.txt 20.6."""
    return {
        "git_commit": git_commit(),
        "config_revision_id": config_revision_id,
        "feature_version": feature_version,
        "feature_artifact_id": feature_artifact_id,
        "label_artifact_id": label_artifact_id,
        "label_config_hash": label_config_hash,
        "fold_artifact_id": fold_artifact_id,
        "raw_data_and_archive_hashes": input_hashes,
        "random_seed": seed,
        "derived_seed": derived,
        "device": str(device),
        # Requested vs. actually-used mixed precision are tracked separately (Milestone 6
        # review): autocast+GradScaler only ever engage on CUDA - on CPU, requesting mixed
        # precision is an explicit documented no-op, never a silent pretend-implementation.
        "mixed_precision_requested": mixed_precision_requested,
        "mixed_precision_used": mixed_precision_used,
        "framework": "torch",
        "framework_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hardware_identifier": f"{platform.node()} ({platform.platform()})",
        "training_started_at": started_at,
        "training_finished_at": finished_at,
        "best_epoch": best_epoch,
        "model_checksum": model_checksum,
    }


def _train_one_seed(
    assembled: AssembledSequenceDataset, model_config: dict, training_config: dict,
    seed: int, variant: str, class_weights: np.ndarray | None, max_epochs: int,
    checkpoint_dir: Path, *, config_revision_id: str | None, label_artifact_id: str,
    label_config_hash: str, feature_version: str, input_hashes: dict,
) -> SeedRunReport:
    fit = assembled.segments[SEGMENT_FIT]
    inner = assembled.segments[SEGMENT_INNER]
    outer = assembled.segments[SEGMENT_OUTER]
    n_classes = len(assembled.class_order)

    device = select_device()
    derived = derived_seed(seed, f"cnn_gru_{variant}")
    torch.manual_seed(derived)
    model = CNNGRUModel(
        profile_channels=model_config["profile_channels"], cnn_config=model_config["cnn"],
        num_scalars=len(assembled.scalar_feature_names),
        scalar_encoder_output_size=model_config["scalar_encoder"]["output_size"],
        gru_config=model_config["gru"], head_config=model_config["head"],
        latest_token_skip_connection=model_config["latest_token_skip_connection"],
    )

    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    model, history, best_epoch, mixed_precision_used = train_classifier(
        model, fit.scalar_scaled, fit.footprint, fit.label,
        inner.scalar_scaled, inner.footprint, inner.label,
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        maximum_epochs=max_epochs,
        early_stopping_patience=training_config["early_stopping_patience"],
        lr_reduce_factor=training_config["lr_reduce_factor"],
        lr_reduce_patience=training_config["lr_reduce_patience"],
        gradient_clip_norm=training_config["gradient_clip_norm"],
        effective_batch_size=training_config["effective_batch_size"],
        seed=derived, class_weights=class_weights, device=device,
        mixed_precision=training_config.get("mixed_precision", False),
    )
    finished_at = dt.datetime.now(dt.timezone.utc).isoformat()

    # Batched GPU-ready inference (never one giant forward pass), always returning a plain
    # CPU numpy array via .detach().cpu().numpy() inside predict_logits - never a bare
    # .numpy() call on a possibly-CUDA tensor.
    inner_logits = predict_logits(model, inner.scalar_scaled, inner.footprint, device=device)
    inner_raw_proba = torch.softmax(torch.tensor(inner_logits), dim=1).numpy()
    inner_metrics_raw = compute_classification_metrics(inner.label, inner_raw_proba, assembled.class_order)

    # 21: temperature fit on inner_calibration logits ONLY - never fit-segment, never
    # outer_evaluation, never HOLDOUT (which this module never even loads).
    calibration = fit_temperature(inner_logits, inner.label, n_classes)
    inner_calibrated_proba = apply_temperature(inner_logits, calibration)
    inner_metrics_cal = compute_classification_metrics(inner.label, inner_calibrated_proba, assembled.class_order)

    # Milestone 8's "frozen_candidate" stage has no outer_evaluation stage at all (see
    # ASSEMBLED_SEGMENTS zero-check above) - compute_classification_metrics would raise on an
    # empty y_true/y_proba (sklearn's log_loss rejects zero-sample input), so outer metrics are
    # only ever computed when the segment is genuinely non-empty; otherwise a bare {"n": 0}
    # placeholder is stored (aggregate_metrics_across_seeds already treats a missing/non-finite
    # metric key as absent via .get(..., nan), so this aggregates to "no outer result" honestly).
    if outer.n > 0:
        outer_logits = predict_logits(model, outer.scalar_scaled, outer.footprint, device=device)
        outer_raw_proba = torch.softmax(torch.tensor(outer_logits), dim=1).numpy()
        outer_metrics_raw = compute_classification_metrics(
            outer.label, outer_raw_proba, assembled.class_order).to_dict()
        outer_calibrated_proba = apply_temperature(outer_logits, calibration)
        outer_metrics_cal = compute_classification_metrics(
            outer.label, outer_calibrated_proba, assembled.class_order).to_dict()
    else:
        outer_metrics_raw = {"n": 0}
        outer_metrics_cal = {"n": 0}

    checkpoint_filename = f"model_seed_{seed}_{variant}.pt"
    torch.save(model.state_dict(), checkpoint_dir / checkpoint_filename)
    model_checksum = file_sha256(str(checkpoint_dir / checkpoint_filename))

    repro = _build_reproducibility_record(
        seed=seed, derived=derived, best_epoch=best_epoch, started_at=started_at,
        finished_at=finished_at, model_checksum=model_checksum,
        fold_artifact_id=assembled.fold_artifact_id, feature_artifact_id=assembled.feature_artifact_id,
        label_artifact_id=label_artifact_id, label_config_hash=label_config_hash,
        feature_version=feature_version, input_hashes=input_hashes,
        config_revision_id=config_revision_id, device=device,
        mixed_precision_requested=bool(training_config.get("mixed_precision", False)),
        mixed_precision_used=mixed_precision_used,
    )

    return SeedRunReport(
        seed=seed, derived_seed=derived, loss_variant=variant, best_epoch=best_epoch,
        training_history=history, temperature=calibration.temperature,
        inner_calibration_metrics_raw=inner_metrics_raw.to_dict(),
        inner_calibration_metrics_calibrated=inner_metrics_cal.to_dict(),
        outer_evaluation_metrics_raw=outer_metrics_raw,
        outer_evaluation_metrics_calibrated=outer_metrics_cal,
        reproducibility_record=repro, model_checksum=model_checksum,
        checkpoint_filename=checkpoint_filename,
    )


def run_cnn_gru_experiment(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str, class_order: list[str],
    sequence_length: int, model_config: dict, training_config: dict, stage: str, *,
    reject_sequences_with_invalid_candles: bool = True, config_revision_id: str | None = None,
    code_version: str = "v1", datasets_root: Path = DATASETS_ROOT, features_root: Path = FEATURES_ROOT,
    reports_root: Path = REPORTS_ROOT, run_id: str | None = None,
    fold_definition_filename: str = FOLD_DEFINITION_FILENAME,
) -> CNNGRUBuildResult:
    """`fold_definition_filename` lets Milestone 8's stage="frozen_candidate" point this at a
    final-fold artifact's FINAL_FOLD_DEFINITION_FILENAME (src.final_test.final_fold) instead of
    the default dev-fold FOLD_DEFINITION_FILENAME - the orchestration layer
    (webapp.backend.app.tasks.run_cnn_gru_task) decides which to pass based on `stage` alone, so
    the public job-submission API/schema never needs a new field."""
    if stage not in VALID_STAGES:
        raise InvalidStageError(f"stage must be one of {VALID_STAGES}, got {stage!r}")

    artifact_id = compute_cnn_gru_artifact_id(
        fold_artifact_id, feature_artifact_id, class_order, sequence_length, model_config,
        training_config, stage, code_version,
        reject_sequences_with_invalid_candles=reject_sequences_with_invalid_candles,
    )
    final_dir = cnn_gru_artifact_dir(reports_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        report = json.loads((final_dir / CNN_GRU_REPORT_FILENAME).read_text())
        seed_runs = {variant: [SeedRunReport(**r) for r in runs]
                     for variant, runs in report["seed_runs"].items()}
        return CNNGRUBuildResult(
            symbol=symbol, fold_id=report["fold_id"], artifact_id=artifact_id,
            fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id,
            stage=stage, sequence_length=sequence_length, seed_runs=seed_runs,
            aggregates=report["aggregates"], reused_existing=True,
        )

    assembled = assemble_sequence_dataset(
        symbol, fold_artifact_id, feature_artifact_id, class_order, sequence_length,
        reject_sequences_with_invalid_candles=reject_sequences_with_invalid_candles,
        datasets_root=datasets_root, features_root=features_root,
        fold_definition_filename=fold_definition_filename,
    )
    for seg in ASSEMBLED_SEGMENTS:
        # Milestone 8's "frozen_candidate" stage trains on a final-fold artifact that has no
        # outer_evaluation stage at all by design (src.final_test.final_fold) - its
        # segment_row_counts[SEGMENT_OUTER] is always 0, never an error for this stage alone.
        if seg == SEGMENT_OUTER and stage == "frozen_candidate":
            continue
        if assembled.segments[seg].n == 0:
            raise InsufficientTrainingDataError(
                f"segment '{seg}' has zero assembled sequences at sequence_length="
                f"{sequence_length} - cannot train or evaluate the CNN-GRU"
            )

    fold_dir = _fold_artifact_dir(datasets_root, symbol, fold_artifact_id)
    fold_definition = json.loads((fold_dir / fold_definition_filename).read_text())
    feature_dir = _feature_artifact_dir(features_root, symbol, feature_artifact_id)
    transform = json.loads((feature_dir / FEATURE_TRANSFORM_FILENAME).read_text())

    required_seed_count = STAGE_SEED_COUNTS[stage]
    configured_seeds = training_config["seeds"]
    if len(configured_seeds) < required_seed_count:
        raise InsufficientSeedsError(
            f"stage {stage!r} requires at least {required_seed_count} seeds (20.5), but "
            f"training_config['seeds'] only has {len(configured_seeds)}: {configured_seeds}"
        )
    seeds = configured_seeds[:required_seed_count]
    max_epochs = STAGE_MAX_EPOCHS_OVERRIDE.get(stage, training_config["maximum_epochs"])
    variants = [UNWEIGHTED] + ([WEIGHTED] if training_config.get("use_class_weights", True) else [])

    class_weights = None
    if WEIGHTED in variants:
        class_weights = compute_class_weights(assembled.segments[SEGMENT_FIT].label, len(class_order))

    symbol_dir = reports_root / "cnn_gru" / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)

    seed_runs: dict[str, list[SeedRunReport]] = {}
    for variant in variants:
        weights = class_weights if variant == WEIGHTED else None
        runs = []
        for seed in seeds:
            runs.append(_train_one_seed(
                assembled, model_config, training_config, seed, variant, weights, max_epochs,
                staging, config_revision_id=config_revision_id,
                label_artifact_id=fold_definition["label_artifact_id"],
                label_config_hash=fold_definition["label_config_hash"],
                feature_version=transform["feature_version"], input_hashes=transform["input_hashes"],
            ))
        seed_runs[variant] = runs

    aggregates = {
        variant: aggregate_metrics_across_seeds(
            [r.outer_evaluation_metrics_calibrated for r in runs])
        for variant, runs in seed_runs.items()
    }

    report_dict = {
        "symbol": symbol,
        "fold_id": assembled.fold_id,
        "artifact_id": artifact_id,
        "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id,
        "class_order": class_order,
        "sequence_length": sequence_length,
        "reject_sequences_with_invalid_candles": reject_sequences_with_invalid_candles,
        "stage": stage,
        "model_config": model_config,
        "training_config": training_config,
        "code_version": code_version,
        "segment_row_counts": {seg: assembled.segments[seg].n for seg in ASSEMBLED_SEGMENTS},
        "seed_runs": {variant: [asdict(r) for r in runs] for variant, runs in seed_runs.items()},
        "aggregates": aggregates,
    }
    (staging / CNN_GRU_REPORT_FILENAME).write_text(json.dumps(report_dict, indent=2, sort_keys=True))

    _validate_cnn_gru_staging(staging, artifact_id, variants, len(seeds))

    manifest_files = {CNN_GRU_REPORT_FILENAME: file_sha256(str(staging / CNN_GRU_REPORT_FILENAME))}
    for runs in seed_runs.values():
        for r in runs:
            manifest_files[r.checkpoint_filename] = file_sha256(str(staging / r.checkpoint_filename))
    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": manifest_files,
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return CNNGRUBuildResult(
        symbol=symbol, fold_id=assembled.fold_id, artifact_id=artifact_id,
        fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id,
        stage=stage, sequence_length=sequence_length, seed_runs=seed_runs,
        aggregates=aggregates, reused_existing=False,
    )


def _validate_cnn_gru_staging(staging: Path, artifact_id: str, variants: list[str],
                               expected_seed_count: int) -> None:
    try:
        report = json.loads((staging / CNN_GRU_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise CNNGRUArtifactValidationError(f"staged CNN-GRU report failed to reload: {exc}") from exc

    if report.get("artifact_id") != artifact_id:
        raise CNNGRUArtifactValidationError("cnn_gru_report.json artifact_id mismatch")
    seed_runs = report.get("seed_runs", {})
    if set(seed_runs.keys()) != set(variants):
        raise CNNGRUArtifactValidationError(
            f"expected loss variants {set(variants)}, found {set(seed_runs.keys())}"
        )
    outer_n = report.get("segment_row_counts", {}).get(SEGMENT_OUTER)
    for variant, runs in seed_runs.items():
        if len(runs) != expected_seed_count:
            raise CNNGRUArtifactValidationError(
                f"variant {variant!r}: expected {expected_seed_count} seed runs, found {len(runs)}"
            )
        for r in runs:
            if r["outer_evaluation_metrics_calibrated"]["n"] != outer_n:
                raise CNNGRUArtifactValidationError(
                    f"variant {variant!r} seed {r['seed']}: outer metrics row count mismatch"
                )
            checkpoint_path = staging / r["checkpoint_filename"]
            if not checkpoint_path.exists():
                raise CNNGRUArtifactValidationError(
                    f"missing checkpoint file {r['checkpoint_filename']!r}"
                )
            if file_sha256(str(checkpoint_path)) != r["model_checksum"]:
                raise CNNGRUArtifactValidationError(
                    f"checkpoint {r['checkpoint_filename']!r} hash does not match recorded model_checksum"
                )
    if not report.get("aggregates"):
        raise CNNGRUArtifactValidationError("missing aggregate median/best/worst/std metrics")


def list_cnn_gru_reports(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX, verify_bundle

    reports = []
    cnn_gru_root = reports_root / "cnn_gru"
    if not cnn_gru_root.exists():
        return reports
    for report_path in cnn_gru_root.rglob(CNN_GRU_REPORT_FILENAME):
        if STAGING_PREFIX in str(report_path):
            continue
        artifact_dir_path = report_path.parent
        artifact_id = artifact_dir_path.name.split("=", 1)[-1]
        if not verify_bundle(artifact_dir_path, artifact_id):
            continue
        reports.append(json.loads(report_path.read_text()))
    return reports
