"""BaselineTrainer (systemplan.txt component 13; Milestone 5, section 22.1-22.5).

Every neural model must be compared against the same folds and labels (22 preamble) - this
module is the single place that produces that comparison table. All reported metrics come
from AssembledDataset's outer_evaluation segment only (FR-D: outer-evaluation does no fitting
of any kind); the neural baselines' early stopping and LR schedule are fit on
inner_calibration, per FR-D, and never touch outer_evaluation before it is scored once.

Baselines (systemplan.txt 22.1-22.5):
  no_skill_majority_class      - always predicts the fit segment's single most frequent class
  no_skill_always_neutral      - always predicts NEUTRAL
  no_skill_train_frequency     - always predicts the fit segment's class-frequency vector
  scalar_linear                - multinomial logistic regression on scaled scalars only
  footprint_linear              - multinomial logistic regression on flattened footprint + scalars
  one_candle_mlp                - small feed-forward net on flattened footprint + scalars
  one_candle_cnn                 - CNN encoder (src.models.blocks) + scalar encoder, no GRU

Three classes do not imply a 33% accuracy baseline unless the classes are exactly balanced
(22.1) - no_skill_majority_class's accuracy is expected to equal the outer-evaluation
majority-class frequency, not 1/3.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import REPORTS_ROOT
from src.models.blocks import ClassifierHead, FootprintCNNEncoder, ScalarEncoder
from src.models.dataset import (
    ASSEMBLED_SEGMENTS,
    AssembledDataset,
    IncompatibleAssemblyError,
    assemble_single_candle_dataset,
)
from src.models.metrics import compute_classification_metrics
from src.models.training_loop import derived_seed as _derived_seed
from src.models.training_loop import predict_logits, select_device, train_classifier
from src.labels.purged_folds import SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER

EXPERIMENT_REPORT_FILENAME = "experiment_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

NO_SKILL_BASELINES = ("no_skill_majority_class", "no_skill_always_neutral", "no_skill_train_frequency")
LINEAR_BASELINES = ("scalar_linear", "footprint_linear")
NEURAL_BASELINES = ("one_candle_mlp", "one_candle_cnn")
ALL_BASELINES = NO_SKILL_BASELINES + LINEAR_BASELINES + NEURAL_BASELINES


class InsufficientBaselineDataError(RuntimeError):
    """A required segment (fit/inner_calibration/outer_evaluation) has zero assembled rows."""


class ExperimentArtifactValidationError(RuntimeError):
    """The staged experiment report failed reload/consistency validation - never published."""


@dataclass
class BaselineReport:
    name: str
    kind: str  # "no_skill" | "linear" | "neural"
    seed: int | None
    outer_evaluation_metrics: dict
    training_history: list[dict] | None = None
    fit_row_count: int = 0
    inner_row_count: int = 0
    outer_row_count: int = 0


@dataclass
class ExperimentBuildResult:
    symbol: str
    fold_id: int
    artifact_id: str
    fold_artifact_id: str
    feature_artifact_id: str
    baselines: list[BaselineReport]
    reused_existing: bool = False


def _require_nonempty(assembled: AssembledDataset) -> None:
    for seg in ASSEMBLED_SEGMENTS:
        if assembled.segments[seg].n == 0:
            raise InsufficientBaselineDataError(
                f"segment '{seg}' has zero assembled samples - cannot train or evaluate baselines"
            )


def _flatten(footprint: np.ndarray, scalar: np.ndarray) -> np.ndarray:
    return np.concatenate([footprint.reshape(len(footprint), -1), scalar], axis=1)


# ------------------------------- no-skill baselines (22.1) -------------------------------

def _run_no_skill_baselines(assembled: AssembledDataset) -> list[BaselineReport]:
    n_classes = len(assembled.class_order)
    fit = assembled.segments[SEGMENT_FIT]
    outer = assembled.segments[SEGMENT_OUTER]
    counts = np.bincount(fit.label.astype(int), minlength=n_classes)
    train_freq = counts / counts.sum()
    n_outer = outer.n

    reports = []

    majority = int(np.argmax(counts))
    proba = np.tile(np.eye(n_classes)[majority], (n_outer, 1))
    reports.append(BaselineReport(
        name="no_skill_majority_class", kind="no_skill", seed=None,
        outer_evaluation_metrics=compute_classification_metrics(
            outer.label, proba, assembled.class_order).to_dict(),
        fit_row_count=fit.n, inner_row_count=assembled.segments[SEGMENT_INNER].n, outer_row_count=n_outer,
    ))

    neutral_idx = assembled.class_order.index("NEUTRAL")
    proba = np.tile(np.eye(n_classes)[neutral_idx], (n_outer, 1))
    reports.append(BaselineReport(
        name="no_skill_always_neutral", kind="no_skill", seed=None,
        outer_evaluation_metrics=compute_classification_metrics(
            outer.label, proba, assembled.class_order).to_dict(),
        fit_row_count=fit.n, inner_row_count=assembled.segments[SEGMENT_INNER].n, outer_row_count=n_outer,
    ))

    proba = np.tile(train_freq, (n_outer, 1))
    reports.append(BaselineReport(
        name="no_skill_train_frequency", kind="no_skill", seed=None,
        outer_evaluation_metrics=compute_classification_metrics(
            outer.label, proba, assembled.class_order).to_dict(),
        fit_row_count=fit.n, inner_row_count=assembled.segments[SEGMENT_INNER].n, outer_row_count=n_outer,
    ))
    return reports


# ------------------------------- linear baselines (22.2/22.3) -----------------------------

def _run_linear_baseline(assembled: AssembledDataset, name: str, use_footprint: bool, seed: int) -> BaselineReport:
    fit = assembled.segments[SEGMENT_FIT]
    outer = assembled.segments[SEGMENT_OUTER]
    if use_footprint:
        x_fit = _flatten(fit.footprint, fit.scalar_scaled)
        x_outer = _flatten(outer.footprint, outer.scalar_scaled)
    else:
        x_fit, x_outer = fit.scalar_scaled, outer.scalar_scaled

    # sklearn >=1.5 always fits a genuine multinomial (softmax) model with the lbfgs solver
    # when there are >2 classes - the old multi_class="multinomial" kwarg was removed in 1.9.
    model = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed)
    model.fit(x_fit, fit.label.astype(int))
    # model.classes_ may omit a class absent from the fit segment - align columns to class_order.
    proba_raw = model.predict_proba(x_outer)
    proba = np.zeros((len(x_outer), len(assembled.class_order)))
    for col, cls in enumerate(model.classes_):
        proba[:, cls] = proba_raw[:, col]
    zero_cols = proba.sum(axis=0) == 0
    if zero_cols.any():
        proba[:, zero_cols] = 1e-9
        proba /= proba.sum(axis=1, keepdims=True)

    return BaselineReport(
        name=name, kind="linear", seed=seed,
        outer_evaluation_metrics=compute_classification_metrics(
            outer.label, proba, assembled.class_order).to_dict(),
        fit_row_count=fit.n, inner_row_count=assembled.segments[SEGMENT_INNER].n, outer_row_count=outer.n,
    )


# ------------------------------- neural baselines (22.4/22.5) -----------------------------

class OneCandleMLP(nn.Module):
    """22.4: flatten latest footprint, concatenate latest scalars, small feed-forward net."""

    def __init__(self, num_scalars: int, footprint_shape: tuple[int, int], hidden_size: int,
                 dropout: float, output_classes: int):
        super().__init__()
        flat_dim = num_scalars + footprint_shape[0] * footprint_shape[1]
        self.net = nn.Sequential(
            nn.Linear(flat_dim, hidden_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, output_classes),
        )

    def forward(self, scalar: torch.Tensor, footprint: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([scalar, footprint.flatten(1)], dim=1))


class OneCandleCNN(nn.Module):
    """22.5: latest footprint through a CNN encoder + latest scalars, no GRU."""

    def __init__(self, profile_channels: int, cnn_config: dict, num_scalars: int,
                 scalar_encoder_output_size: int, head_config: dict):
        super().__init__()
        self.cnn = FootprintCNNEncoder(profile_channels, cnn_config)
        self.scalar_encoder = ScalarEncoder(num_scalars, scalar_encoder_output_size)
        self.head = ClassifierHead(self.cnn.output_size + self.scalar_encoder.output_size,
                                    head_config["hidden_size"], head_config["dropout"],
                                    head_config["output_classes"])

    def forward(self, scalar: torch.Tensor, footprint: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self.cnn(footprint), self.scalar_encoder(scalar)], dim=1)
        return self.head(emb)


def _run_neural_baseline(assembled: AssembledDataset, name: str, model: nn.Module,
                          training_config: dict, seed: int) -> BaselineReport:
    fit = assembled.segments[SEGMENT_FIT]
    inner = assembled.segments[SEGMENT_INNER]
    outer = assembled.segments[SEGMENT_OUTER]
    device = select_device()

    model, history, _best_epoch, _mixed_precision_used = train_classifier(
        model, fit.scalar_scaled, fit.footprint, fit.label,
        inner.scalar_scaled, inner.footprint, inner.label,
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        maximum_epochs=training_config["maximum_epochs"],
        early_stopping_patience=training_config["early_stopping_patience"],
        lr_reduce_factor=training_config["lr_reduce_factor"],
        lr_reduce_patience=training_config["lr_reduce_patience"],
        gradient_clip_norm=training_config["gradient_clip_norm"],
        effective_batch_size=training_config["effective_batch_size"],
        seed=seed, device=device, mixed_precision=training_config.get("mixed_precision", False),
    )

    logits = predict_logits(model, outer.scalar_scaled, outer.footprint, device=device)
    proba = torch.softmax(torch.tensor(logits), dim=1).numpy()

    return BaselineReport(
        name=name, kind="neural", seed=seed,
        outer_evaluation_metrics=compute_classification_metrics(
            outer.label, proba, assembled.class_order).to_dict(),
        training_history=history,
        fit_row_count=fit.n, inner_row_count=inner.n, outer_row_count=outer.n,
    )


def run_baselines(assembled: AssembledDataset, model_config: dict, training_config: dict,
                   seed: int) -> list[BaselineReport]:
    """Runs every baseline in ALL_BASELINES and returns their reports, in a fixed order.
    outer_evaluation_metrics is the only reported comparison surface (22 preamble + FR-D) -
    training_history (neural baselines only) is a diagnostic record of the inner-calibration
    early-stopping process, never a second source of "reported" numbers."""
    _require_nonempty(assembled)
    reports = list(_run_no_skill_baselines(assembled))
    reports.append(_run_linear_baseline(assembled, "scalar_linear", use_footprint=False, seed=seed))
    reports.append(_run_linear_baseline(assembled, "footprint_linear", use_footprint=True, seed=seed))

    num_scalars = len(assembled.scalar_feature_names)

    # Seed BEFORE model construction (Milestone 5 review): nn.Module.__init__ draws from the
    # global RNG immediately to initialize weights, so seeding only inside the training loop
    # (after construction) left initialization uncontrolled. Each baseline gets its own
    # derived seed so they don't share initialization noise with each other.
    mlp_seed = _derived_seed(seed, "one_candle_mlp")
    torch.manual_seed(mlp_seed)
    mlp = OneCandleMLP(num_scalars, assembled.footprint_shape,
                        hidden_size=model_config["head"]["hidden_size"],
                        dropout=model_config["head"]["dropout"],
                        output_classes=model_config["head"]["output_classes"])
    reports.append(_run_neural_baseline(assembled, "one_candle_mlp", mlp, training_config, mlp_seed))

    cnn_seed = _derived_seed(seed, "one_candle_cnn")
    torch.manual_seed(cnn_seed)
    cnn = OneCandleCNN(model_config["profile_channels"], model_config["cnn"], num_scalars,
                       model_config["scalar_encoder"]["output_size"], model_config["head"])
    reports.append(_run_neural_baseline(assembled, "one_candle_cnn", cnn, training_config, cnn_seed))
    return reports


# ------------------------------- persistence (content-addressed) --------------------------

def experiment_artifact_dir(reports_root: Path, symbol: str, artifact_id: str) -> Path:
    return reports_root / "experiments" / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_experiment_artifact_id(fold_artifact_id: str, feature_artifact_id: str,
                                    class_order: list[str], model_config: dict,
                                    training_config: dict, seed: int, code_version: str) -> str:
    """Milestone 5 review, blocking fix 1: model_config and training_config must be part of
    identity - changing hidden sizes, dropout, learning rate, epochs, or batch size must never
    reuse a stale experiment built with different hyperparameters."""
    return short_hash({
        "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id,
        "class_order": class_order,
        "baselines": list(ALL_BASELINES),
        "model_config": model_config,
        "training_config": training_config,
        "seed": seed,
        "code_version": code_version,
    })


def build_baseline_experiment(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str, class_order: list[str],
    model_config: dict, training_config: dict, seed: int, *, code_version: str = "v1",
    reports_root: Path = REPORTS_ROOT, run_id: str | None = None,
) -> ExperimentBuildResult:
    artifact_id = compute_experiment_artifact_id(
        fold_artifact_id, feature_artifact_id, class_order, model_config, training_config,
        seed, code_version)
    final_dir = experiment_artifact_dir(reports_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        report = json.loads((final_dir / EXPERIMENT_REPORT_FILENAME).read_text())
        return ExperimentBuildResult(
            symbol=symbol, fold_id=report["fold_id"], artifact_id=artifact_id,
            fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id,
            baselines=[BaselineReport(**b) for b in report["baselines"]],
            reused_existing=True,
        )

    assembled = assemble_single_candle_dataset(symbol, fold_artifact_id, feature_artifact_id, class_order)
    baselines = run_baselines(assembled, model_config, training_config, seed)

    report_dict = {
        "symbol": symbol,
        "fold_id": assembled.fold_id,
        "artifact_id": artifact_id,
        "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id,
        "class_order": class_order,
        "model_config": model_config,
        "training_config": training_config,
        "seed": seed,
        "code_version": code_version,
        "segment_row_counts": {seg: assembled.segments[seg].n for seg in ASSEMBLED_SEGMENTS},
        "baselines": [asdict(b) for b in baselines],
    }

    symbol_dir = reports_root / "experiments" / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    (staging / EXPERIMENT_REPORT_FILENAME).write_text(json.dumps(report_dict, indent=2, sort_keys=True))

    # Reload + validate before publication (Milestone 5 review recommendation, matching the
    # standard already applied to feature/label/fold bundles): never publish a report that
    # doesn't reload cleanly or is missing a baseline the code claims to always produce.
    _validate_experiment_staging(staging, artifact_id, len(ALL_BASELINES))

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {EXPERIMENT_REPORT_FILENAME: file_sha256(str(staging / EXPERIMENT_REPORT_FILENAME))},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return ExperimentBuildResult(
        symbol=symbol, fold_id=assembled.fold_id, artifact_id=artifact_id,
        fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id,
        baselines=baselines, reused_existing=False,
    )


def _validate_experiment_staging(staging: Path, artifact_id: str, expected_baseline_count: int) -> None:
    """Reload the staged report and cross-check consistency before it may be published
    (Milestone 5 review recommendation, matching the standard already applied to
    feature/label/fold bundles). Any failure is fatal and leaves staging in place for
    diagnosis."""
    try:
        report = json.loads((staging / EXPERIMENT_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001 - any reload failure must block publication
        raise ExperimentArtifactValidationError(f"staged experiment report failed to reload: {exc}") from exc

    if report.get("artifact_id") != artifact_id:
        raise ExperimentArtifactValidationError("experiment_report.json artifact_id mismatch")
    if not report.get("model_config") or not report.get("training_config"):
        raise ExperimentArtifactValidationError(
            "experiment_report.json is missing model_config/training_config"
        )
    baselines = report.get("baselines", [])
    if len(baselines) != expected_baseline_count:
        raise ExperimentArtifactValidationError(
            f"expected {expected_baseline_count} baseline reports, found {len(baselines)}"
        )
    names = {b["name"] for b in baselines}
    if names != set(ALL_BASELINES):
        raise ExperimentArtifactValidationError(
            f"baseline name set mismatch: expected {set(ALL_BASELINES)}, got {names}"
        )
    outer_n = report.get("segment_row_counts", {}).get(SEGMENT_OUTER)
    for b in baselines:
        if b["outer_evaluation_metrics"].get("n") != outer_n:
            raise ExperimentArtifactValidationError(
                f"baseline {b['name']!r} outer_evaluation_metrics row count "
                f"({b['outer_evaluation_metrics'].get('n')}) != segment_row_counts.outer_evaluation ({outer_n})"
            )


def list_experiment_reports(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX, verify_bundle

    reports = []
    experiments_root = reports_root / "experiments"
    if not experiments_root.exists():
        return reports
    for report_path in experiments_root.rglob(EXPERIMENT_REPORT_FILENAME):
        if STAGING_PREFIX in str(report_path):
            continue  # unpublished (possibly failed-validation) staging bundles are not artifacts
        artifact_dir_path = report_path.parent
        artifact_id = artifact_dir_path.name.split("=", 1)[-1]
        if not verify_bundle(artifact_dir_path, artifact_id):
            continue  # published directory failed hash verification - do not surface it
        reports.append(json.loads(report_path.read_text()))
    return reports
