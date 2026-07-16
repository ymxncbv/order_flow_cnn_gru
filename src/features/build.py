"""Top-level orchestration for Milestone 3, analogous to src/candles/build.py's role for
Milestone 2: build_fold_features() is the single entry point used by both the orchestration
web app's job task and any CLI/test caller.

Ties together, for one fold: load the fold's candle range -> calibrate R on the fit window
only -> stream footprints across the whole fold scope (fit+inner-calib+outer-eval) using that
R -> compute scalar features over the same scope -> fit the robust scaler on the fit window
only -> persist footprints.npy + scalars.parquet + feature_transform.json.

Artifact identity and publication (Milestone 3 review, blocking fix):

  - Artifacts are addressed by a content-derived artifact_id =
    hash(feature configs + fold window + input candle/Bronze hashes + code_version).
    feature_version alone (configs + code only) is NOT sufficient as a path key: two runs with
    identical feature configs but different fold windows or different underlying data (e.g. a
    reduced test config vs. a production config that only differ in splits) would collide at
    the same location and silently overwrite each other.

  - The whole bundle (footprints.npy + scalars.parquet + feature_transform.json +
    artifact_manifest.json with per-file sha256 hashes) is written to a hidden staging
    directory, validated by reloading every file, and only then published with a single
    atomic directory rename. A crash at any earlier point leaves no partial artifact at the
    final path - either the complete validated bundle exists, or nothing does.

  - Because artifact_id is content-addressed, republishing the same inputs is a no-op: if the
    final directory already exists, the build short-circuits and returns the existing bundle.

The enriched-trade cache (ephemeral, per Milestone 2) is regenerated on demand for any month
in scope that doesn't already have one - this module never assumes it has been pre-built.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.candles.build import (
    candle_partition_dir,
    enriched_partition_dir,
    list_candle_reports,
    rebuild_enriched_cache,
)
from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.common.hashing import file_sha256, short_hash
from src.common.paths import BRONZE_ROOT, CANDLES_ROOT, FEATURES_ROOT, SILVER_ROOT
from src.features.calibration import GridCalibration, calibrate_grid_range
from src.features.footprint import FootprintResult, build_footprints_from_batches
from src.features.scalars import ScalarFeatureConfig, build_scalar_features
from src.features.scaling import ScalarScalerParams, apply_scalar_scaler, fit_scalar_scaler, scaler_params_to_dict
from src.features.window_planner import FinalFoldWindow, FoldWindow

FEATURE_TRANSFORM_FILENAME = "feature_transform.json"
FOOTPRINTS_FILENAME = "footprints.npy"
SCALARS_FILENAME = "scalars.parquet"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
_STAGING_PREFIX = ".staging-"


class MissingMonthDataError(RuntimeError):
    """A month within the fold's scope has no built candle table - Milestone 2 must run for
    every month in scope before Milestone 3 can build features for a fold covering it."""


class FeatureArtifactValidationError(RuntimeError):
    """The staged artifact bundle failed reload/consistency validation - it is never
    published; the staging directory is retained for diagnosis."""


@dataclass
class FeatureBuildResult:
    fold_id: int
    artifact_id: str
    feature_version: str
    calibration: GridCalibration
    scaler: ScalarScalerParams
    footprint_path: str
    scalars_path: str
    transform_path: str
    candle_count: int
    footprint_invariants_ok: bool
    reused_existing: bool = False


def available_candle_range(symbol: str, candles_root: Path = CANDLES_ROOT) -> tuple[int, int]:
    """Earliest/latest ms boundaries of the built candle tables for a symbol (used to feed
    ChronologicalWindowPlanner - it never touches trade/label data itself)."""
    import datetime as dt

    reports = [r for r in list_candle_reports(candles_root) if r["symbol"] == symbol]
    if not reports:
        raise MissingMonthDataError(f"no candle tables built yet for symbol {symbol}")
    months = sorted((r["year"], r["month"]) for r in reports)
    earliest_year, earliest_month = months[0]
    latest_year, latest_month = months[-1]
    earliest_ms = int(dt.datetime(earliest_year, earliest_month, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    next_year = latest_year + (latest_month == 12)
    next_month = (latest_month % 12) + 1
    latest_ms = int(dt.datetime(next_year, next_month, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    return earliest_ms, latest_ms


def _months_in_range(start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    import datetime as dt
    months = []
    d = dt.datetime.fromtimestamp(start_ms / 1000, tz=dt.timezone.utc).replace(day=1)
    end_d = dt.datetime.fromtimestamp(end_ms / 1000, tz=dt.timezone.utc)
    while d < end_d:
        months.append((d.year, d.month))
        d = dt.datetime(d.year + (d.month == 12), (d.month % 12) + 1, 1, tzinfo=dt.timezone.utc)
    return months


def load_candles_for_range(symbol: str, start_ms: int, end_ms: int,
                            candles_root: Path = CANDLES_ROOT,
                            interval_ms: int = DEFAULT_INTERVAL_MS) -> pa.Table:
    tables = []
    for year, month in _months_in_range(start_ms, end_ms):
        path = candle_partition_dir(candles_root, symbol, year, month, interval_ms) / "candles.parquet"
        if not path.exists():
            raise MissingMonthDataError(
                f"no candle table for {symbol} {year:04d}-{month:02d} at {path} - "
                "run Milestone 2's build_month_candles for every month in this fold's scope first"
            )
        tables.append(pq.read_table(str(path)))
    if not tables:
        raise MissingMonthDataError(f"fold range [{start_ms}, {end_ms}) covers zero calendar months")
    combined = pa.concat_tables(tables).combine_chunks()
    return combined.sort_by([("candle_start_ms", "ascending")])


def iter_enriched_batches_for_range(
    symbol: str, start_ms: int, end_ms: int,
    *, bronze_root: Path = BRONZE_ROOT, candles_root: Path = CANDLES_ROOT,
    silver_root: Path = SILVER_ROOT, batch_size: int = 2_000_000,
):
    for year, month in _months_in_range(start_ms, end_ms):
        cache_path = enriched_partition_dir(silver_root, symbol, year, month) / "part-000.parquet"
        if not cache_path.exists():
            rebuild_enriched_cache(symbol, year, month, bronze_root=bronze_root,
                                    candles_root=candles_root, silver_root=silver_root,
                                    batch_size=batch_size)
        for record_batch in pq.ParquetFile(str(cache_path)).iter_batches(batch_size=batch_size):
            yield record_batch


def collect_input_hashes(symbol: str, start_ms: int, end_ms: int,
                          candles_root: Path = CANDLES_ROOT) -> dict[str, dict]:
    """Per-month content hashes of everything the feature build actually consumes: the candle
    table file (sha256 of its bytes) and the Bronze partition it was derived from (the
    bronze_artifact_sha256 recorded by Milestone 1's immutable ingestion manifest). Any change
    to either - a re-ingested archive version, a rebuilt candle table - changes the
    artifact_id and therefore the artifact location, instead of silently overwriting."""
    from src.ingestion.manifest import list_manifests

    bronze_by_month = {(r.year, r.month): r.bronze_artifact_sha256
                       for r in list_manifests() if r.symbol == symbol}
    hashes: dict[str, dict] = {}
    for year, month in _months_in_range(start_ms, end_ms):
        candle_path = candle_partition_dir(candles_root, symbol, year, month) / "candles.parquet"
        if not candle_path.exists():
            raise MissingMonthDataError(
                f"no candle table for {symbol} {year:04d}-{month:02d} at {candle_path}"
            )
        hashes[f"{year:04d}-{month:02d}"] = {
            "candles_sha256": file_sha256(str(candle_path)),
            "bronze_sha256": bronze_by_month.get((year, month)),
        }
    return hashes


def compute_artifact_id(footprint_config: dict, rolling_config: dict, scalar_config: dict,
                         code_version: str, fold: FoldWindow,
                         input_hashes: dict[str, dict]) -> str:
    """Content-addressed identity of one fold's feature bundle. Includes everything that
    determines the artifact's contents; changing ANY of these yields a new artifact_id and a
    new directory, never an overwrite of an existing artifact."""
    return short_hash({
        "footprint": footprint_config,
        "rolling": rolling_config,
        "scalars": scalar_config,
        "code_version": code_version,
        "fold_window": asdict(fold),
        "inputs": input_hashes,
    })


def artifact_dir(features_root: Path, symbol: str, artifact_id: str) -> Path:
    return features_root / f"symbol={symbol}" / f"artifact={artifact_id}"


def _validate_staging(staging: Path) -> None:
    """Reload every file in the staged bundle and cross-check consistency before it may be
    published. Any failure is fatal and leaves the staging directory in place for diagnosis."""
    try:
        footprints = np.load(staging / FOOTPRINTS_FILENAME)
        scalars = pq.read_table(str(staging / SCALARS_FILENAME))
        transform = json.loads((staging / FEATURE_TRANSFORM_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001 - any reload failure must block publication
        raise FeatureArtifactValidationError(f"staged artifact failed to reload: {exc}") from exc

    if footprints.ndim != 3 or footprints.shape[1] != 2:
        raise FeatureArtifactValidationError(
            f"footprints shape {footprints.shape} is not [N, 2, K]"
        )
    if footprints.shape[0] != scalars.num_rows:
        raise FeatureArtifactValidationError(
            f"footprints rows ({footprints.shape[0]}) != scalars rows ({scalars.num_rows})"
        )
    if not transform.get("artifact_id"):
        raise FeatureArtifactValidationError("feature_transform.json is missing artifact_id")


def _publish_atomically(staging: Path, final_dir: Path) -> None:
    """Delegates to the shared implementation in src.common.artifacts (kept as a local name
    so existing imports/tests keep working)."""
    from src.common.artifacts import publish_atomically

    publish_atomically(staging, final_dir)


def _result_from_existing(final_dir: Path) -> FeatureBuildResult:
    transform = json.loads((final_dir / FEATURE_TRANSFORM_FILENAME).read_text())
    scaler_d = transform["scaler"]
    return FeatureBuildResult(
        fold_id=transform["fold_id"],
        artifact_id=transform["artifact_id"],
        feature_version=transform["feature_version"],
        calibration=GridCalibration(**transform["grid_calibration"]),
        scaler=ScalarScalerParams(
            center=scaler_d["center"], scale=scaler_d["scale"], iqr=scaler_d["iqr"],
            clip_min=scaler_d["clip_min"], clip_max=scaler_d["clip_max"],
            scale_floor=scaler_d["scale_floor"], fit_start_ms=scaler_d["fit_start_ms"],
            fit_end_ms=scaler_d["fit_end_ms"], feature_names=tuple(scaler_d["feature_names"]),
        ),
        footprint_path=str(final_dir / FOOTPRINTS_FILENAME),
        scalars_path=str(final_dir / SCALARS_FILENAME),
        transform_path=str(final_dir / FEATURE_TRANSFORM_FILENAME),
        candle_count=transform["candle_count"],
        footprint_invariants_ok=True,
        reused_existing=True,
    )


def build_fold_features(
    symbol: str,
    fold: FoldWindow,
    footprint_config: dict,
    rolling_config: dict,
    scalar_config: dict,
    code_version: str,
    *,
    bronze_root: Path = BRONZE_ROOT,
    candles_root: Path = CANDLES_ROOT,
    silver_root: Path = SILVER_ROOT,
    features_root: Path = FEATURES_ROOT,
    run_id: str | None = None,
    batch_size: int = 2_000_000,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> FeatureBuildResult:
    def report_stage(stage: str, current: int = 0, total: int | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    from src.common.versioning import feature_version as compute_feature_version
    feature_version_id = compute_feature_version(footprint_config, rolling_config, scalar_config, code_version)

    report_stage("hashing_inputs")
    input_hashes = collect_input_hashes(symbol, fold.fit_start_ms, fold.outer_evaluation_end_ms,
                                         candles_root)
    artifact_id = compute_artifact_id(footprint_config, rolling_config, scalar_config,
                                       code_version, fold, input_hashes)
    final_dir = artifact_dir(features_root, symbol, artifact_id)
    from src.common.artifacts import ensure_valid_bundle_or_quarantine
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        # Content-addressed AND hash-verified: reuse rather than recompute. An existing but
        # corrupt bundle is quarantined and rebuilt (existence is not validation).
        report_stage("done", 1, 1)
        return _result_from_existing(final_dir)

    report_stage("loading_candles")
    candles_table = load_candles_for_range(symbol, fold.fit_start_ms, fold.outer_evaluation_end_ms,
                                            candles_root)

    report_stage("calibrating_grid_range")
    calibration = calibrate_grid_range(
        candles_table, fold.fit_start_ms, fold.fit_end_ms,
        range_quantile=footprint_config["range_quantile"],
        range_rounding_bps=footprint_config["range_rounding_bps"],
        number_of_bins=footprint_config["number_of_bins"],
    )

    report_stage("building_footprints", 0, candles_table.num_rows)
    enriched_batches = iter_enriched_batches_for_range(
        symbol, fold.fit_start_ms, fold.outer_evaluation_end_ms,
        bronze_root=bronze_root, candles_root=candles_root, silver_root=silver_root,
        batch_size=batch_size,
    )
    footprint_result = build_footprints_from_batches(
        enriched_batches, candles_table, calibration,
        interval_ms=DEFAULT_INTERVAL_MS, epsilon=footprint_config["epsilon"],
    )

    report_stage("building_scalar_features")
    scalar_cfg = ScalarFeatureConfig(
        volume_half_life=rolling_config["volume_half_life"],
        record_count_half_life=rolling_config["record_count_half_life"],
        volatility_short_half_life=rolling_config["volatility_short_half_life"],
        volatility_long_half_life=rolling_config["volatility_long_half_life"],
        sigma_floor=rolling_config["sigma_floor"],
        minimum_warmup_candles=rolling_config["minimum_warmup_candles"],
    )
    scalar_table = build_scalar_features(
        candles_table, footprint_result.lower_overflow_fraction,
        footprint_result.upper_overflow_fraction, scalar_cfg,
    )

    report_stage("fitting_scaler")
    scaler = fit_scalar_scaler(
        scalar_table, scalar_config["features"], fold.fit_start_ms, fold.fit_end_ms,
        clip_min=scalar_config["clip_min"], clip_max=scalar_config["clip_max"],
    )
    scalar_table = apply_scalar_scaler(scalar_table, scaler)

    report_stage("staging")
    symbol_dir = features_root / f"symbol={symbol}"
    staging = symbol_dir / f"{_STAGING_PREFIX}{artifact_id}-{run_id or 'local'}"
    # A crashed earlier attempt may have left an orphaned staging dir for this same artifact;
    # its contents are unvalidated and content-addressing makes rebuilding it free, so clear it.
    for orphan in symbol_dir.glob(f"{_STAGING_PREFIX}{artifact_id}-*") if symbol_dir.exists() else []:
        shutil.rmtree(orphan, ignore_errors=True)
    staging.mkdir(parents=True)

    footprints_array = np.stack([footprint_result.volume_shape, footprint_result.delta_shape], axis=1)
    np.save(staging / FOOTPRINTS_FILENAME, footprints_array)
    pq.write_table(scalar_table, staging / SCALARS_FILENAME, compression="zstd")

    transform_dict = {
        "symbol": symbol,
        "fold_id": fold.fold_id,
        "artifact_id": artifact_id,
        "feature_version": feature_version_id,
        "code_version": code_version,
        "candle_count": candles_table.num_rows,
        "fold_window": asdict(fold),
        "input_hashes": input_hashes,
        "grid_calibration": asdict(calibration),
        "scaler": scaler_params_to_dict(scaler),
        "rolling_config": rolling_config,
        "footprint_config": footprint_config,
        "scalar_config": scalar_config,
    }
    (staging / FEATURE_TRANSFORM_FILENAME).write_text(
        json.dumps(transform_dict, indent=2, sort_keys=True, default=str)
    )

    report_stage("validating")
    _validate_staging(staging)  # raises + retains staging for diagnosis on any failure

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {
            name: file_sha256(str(staging / name))
            for name in (FOOTPRINTS_FILENAME, SCALARS_FILENAME, FEATURE_TRANSFORM_FILENAME)
        },
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True)
    )

    report_stage("publishing")
    _publish_atomically(staging, final_dir)

    report_stage("done", 1, 1)
    return FeatureBuildResult(
        fold_id=fold.fold_id,
        artifact_id=artifact_id,
        feature_version=feature_version_id,
        calibration=calibration,
        scaler=scaler,
        footprint_path=str(final_dir / FOOTPRINTS_FILENAME),
        scalars_path=str(final_dir / SCALARS_FILENAME),
        transform_path=str(final_dir / FEATURE_TRANSFORM_FILENAME),
        candle_count=candles_table.num_rows,
        footprint_invariants_ok=True,  # build_footprints_from_batches raises otherwise
    )


def compute_final_fold_feature_artifact_id(footprint_config: dict, rolling_config: dict,
                                            scalar_config: dict, code_version: str,
                                            final_fold: FinalFoldWindow, holdout_end_ms: int,
                                            input_hashes: dict[str, dict]) -> str:
    return short_hash({
        "footprint": footprint_config,
        "rolling": rolling_config,
        "scalars": scalar_config,
        "code_version": code_version,
        "fold_window": asdict(final_fold),
        "holdout_end_ms": holdout_end_ms,
        "inputs": input_hashes,
    })


def build_final_fold_features(
    symbol: str,
    final_fold: FinalFoldWindow,
    holdout_end_ms: int,
    footprint_config: dict,
    rolling_config: dict,
    scalar_config: dict,
    code_version: str,
    *,
    bronze_root: Path = BRONZE_ROOT,
    candles_root: Path = CANDLES_ROOT,
    silver_root: Path = SILVER_ROOT,
    features_root: Path = FEATURES_ROOT,
    run_id: str | None = None,
    batch_size: int = 2_000_000,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> FeatureBuildResult:
    """Milestone 8's sibling of build_fold_features: the frozen candidate has no
    outer_evaluation stage, so this loads/builds candles+footprints through `holdout_end_ms`
    (covering HOLDOUT candles too - FR-E: causal features for the holdout are fine to build
    ahead of time, no target-dependent statistic is computed here) instead of
    `fold.outer_evaluation_end_ms`, while R-calibration/scalar-scaling are still fit strictly on
    `final_fold.fit_start_ms:fit_end_ms`, exactly like build_fold_features. Kept as a separate
    function (not a branch inside build_fold_features) so the regular dev-fold path never
    changes shape."""
    def report_stage(stage: str, current: int = 0, total: int | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    from src.common.versioning import feature_version as compute_feature_version
    feature_version_id = compute_feature_version(footprint_config, rolling_config, scalar_config, code_version)

    report_stage("hashing_inputs")
    input_hashes = collect_input_hashes(symbol, final_fold.fit_start_ms, holdout_end_ms, candles_root)
    artifact_id = compute_final_fold_feature_artifact_id(
        footprint_config, rolling_config, scalar_config, code_version, final_fold,
        holdout_end_ms, input_hashes)
    final_dir = artifact_dir(features_root, symbol, artifact_id)
    from src.common.artifacts import ensure_valid_bundle_or_quarantine
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        report_stage("done", 1, 1)
        return _result_from_existing(final_dir)

    report_stage("loading_candles")
    candles_table = load_candles_for_range(symbol, final_fold.fit_start_ms, holdout_end_ms, candles_root)

    report_stage("calibrating_grid_range")
    calibration = calibrate_grid_range(
        candles_table, final_fold.fit_start_ms, final_fold.fit_end_ms,
        range_quantile=footprint_config["range_quantile"],
        range_rounding_bps=footprint_config["range_rounding_bps"],
        number_of_bins=footprint_config["number_of_bins"],
    )

    report_stage("building_footprints", 0, candles_table.num_rows)
    enriched_batches = iter_enriched_batches_for_range(
        symbol, final_fold.fit_start_ms, holdout_end_ms,
        bronze_root=bronze_root, candles_root=candles_root, silver_root=silver_root,
        batch_size=batch_size,
    )
    footprint_result = build_footprints_from_batches(
        enriched_batches, candles_table, calibration,
        interval_ms=DEFAULT_INTERVAL_MS, epsilon=footprint_config["epsilon"],
    )

    report_stage("building_scalar_features")
    scalar_cfg = ScalarFeatureConfig(
        volume_half_life=rolling_config["volume_half_life"],
        record_count_half_life=rolling_config["record_count_half_life"],
        volatility_short_half_life=rolling_config["volatility_short_half_life"],
        volatility_long_half_life=rolling_config["volatility_long_half_life"],
        sigma_floor=rolling_config["sigma_floor"],
        minimum_warmup_candles=rolling_config["minimum_warmup_candles"],
    )
    scalar_table = build_scalar_features(
        candles_table, footprint_result.lower_overflow_fraction,
        footprint_result.upper_overflow_fraction, scalar_cfg,
    )

    report_stage("fitting_scaler")
    scaler = fit_scalar_scaler(
        scalar_table, scalar_config["features"], final_fold.fit_start_ms, final_fold.fit_end_ms,
        clip_min=scalar_config["clip_min"], clip_max=scalar_config["clip_max"],
    )
    scalar_table = apply_scalar_scaler(scalar_table, scaler)

    report_stage("staging")
    symbol_dir = features_root / f"symbol={symbol}"
    staging = symbol_dir / f"{_STAGING_PREFIX}{artifact_id}-{run_id or 'local'}"
    for orphan in symbol_dir.glob(f"{_STAGING_PREFIX}{artifact_id}-*") if symbol_dir.exists() else []:
        shutil.rmtree(orphan, ignore_errors=True)
    staging.mkdir(parents=True)

    footprints_array = np.stack([footprint_result.volume_shape, footprint_result.delta_shape], axis=1)
    np.save(staging / FOOTPRINTS_FILENAME, footprints_array)
    pq.write_table(scalar_table, staging / SCALARS_FILENAME, compression="zstd")

    transform_dict = {
        "symbol": symbol,
        # No fold_id concept for the final candidate - see src.final_test.final_fold's
        # matching placeholder; kept 0 so the shared dataset-assembly loader (which reads
        # fold_definition["fold_id"] generically for both dev and final folds) has a value.
        "fold_id": 0,
        "artifact_id": artifact_id,
        "feature_version": feature_version_id,
        "code_version": code_version,
        "candle_count": candles_table.num_rows,
        "fold_window": asdict(final_fold),
        "input_hashes": input_hashes,
        "grid_calibration": asdict(calibration),
        "scaler": scaler_params_to_dict(scaler),
        "rolling_config": rolling_config,
        "footprint_config": footprint_config,
        "scalar_config": scalar_config,
    }
    (staging / FEATURE_TRANSFORM_FILENAME).write_text(
        json.dumps(transform_dict, indent=2, sort_keys=True, default=str)
    )

    report_stage("validating")
    _validate_staging(staging)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {
            name: file_sha256(str(staging / name))
            for name in (FOOTPRINTS_FILENAME, SCALARS_FILENAME, FEATURE_TRANSFORM_FILENAME)
        },
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True)
    )

    report_stage("publishing")
    _publish_atomically(staging, final_dir)

    report_stage("done", 1, 1)
    return FeatureBuildResult(
        fold_id=0,
        artifact_id=artifact_id,
        feature_version=feature_version_id,
        calibration=calibration,
        scaler=scaler,
        footprint_path=str(final_dir / FOOTPRINTS_FILENAME),
        scalars_path=str(final_dir / SCALARS_FILENAME),
        transform_path=str(final_dir / FEATURE_TRANSFORM_FILENAME),
        candle_count=candles_table.num_rows,
        footprint_invariants_ok=True,
    )


def list_feature_reports(features_root: Path = FEATURES_ROOT) -> list[dict]:
    reports = []
    if not features_root.exists():
        return reports
    for transform_path in features_root.rglob(FEATURE_TRANSFORM_FILENAME):
        if _STAGING_PREFIX in str(transform_path):
            continue  # unpublished (possibly failed-validation) staging bundles are not artifacts
        reports.append(json.loads(transform_path.read_text()))
    return reports


def get_prefix_invariance_report(symbol: str, artifact_id: str,
                                  features_root: Path = FEATURES_ROOT) -> dict | None:
    path = artifact_dir(features_root, symbol, artifact_id) / "prefix_invariance_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
