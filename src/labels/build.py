"""Label build orchestration (Milestone 4), following the same artifact discipline as
src/features/build.py: content-addressed artifact_id over (label config + costs + code_version
+ scope + per-month input hashes), staged write, validation, per-file hash manifest, single
atomic directory rename.

Labels are fold-INDEPENDENT: given config + data they are deterministic per decision candle,
so one label artifact covers the full requested range (including the provisional holdout -
building holdout labels ahead of time is explicitly allowed by FR-E as long as no
target-dependent statistic is revealed; the sealing happens at the sample-index/API layer,
not by refusing to compute).

Memory strategy: months are processed one at a time. For each month, only three columns of
its trade stream (time, id, price = 24 bytes/row) are materialized, plus a bounded tail of
the next month covering the maximum label horizon (grace + latency + entry delay + H candles),
so decision candles near the month boundary resolve correctly. Peak memory is bounded by the
largest single month, not the total range.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.candles.build import enriched_partition_dir, rebuild_enriched_cache
from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import BRONZE_ROOT, CANDLES_ROOT, LABELS_ROOT, SILVER_ROOT
from src.features.build import (
    MissingMonthDataError,
    _months_in_range,
    collect_input_hashes,
    load_candles_for_range,
)
from src.labels.triple_barrier import (
    LABEL_INVALID,
    LabelConfig,
    compute_sigma_label,
    label_decision_candles,
    round_trip_cost_bps_from_costs,
)

LABELS_FILENAME = "labels.parquet"
LABEL_CONFIG_FILENAME = "label_config.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
_TRADE_COLUMNS = ["transact_time_ms", "agg_trade_id", "price"]


class LabelArtifactValidationError(RuntimeError):
    pass


@dataclass
class LabelBuildResult:
    artifact_id: str
    labels_path: str
    config_path: str
    decision_candle_count: int
    valid_label_count: int
    same_ms_opposite_barrier_count: int
    reused_existing: bool = False


def label_artifact_dir(labels_root: Path, symbol: str, artifact_id: str) -> Path:
    return labels_root / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_label_artifact_id(label_config: LabelConfig, symbol: str, start_ms: int,
                               end_ms: int, code_version: str,
                               input_hashes: dict[str, dict]) -> str:
    return short_hash({
        "label_config": asdict(label_config),
        "symbol": symbol,
        "range": [start_ms, end_ms],
        "code_version": code_version,
        "inputs": input_hashes,
    })


def _horizon_tail_ms(config: LabelConfig) -> int:
    """How far past a decision candle's end its label can need trade data: close grace +
    entry latency + max entry delay + full horizon, padded by one interval for safety."""
    return (config.candle_close_grace_ms + config.entry_latency_ms
            + config.maximum_entry_delay_ms
            + config.horizon_candles * config.interval_ms + config.interval_ms)


def _load_month_trades(symbol: str, year: int, month: int, *, bronze_root: Path,
                        candles_root: Path, silver_root: Path,
                        max_time_ms: int | None = None) -> dict[str, np.ndarray]:
    """Loads (time, id, price) for one month from the enriched cache (rebuilding it if absent),
    optionally truncated at max_time_ms (used for next-month tails)."""
    cache_path = enriched_partition_dir(silver_root, symbol, year, month) / "part-000.parquet"
    if not cache_path.exists():
        rebuild_enriched_cache(symbol, year, month, bronze_root=bronze_root,
                                candles_root=candles_root, silver_root=silver_root)
    if max_time_ms is None:
        table = pq.read_table(str(cache_path), columns=_TRADE_COLUMNS)
    else:
        parts = []
        for batch in pq.ParquetFile(str(cache_path)).iter_batches(columns=_TRADE_COLUMNS,
                                                                   batch_size=2_000_000):
            t = batch.column(0).to_numpy(zero_copy_only=False)
            parts.append(pa.Table.from_batches([batch]))
            if len(t) and t[-1] >= max_time_ms:
                break
        table = pa.concat_tables(parts) if parts else None
        if table is None:
            return {c: np.array([], dtype=np.int64 if c != "price" else np.float64)
                    for c in _TRADE_COLUMNS}
    return {c: table.column(c).to_numpy(zero_copy_only=False) for c in _TRADE_COLUMNS}


def build_labels(
    symbol: str,
    start_ms: int,
    end_ms: int,
    labels_config: dict,
    costs_config: dict,
    time_config: dict,
    label_volatility_half_life: float,
    code_version: str,
    *,
    bronze_root: Path = BRONZE_ROOT,
    candles_root: Path = CANDLES_ROOT,
    silver_root: Path = SILVER_ROOT,
    labels_root: Path = LABELS_ROOT,
    run_id: str | None = None,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> LabelBuildResult:
    def report_stage(stage: str, current: int = 0, total: int | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    config = LabelConfig(
        horizon_candles=labels_config["horizon_candles"],
        barrier_multiplier=labels_config["barrier_multiplier"],
        edge_buffer_bps=labels_config["edge_buffer_bps"],
        entry_latency_ms=labels_config["entry_latency_ms"],
        candle_close_grace_ms=time_config["candle_close_grace_ms"],
        maximum_entry_delay_ms=time_config["maximum_entry_delay_ms"],
        round_trip_cost_bps=round_trip_cost_bps_from_costs(costs_config),
        label_volatility_half_life=label_volatility_half_life,
        interval_ms=time_config["candle_interval_ms"],
    )

    report_stage("hashing_inputs")
    input_hashes = collect_input_hashes(symbol, start_ms, end_ms, candles_root)
    artifact_id = compute_label_artifact_id(config, symbol, start_ms, end_ms,
                                             code_version, input_hashes)
    final_dir = label_artifact_dir(labels_root, symbol, artifact_id)
    # Existence is not validation: reuse only a hash-verified bundle; quarantine + rebuild
    # otherwise (Milestone 4 review, blocking fix 4).
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        report_stage("done", 1, 1)
        existing = json.loads((final_dir / LABEL_CONFIG_FILENAME).read_text())
        return LabelBuildResult(
            artifact_id=artifact_id,
            labels_path=str(final_dir / LABELS_FILENAME),
            config_path=str(final_dir / LABEL_CONFIG_FILENAME),
            decision_candle_count=existing["decision_candle_count"],
            valid_label_count=existing["valid_label_count"],
            same_ms_opposite_barrier_count=existing["same_ms_opposite_barrier_count"],
            reused_existing=True,
        )

    report_stage("loading_candles")
    candles = load_candles_for_range(symbol, start_ms, end_ms, candles_root)
    sigma_label = compute_sigma_label(candles, config.label_volatility_half_life)
    candle_start = candles.column("candle_start_ms").to_numpy(zero_copy_only=False)
    candle_end = candles.column("candle_end_ms").to_numpy(zero_copy_only=False)
    is_valid_candle = candles.column("is_valid").to_numpy(zero_copy_only=False)

    months = _months_in_range(start_ms, end_ms)
    tail_ms = _horizon_tail_ms(config)
    per_candle_tables: list[pa.Table] = []
    total_conflicts = 0

    for m_idx, (year, month) in enumerate(months):
        report_stage(f"labeling_{year:04d}-{month:02d}", m_idx, len(months))
        month_start = int(dt.datetime(year, month, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        next_year, next_month = year + (month == 12), (month % 12) + 1
        month_end = int(dt.datetime(next_year, next_month, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)

        arrays = _load_month_trades(symbol, year, month, bronze_root=bronze_root,
                                     candles_root=candles_root, silver_root=silver_root)
        # Coverage end is EXCLUSIVE and must be VERIFIED, not nominal: within the month itself
        # the checksum-verified monthly archive guarantees coverage through month_end; beyond
        # that, coverage may only be claimed through the nominal tail cutoff if the tail read
        # demonstrably reached it (observed a trade at/after the cutoff). A truncated or
        # thin next-month cache caps the claim at the last observed trade instead - an early
        # barrier hit must never be accepted on unverified coverage.
        coverage_end = month_end
        if (next_year, next_month) in months:
            nominal_cutoff = month_end + tail_ms
            tail = _load_month_trades(symbol, next_year, next_month, bronze_root=bronze_root,
                                       candles_root=candles_root, silver_root=silver_root,
                                       max_time_ms=nominal_cutoff)
            if len(tail["transact_time_ms"]):
                arrays = {c: np.concatenate([arrays[c], tail[c]]) for c in _TRADE_COLUMNS}
                tail_last = int(tail["transact_time_ms"][-1])
                coverage_end = nominal_cutoff if tail_last >= nominal_cutoff else tail_last + 1

        # decision candles: valid candles whose start falls in this month AND inside the
        # declared artifact range - the function accepts arbitrary timestamps, so it must not
        # silently emit labels outside [start_ms, end_ms) for non-month-aligned inputs.
        in_scope = (candle_start >= start_ms) & (candle_start < end_ms)
        in_month = (candle_start >= month_start) & (candle_start < month_end) \
            & in_scope & is_valid_candle
        idx = np.flatnonzero(in_month)
        if len(idx) == 0:
            continue
        result = label_decision_candles(
            candle_end[idx], sigma_label[idx],
            arrays["transact_time_ms"], arrays["agg_trade_id"], arrays["price"],
            config, coverage_end,
        )
        total_conflicts += result.same_ms_opposite_barrier_count
        per_candle_tables.append(pa.table({
            "decision_candle_start_ms": pa.array(candle_start[idx], type=pa.int64()),
            "decision_time_ms": pa.array(candle_end[idx], type=pa.int64()),
            "label": pa.array(result.label, type=pa.int8()),
            "label_valid": pa.array(result.label != LABEL_INVALID, type=pa.bool_()),
            "invalid_reason": pa.array(result.invalid_reason, type=pa.string()),
            "entry_reference_price": pa.array(result.entry_reference_price, type=pa.float64()),
            "entry_reference_time_ms": pa.array(result.entry_reference_time_ms, type=pa.int64()),
            "entry_reference_agg_trade_id": pa.array(result.entry_reference_agg_trade_id, type=pa.int64()),
            "barrier_bps": pa.array(result.barrier_bps, type=pa.float64()),
            "upper_price": pa.array(result.upper_price, type=pa.float64()),
            "lower_price": pa.array(result.lower_price, type=pa.float64()),
            "time_barrier_ms": pa.array(result.time_barrier_ms, type=pa.int64()),
            "first_hit_time_ms": pa.array(result.first_hit_time_ms, type=pa.int64()),
            "first_hit_agg_trade_id": pa.array(result.first_hit_agg_trade_id, type=pa.int64()),
            "time_to_hit_ms": pa.array(result.time_to_hit_ms, type=pa.int64()),
            "label_end_time_ms": pa.array(result.label_end_time_ms, type=pa.int64()),
            "max_favorable_excursion_bps": pa.array(result.max_favorable_excursion_bps, type=pa.float64()),
            "max_adverse_excursion_bps": pa.array(result.max_adverse_excursion_bps, type=pa.float64()),
            "return_at_time_barrier_bps": pa.array(result.return_at_time_barrier_bps, type=pa.float64()),
        }))
        del arrays  # release this month's trade arrays before loading the next

    if not per_candle_tables:
        raise MissingMonthDataError(f"no valid decision candles in [{start_ms}, {end_ms})")
    labels_table = pa.concat_tables(per_candle_tables).combine_chunks()

    report_stage("staging")
    symbol_dir = labels_root / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    pq.write_table(labels_table, staging / LABELS_FILENAME, compression="zstd")

    valid_count = int(pc.sum(pc.cast(labels_table.column("label_valid"), pa.int64())).as_py() or 0)
    from src.labels.triple_barrier import COST_COMPONENT_KEYS

    config_dict = {
        "symbol": symbol,
        "artifact_id": artifact_id,
        "code_version": code_version,
        "range_start_ms": start_ms,
        "range_end_ms": end_ms,
        "label_config": asdict(config),
        "label_config_hash": short_hash(asdict(config)),
        # Cost lineage (FR-F): individual components + hash + provenance stay traceable even
        # though only their sum enters the label semantics (and hence the artifact_id).
        "cost_components": {k: costs_config[k] for k in COST_COMPONENT_KEYS},
        "cost_config_hash": short_hash({k: costs_config[k] for k in COST_COMPONENT_KEYS}),
        "cost_provenance": "configured_assumption",
        "input_hashes": input_hashes,
        "decision_candle_count": labels_table.num_rows,
        "valid_label_count": valid_count,
        "same_ms_opposite_barrier_count": total_conflicts,
    }
    (staging / LABEL_CONFIG_FILENAME).write_text(json.dumps(config_dict, indent=2, sort_keys=True))

    report_stage("validating")
    _validate_staging(staging)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {name: file_sha256(str(staging / name))
                  for name in (LABELS_FILENAME, LABEL_CONFIG_FILENAME)},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))

    report_stage("publishing")
    publish_atomically(staging, final_dir)

    report_stage("done", 1, 1)
    return LabelBuildResult(
        artifact_id=artifact_id,
        labels_path=str(final_dir / LABELS_FILENAME),
        config_path=str(final_dir / LABEL_CONFIG_FILENAME),
        decision_candle_count=labels_table.num_rows,
        valid_label_count=valid_count,
        same_ms_opposite_barrier_count=total_conflicts,
        reused_existing=False,
    )


def _validate_staging(staging: Path) -> None:
    try:
        labels = pq.read_table(str(staging / LABELS_FILENAME))
        config = json.loads((staging / LABEL_CONFIG_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise LabelArtifactValidationError(f"staged label artifact failed to reload: {exc}") from exc
    if labels.num_rows != config["decision_candle_count"]:
        raise LabelArtifactValidationError(
            f"labels rows ({labels.num_rows}) != recorded decision_candle_count "
            f"({config['decision_candle_count']})"
        )
    if not config.get("artifact_id"):
        raise LabelArtifactValidationError("label_config.json is missing artifact_id")

    # Label-time invariants (systemplan.txt 28.6), enforced fail-closed at build time for
    # every valid label: decision_time <= entry_reference_time < label_end_time.
    valid = labels.filter(labels.column("label_valid"))
    if valid.num_rows:
        decision = valid.column("decision_time_ms").to_numpy(zero_copy_only=False)
        entry = valid.column("entry_reference_time_ms").to_numpy(zero_copy_only=False)
        end = valid.column("label_end_time_ms").to_numpy(zero_copy_only=False)
        if not np.all(decision <= entry):
            raise LabelArtifactValidationError("label-time violation: decision_time > entry_reference_time")
        if not np.all(entry < end):
            raise LabelArtifactValidationError("label-time violation: entry_reference_time >= label_end_time")


def list_label_reports(labels_root: Path = LABELS_ROOT) -> list[dict]:
    """Config + validity counts only - never label distributions (those are segment-scoped
    and holdout-sealed, served by the folds API)."""
    from src.common.artifacts import STAGING_PREFIX

    reports = []
    if not labels_root.exists():
        return reports
    for config_path in labels_root.rglob(LABEL_CONFIG_FILENAME):
        if STAGING_PREFIX in str(config_path):
            continue
        reports.append(json.loads(config_path.read_text()))
    return reports
