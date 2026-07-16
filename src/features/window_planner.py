"""ChronologicalWindowPlanner (systemplan.txt section 18, renamed per Milestone 2 review's
FR-E): produces *provisional* training(fit) / inner-calibration / outer-evaluation / final
-holdout date ranges from the expanding walk-forward strategy in config.splits.

This only needs the available calendar-month range for a symbol (from built candle tables) -
it does not touch trade- or label-level data. Final sample membership (which requires actual
entry_reference_time/label_end_time) is PurgedFoldBuilder's job (Milestone 4), not this one.

Per FR-D, each fold is: fit -> inner-calibration -> (purge, enforced later by actual label
times) -> outer-evaluation. The final holdout is sealed off from every fold and from the fold
-construction loop itself - no fold's outer_evaluation may extend into it.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from src.common.config_schema import SplitsConfig


@dataclass(frozen=True)
class FoldWindow:
    fold_id: int
    fit_start_ms: int
    fit_end_ms: int
    inner_calibration_start_ms: int
    inner_calibration_end_ms: int
    outer_evaluation_start_ms: int
    outer_evaluation_end_ms: int


@dataclass(frozen=True)
class WindowPlan:
    symbol: str
    earliest_available_ms: int
    latest_available_ms: int
    holdout_start_ms: int
    holdout_end_ms: int
    folds: list[FoldWindow]
    insufficient_data_reason: str | None = None


@dataclass(frozen=True)
class FinalFoldWindow:
    """Milestone 8: the frozen candidate's window - maximized pre-holdout fit directly
    abutting a chronological calibration tail, then the sealed holdout. Deliberately NOT a
    FoldWindow: there is no outer_evaluation stage at all for the final candidate (systemplan
    Phase 8 / FR-D's "pre-test fit period -> pre-test calibration tail -> purge -> final
    untouched test" has only 3 real calendar segments; "purge" is the existing label-end-time
    rule applied at each boundary, not a fourth calendar window)."""
    fit_start_ms: int
    fit_end_ms: int
    calibration_tail_start_ms: int
    calibration_tail_end_ms: int


class InsufficientDataError(RuntimeError):
    """Not enough pre-holdout history to carve out both a minimum-length fit period and the
    configured calibration-tail length for the Milestone 8 final fold."""


def _add_months(ms: int, n_months: int) -> int:
    d = dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc)
    total_month_index = d.year * 12 + (d.month - 1) + n_months
    year, month0 = divmod(total_month_index, 12)
    return int(dt.datetime(year, month0 + 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def plan_windows(
    symbol: str,
    earliest_available_ms: int,
    latest_available_ms: int,
    splits: SplitsConfig,
) -> WindowPlan:
    if splits.strategy != "expanding_walk_forward":
        raise ValueError(f"unsupported split strategy: {splits.strategy!r}")
    if latest_available_ms <= earliest_available_ms:
        return WindowPlan(symbol, earliest_available_ms, latest_available_ms,
                           earliest_available_ms, latest_available_ms, [],
                           insufficient_data_reason="latest_available_ms <= earliest_available_ms")

    holdout_start_ms = _add_months(latest_available_ms, -splits.final_test_months)
    if holdout_start_ms < earliest_available_ms:
        # Not even enough data for the configured final-holdout size - the whole available
        # range is (provisionally) holdout; no fold can be formed without touching it.
        return WindowPlan(
            symbol, earliest_available_ms, latest_available_ms,
            holdout_start_ms=earliest_available_ms, holdout_end_ms=latest_available_ms,
            folds=[],
            insufficient_data_reason=(
                f"available range does not cover the configured final_test_months="
                f"{splits.final_test_months}; entire range is provisional holdout"
            ),
        )

    folds: list[FoldWindow] = []
    fold_id = 1
    fit_end_ms = _add_months(earliest_available_ms, splits.minimum_training_months)
    while True:
        inner_start = fit_end_ms
        inner_end = _add_months(inner_start, splits.inner_calibration_months)
        outer_start = inner_end
        outer_end = _add_months(outer_start, splits.validation_months)
        if outer_end > holdout_start_ms:
            break
        folds.append(FoldWindow(
            fold_id=fold_id,
            fit_start_ms=earliest_available_ms,
            fit_end_ms=fit_end_ms,
            inner_calibration_start_ms=inner_start,
            inner_calibration_end_ms=inner_end,
            outer_evaluation_start_ms=outer_start,
            outer_evaluation_end_ms=outer_end,
        ))
        fold_id += 1
        fit_end_ms = _add_months(fit_end_ms, splits.step_months)

    reason = None if folds else (
        f"available pre-holdout range [{earliest_available_ms}, {holdout_start_ms}) is too "
        f"short for even one fold at minimum_training_months={splits.minimum_training_months} + "
        f"inner_calibration_months={splits.inner_calibration_months} + "
        f"validation_months={splits.validation_months}"
    )
    return WindowPlan(
        symbol=symbol,
        earliest_available_ms=earliest_available_ms,
        latest_available_ms=latest_available_ms,
        holdout_start_ms=holdout_start_ms,
        holdout_end_ms=latest_available_ms,
        folds=folds,
        insufficient_data_reason=reason,
    )


def plan_final_fold_window(fold_definition: dict, splits: SplitsConfig) -> FinalFoldWindow:
    """Milestone 8: builds the frozen candidate's window from an EXISTING, already-sealed dev
    fold's fold_definition.json (never recomputed from current candle extent, which could
    silently drift if more months were ingested after that fold was built) - `holdout_start_ms`/
    `holdout_end_ms`/`fit_start_ms` are read straight from it so the frozen holdout bounds are
    byte-identical to what Milestone 4 already sealed. The calibration tail directly abuts
    holdout (no gap - purging is the existing label-end-time rule, not a calendar gap) and
    reuses the same `inner_calibration_months` config knob every dev fold's inner_calibration
    already uses. Takes the raw fold_definition dict (not a fold_artifact_id/datasets_root) to
    avoid a circular import with src.labels.purged_folds, which already imports FoldWindow from
    this module."""
    holdout_start_ms = fold_definition["holdout_start_ms"]
    fit_start_ms = fold_definition["fold_window"]["fit_start_ms"]

    calibration_tail_end_ms = holdout_start_ms
    calibration_tail_start_ms = _add_months(holdout_start_ms, -splits.inner_calibration_months)
    fit_end_ms = calibration_tail_start_ms

    minimum_fit_end_ms = _add_months(fit_start_ms, splits.minimum_training_months)
    if fit_end_ms <= fit_start_ms or fit_end_ms < minimum_fit_end_ms:
        raise InsufficientDataError(
            f"final fold fit period [{fit_start_ms}, {fit_end_ms}) is shorter than "
            f"minimum_training_months={splits.minimum_training_months} once the "
            f"inner_calibration_months={splits.inner_calibration_months} calibration tail is "
            f"reserved directly before holdout_start_ms={holdout_start_ms}"
        )
    return FinalFoldWindow(fit_start_ms=fit_start_ms, fit_end_ms=fit_end_ms,
                            calibration_tail_start_ms=calibration_tail_start_ms,
                            calibration_tail_end_ms=calibration_tail_end_ms)
