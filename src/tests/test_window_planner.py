import datetime as dt

import pytest

from src.common.config_schema import SplitsConfig
from src.features.window_planner import plan_windows


def _ms(year: int, month: int, day: int = 1) -> int:
    return int(dt.datetime(year, month, day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def _splits(**overrides) -> SplitsConfig:
    base = dict(
        strategy="expanding_walk_forward",
        minimum_training_months=18,
        inner_calibration_months=2,
        validation_months=3,
        step_months=3,
        final_test_months=12,
        purge_by_actual_label_end_time=True,
        strict_feature_embargo_candles=0,
        strict_stress_test_embargo_candles=31,
    )
    base.update(overrides)
    return SplitsConfig(**base)


def test_insufficient_data_reports_zero_folds():
    # Only 3 months of data available - nowhere near enough for default (spec) config.
    plan = plan_windows("BTCUSDT", _ms(2021, 6), _ms(2021, 9), _splits())
    assert plan.folds == []
    assert plan.insufficient_data_reason is not None


def test_holdout_carved_out_even_with_insufficient_fold_data():
    plan = plan_windows("BTCUSDT", _ms(2021, 6), _ms(2021, 9), _splits())
    # final_test_months=12 vastly exceeds the 3-month range - entire range is provisional holdout.
    assert plan.holdout_start_ms == plan.earliest_available_ms


def test_single_fold_with_reduced_config():
    # min_training=1mo, inner_calib=1mo, validation=1mo, final_test=1mo: exactly 4 months needed.
    splits = _splits(minimum_training_months=1, inner_calibration_months=1,
                      validation_months=1, step_months=1, final_test_months=1)
    plan = plan_windows("BTCUSDT", _ms(2021, 6), _ms(2021, 10), splits)  # June..Sep = 4 months
    assert len(plan.folds) == 1
    f = plan.folds[0]
    assert f.fit_start_ms == _ms(2021, 6)
    assert f.fit_end_ms == _ms(2021, 7)
    assert f.inner_calibration_start_ms == _ms(2021, 7)
    assert f.inner_calibration_end_ms == _ms(2021, 8)
    assert f.outer_evaluation_start_ms == _ms(2021, 8)
    assert f.outer_evaluation_end_ms == _ms(2021, 9)
    assert plan.holdout_start_ms == _ms(2021, 9)
    assert plan.holdout_end_ms == _ms(2021, 10)


def test_expanding_window_multiple_folds():
    splits = _splits(minimum_training_months=1, inner_calibration_months=1,
                      validation_months=1, step_months=1, final_test_months=0)
    # June through December = 7 months, no holdout -> should form multiple expanding folds.
    plan = plan_windows("BTCUSDT", _ms(2021, 6), _ms(2021, 12, 31), splits)
    assert len(plan.folds) >= 2
    # Expanding: every fold's fit_start is identical (earliest data), fit_end grows.
    fit_starts = {f.fit_start_ms for f in plan.folds}
    assert fit_starts == {_ms(2021, 6)}
    fit_ends = [f.fit_end_ms for f in plan.folds]
    assert fit_ends == sorted(fit_ends)
    assert len(set(fit_ends)) == len(fit_ends)  # strictly increasing


def test_no_fold_encroaches_on_holdout():
    splits = _splits(minimum_training_months=1, inner_calibration_months=1,
                      validation_months=1, step_months=1, final_test_months=2)
    plan = plan_windows("BTCUSDT", _ms(2021, 1), _ms(2021, 12, 31), splits)
    for f in plan.folds:
        assert f.outer_evaluation_end_ms <= plan.holdout_start_ms


def test_fold_windows_are_contiguous_no_gap():
    splits = _splits(minimum_training_months=2, inner_calibration_months=1,
                      validation_months=1, step_months=1, final_test_months=0)
    plan = plan_windows("BTCUSDT", _ms(2021, 1), _ms(2021, 12, 31), splits)
    for f in plan.folds:
        assert f.fit_end_ms == f.inner_calibration_start_ms
        assert f.inner_calibration_end_ms == f.outer_evaluation_start_ms


def test_unsupported_strategy_raises():
    splits = _splits(strategy="random_split")
    with pytest.raises(ValueError):
        plan_windows("BTCUSDT", _ms(2021, 1), _ms(2021, 12), splits)


def test_zero_width_range_is_degenerate_not_crash():
    plan = plan_windows("BTCUSDT", _ms(2021, 6), _ms(2021, 6), _splits())
    assert plan.folds == []
    assert plan.insufficient_data_reason is not None
