import numpy as np
import pytest

from src.features.scalars import SCALAR_FEATURE_NAMES
from src.features.scaling import ScalarScalerParams
from src.live.drift_monitor import DriftMonitor

SCALER = ScalarScalerParams(
    center={name: 0.0 for name in SCALAR_FEATURE_NAMES},
    scale={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    iqr={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    clip_min=-8.0, clip_max=8.0, scale_floor=1e-6,
    fit_start_ms=0, fit_end_ms=1, feature_names=tuple(SCALAR_FEATURE_NAMES),
)


def test_data_monitoring_rates():
    m = DriftMonitor(scaler=SCALER)
    m.record_event(is_duplicate=False, is_late=False, is_invalid=False, agg_id_gap=False,
                    event_time_ms=1000, ingest_wallclock_ms=1050)
    m.record_event(is_duplicate=True, is_late=True, is_invalid=True, agg_id_gap=True,
                    event_time_ms=2000, ingest_wallclock_ms=2100)
    snap = m.snapshot()
    assert snap["data"]["event_count"] == 2
    assert snap["data"]["duplicate_rate"] == pytest.approx(0.5)
    assert snap["data"]["late_event_rate"] == pytest.approx(0.5)
    assert snap["data"]["invalid_row_rate"] == pytest.approx(0.5)
    assert snap["data"]["agg_id_discontinuity_count"] == 1
    assert snap["data"]["mean_timestamp_lag_ms"] == pytest.approx((50 + 100) / 2)


def test_candle_and_feature_monitoring():
    m = DriftMonitor(scaler=SCALER)
    m.record_candle(is_valid=False)
    m.record_candle(is_valid=True, raw_scalars={"volume_surprise": 0.0, "delta_ratio": 20.0},
                     lower_overflow_fraction=0.0, upper_overflow_fraction=0.1)
    m.record_candle(is_valid=True, raw_scalars={"volume_surprise": 2.0, "delta_ratio": -20.0},
                     lower_overflow_fraction=0.2, upper_overflow_fraction=0.0)
    snap = m.snapshot()
    assert snap["data"]["total_candle_count"] == 3
    assert snap["data"]["missing_candle_rate"] == pytest.approx(1 / 3)
    assert snap["features"]["volume_surprise"]["live_mean"] == pytest.approx(1.0)
    # delta_ratio values (20, -20) are way beyond clip_max=8/clip_min=-8 once scaled - both hits.
    assert snap["features"]["delta_ratio"]["clip_hit_rate"] == pytest.approx(1.0)
    assert snap["grid_drift"]["overflow_candle_fraction"] == pytest.approx(2 / 3)
    assert snap["grid_drift"]["mean_overflow_fraction"] == pytest.approx((0.1 + 0.2) / 2)
    assert snap["grid_drift"]["overflow_asymmetry"] == pytest.approx(
        snap["grid_drift"]["mean_upper_overflow_fraction"]
        - snap["grid_drift"]["mean_lower_overflow_fraction"])


def test_prediction_monitoring():
    m = DriftMonitor(scaler=SCALER)
    m.record_prediction(p_up=0.6, p_down=0.1, p_neutral=0.3, direction="long")
    m.record_prediction(p_up=0.1, p_down=0.6, p_neutral=0.3, direction="short")
    m.record_prediction(p_up=0.3, p_down=0.3, p_neutral=0.4, direction="none")
    snap = m.snapshot()
    assert snap["predictions"]["signal_count"] == 3
    assert snap["predictions"]["fraction_signals_traded"] == pytest.approx(2 / 3)
    assert snap["predictions"]["long_count"] == 1
    assert snap["predictions"]["short_count"] == 1
    assert snap["predictions"]["long_short_imbalance"] == pytest.approx(0.0)
    assert np.isfinite(snap["predictions"]["mean_entropy"])
