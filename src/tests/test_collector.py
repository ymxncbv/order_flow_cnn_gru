"""Milestone 9: CollectorState's synchronous step functions (ingest_trade,
finalize_ready_candles, try_resolve_position) - the actual decision logic of src.live.collector,
tested without asyncio or any network connection. A FakeFrozenModel stands in for
src.live.ev_decision.FrozenModel (which needs a real torch checkpoint on disk) so this test can
control exactly when/what direction a decision fires.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pytest

from src.backtest.execution_simulator import DIRECTION_LONG
from src.features.calibration import GridCalibration
from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig
from src.features.scaling import ScalarScalerParams
from src.labels.triple_barrier import LabelConfig, LiveSigmaLabelState
from src.live import collector as coll
from src.live.drift_monitor import DriftMonitor
from src.live.ev_decision import Decision
from src.live.live_candle_builder import LiveCandleAccumulator, RawTrade
from src.live.position_tracker import PositionTracker
from src.live.rolling_feature_state import LiveFeatureState
from src.live.state_reconstruction import WarmState

INTERVAL_MS = 300_000
T0 = 1_700_000_000_000 // INTERVAL_MS * INTERVAL_MS
K_BINS = 9
SEQUENCE_LENGTH = 3
MINIMUM_WARMUP_CANDLES = 0  # keep test short: warm up immediately

CALIBRATION = GridCalibration(range_bps=50.0, number_of_bins=K_BINS, range_quantile=0.995,
                               range_rounding_bps=1.0, fit_start_ms=T0, fit_end_ms=T0 + 1,
                               candle_count_used=1)
SCALAR_CONFIG = ScalarFeatureConfig(
    volume_half_life=8, record_count_half_life=8, volatility_short_half_life=4,
    volatility_long_half_life=16, sigma_floor=1e-7, minimum_warmup_candles=MINIMUM_WARMUP_CANDLES,
)
SCALER_PARAMS = ScalarScalerParams(
    center={name: 0.0 for name in SCALAR_FEATURE_NAMES},
    scale={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    iqr={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    clip_min=-8.0, clip_max=8.0, scale_floor=1e-6,
    fit_start_ms=T0, fit_end_ms=T0 + 1, feature_names=tuple(SCALAR_FEATURE_NAMES),
)
LABEL_CONFIG = LabelConfig(
    horizon_candles=2, barrier_multiplier=2.0, edge_buffer_bps=1.0, entry_latency_ms=0,
    candle_close_grace_ms=0, maximum_entry_delay_ms=600_000, round_trip_cost_bps=2.0,
    label_volatility_half_life=8, interval_ms=INTERVAL_MS,
)
COST_VALUES = {"fee_entry_bps": 1.0, "fee_exit_bps": 1.0, "half_spread_entry_bps": 0.5,
               "half_spread_exit_bps": 0.5, "market_impact_entry_bps": 0.2,
               "market_impact_exit_bps": 0.2, "funding_allowance_bps": 0.0}


@dataclass
class FakeFrozenModel:
    label_config: LabelConfig
    next_direction: str = "none"
    decide_calls: list = field(default_factory=list)

    def decide(self, scalar_window, footprint_window, sigma_label):
        self.decide_calls.append((scalar_window.copy(), footprint_window.copy(), sigma_label))
        return Decision(direction=self.next_direction, ev_long_bps=5.0, ev_short_bps=-5.0,
                         p_up=0.6, p_down=0.1, p_neutral=0.3, barrier_bps=10.0)


def _empty_warm_start_state(fake_model) -> coll.CollectorState:
    accumulator = LiveCandleAccumulator(CALIBRATION, next_expected_candle_start_ms=T0,
                                        interval_ms=INTERVAL_MS)
    return coll.CollectorState(
        symbol="TEST", frozen_model=fake_model, calibration=CALIBRATION, scaler=SCALER_PARAMS,
        scalar_config=SCALAR_CONFIG, sequence_length=SEQUENCE_LENGTH, candle_close_grace_ms=0,
        accumulator=accumulator, feature_state=LiveFeatureState(
            volume_ewma_prev=0.0, count_ewma_prev=0.0, return_sq_short_ewma_prev=0.0,
            return_sq_long_ewma_prev=0.0, prev_close=None,
        ),
        sigma_label_state=LiveSigmaLabelState(),
        sequence_scalar_buffer=deque(maxlen=SEQUENCE_LENGTH),
        sequence_footprint_buffer=deque(maxlen=SEQUENCE_LENGTH),
        position_tracker=PositionTracker(LABEL_CONFIG, COST_VALUES, funding_table=None),
        drift_monitor=DriftMonitor(scaler=SCALER_PARAMS),
        last_processed_agg_trade_id=-1,
    )


def _feed_candle(state, candle_index, price, n_trades=10):
    candle_start = T0 + candle_index * INTERVAL_MS
    for k in range(n_trades):
        t = candle_start + k * 1000
        coll.ingest_trade(
            state, RawTrade(agg_trade_id=candle_index * 100 + k, price=price, quantity=1.0,
                             first_trade_id=0, last_trade_id=0, transact_time_ms=t,
                             is_buyer_maker=False),
            is_duplicate=False, is_late=False, agg_id_gap=False, ingest_wallclock_ms=t,
        )


def test_finalize_updates_feature_state_and_buffers():
    model = FakeFrozenModel(label_config=LABEL_CONFIG, next_direction="none")
    state = _empty_warm_start_state(model)

    _feed_candle(state, 0, 100.0)
    finals = coll.finalize_ready_candles(state, T0 + INTERVAL_MS)
    assert len(finals) == 1 and finals[0].is_valid
    assert len(state.sequence_scalar_buffer) == 1
    assert len(state.sequence_footprint_buffer) == 1
    assert state.drift_monitor.total_candle_count == 1
    # Not enough sequence history yet - no decision should have been attempted.
    assert model.decide_calls == []


def test_position_opens_once_buffer_full_and_resolves_via_try_resolve():
    model = FakeFrozenModel(label_config=LABEL_CONFIG, next_direction=DIRECTION_LONG)
    state = _empty_warm_start_state(model)

    for k in range(SEQUENCE_LENGTH):
        _feed_candle(state, k, 100.0 + k)
        coll.finalize_ready_candles(state, T0 + (k + 1) * INTERVAL_MS)

    assert len(model.decide_calls) == 1
    assert state.position_tracker.has_open_position

    # No further decisions should fire while a position is open, even once buffer is still full.
    _feed_candle(state, SEQUENCE_LENGTH, 105.0)
    coll.finalize_ready_candles(state, T0 + (SEQUENCE_LENGTH + 1) * INTERVAL_MS)
    assert len(model.decide_calls) == 1

    # Feed enough trades (with a price rise) for the LONG position to hit its UP barrier and
    # resolve, well within the configured horizon (2 candles = 600_000ms) and entry delay.
    # LABEL_CONFIG's horizon is 2 candles = 600_000ms, and (per the frozen "full coverage
    # before trusting ANY resolution" convention - see test_position_tracker.py) data must
    # extend strictly past entry_time + horizon_ms before try_resolve can return anything but
    # STILL_OPEN, even once the price has already crossed the barrier - so the trade stream
    # below must span comfortably past 600_000ms.
    decision_time_ms = state.position_tracker._open_position.decision_time_ms
    price = 100.0
    resolved = None
    for k in range(400):
        price *= 1.01
        t = decision_time_ms + k * 2000 + 1
        coll.ingest_trade(
            state, RawTrade(agg_trade_id=10_000 + k, price=price, quantity=1.0,
                             first_trade_id=0, last_trade_id=0, transact_time_ms=t,
                             is_buyer_maker=False),
            is_duplicate=False, is_late=False, agg_id_gap=False, ingest_wallclock_ms=t,
        )
        resolved = coll.try_resolve_position(state)
        if resolved is not None:
            break

    assert resolved is not None
    assert resolved.direction == DIRECTION_LONG
    assert not state.position_tracker.has_open_position
    assert state.resolved_trades == [resolved]


def test_resume_open_position_restores_tracker_and_backfills_trade_buffer(monkeypatch):
    warm = WarmState(
        feature_state=LiveFeatureState(
            volume_ewma_prev=1.0, count_ewma_prev=1.0, return_sq_short_ewma_prev=0.0,
            return_sq_long_ewma_prev=0.0, prev_close=100.0,
        ),
        calibration=CALIBRATION, scaler=SCALER_PARAMS, scalar_config=SCALAR_CONFIG,
        footprint_epsilon=1e-12,
        recent_scalar_scaled=np.zeros((SEQUENCE_LENGTH, len(SCALAR_FEATURE_NAMES)), dtype=np.float32),
        recent_footprint=np.zeros((SEQUENCE_LENGTH, 2, K_BINS), dtype=np.float32),
        next_expected_candle_start_ms=T0 + 5 * INTERVAL_MS,
        last_processed_agg_trade_id=999,
        sigma_label_state=LiveSigmaLabelState(),
    )
    backfilled_trades = [
        RawTrade(agg_trade_id=5000 + k, price=101.0 + k * 0.1, quantity=1.0, first_trade_id=0,
                 last_trade_id=0, transact_time_ms=T0 + 2 * INTERVAL_MS + k * 1000,
                 is_buyer_maker=False)
        for k in range(5)
    ]
    monkeypatch.setattr(coll, "fetch_agg_trades_window",
                         lambda symbol, start_ms, end_ms, **kw: backfilled_trades)

    model = FakeFrozenModel(label_config=LABEL_CONFIG)
    resume = {"decision_candle_start_ms": T0 + INTERVAL_MS, "decision_time_ms": T0 + 2 * INTERVAL_MS,
              "direction": DIRECTION_LONG, "sigma_label": 0.001}

    state = coll.build_initial_state(
        "TEST", {"sequence_length": SEQUENCE_LENGTH, "cost_values": COST_VALUES}, LABEL_CONFIG,
        T0 + 5 * INTERVAL_MS, frozen_model=model, warm_state=warm, resume_open_position=resume,
    )

    assert state.position_tracker.has_open_position
    assert state.position_trade_time_ms == [t.transact_time_ms for t in backfilled_trades]
    assert state.position_trade_id == [t.agg_trade_id for t in backfilled_trades]
    assert state.last_trade_time_ms == backfilled_trades[-1].transact_time_ms


def test_duplicate_trade_does_not_advance_accumulator():
    model = FakeFrozenModel(label_config=LABEL_CONFIG)
    state = _empty_warm_start_state(model)
    trade = RawTrade(agg_trade_id=1, price=100.0, quantity=1.0, first_trade_id=0,
                      last_trade_id=0, transact_time_ms=T0 + 1000, is_buyer_maker=False)
    coll.ingest_trade(state, trade, is_duplicate=False, is_late=False, agg_id_gap=False,
                       ingest_wallclock_ms=T0 + 1000)
    assert state.last_processed_agg_trade_id == 1

    coll.ingest_trade(state, trade, is_duplicate=True, is_late=False, agg_id_gap=False,
                       ingest_wallclock_ms=T0 + 1000)
    snap = state.drift_monitor.snapshot()
    assert snap["data"]["event_count"] == 2
    assert snap["data"]["duplicate_rate"] == pytest.approx(0.5)


def test_gap_is_backfilled_before_finalization_so_candle_reflects_dropped_trades():
    """Recovery-hardening: ids 10-14 are dropped by the WS (never delivered directly), and a
    later trade (id 15) arrives first. ingest_trade_with_gap_detection must synchronously
    backfill 10-14 via REST BEFORE ingesting id 15 - so by the time the candle is finalized, its
    OHLCV reflects ALL 16 trades, not just the 11 the WS actually delivered. Without the
    backfill, this candle's `high`/count/volume would silently be wrong."""
    model = FakeFrozenModel(label_config=LABEL_CONFIG)
    state = _empty_warm_start_state(model)

    # ids 0-9 delivered normally.
    for i in range(10):
        trade = RawTrade(agg_trade_id=i, price=100.0 + i * 0.01, quantity=1.0, first_trade_id=0,
                          last_trade_id=0, transact_time_ms=T0 + i * 1000, is_buyer_maker=False)
        coll.ingest_trade_with_gap_detection(state, trade, now_ms=T0 + i * 1000)
    assert state.last_processed_agg_trade_id == 9

    # ids 10-14 are the "dropped" range - the true highest price of the candle is hidden here.
    gap_trades = [
        RawTrade(agg_trade_id=10 + k, price=200.0 + k, quantity=1.0, first_trade_id=0,
                 last_trade_id=0, transact_time_ms=T0 + 10_000 + k * 1000, is_buyer_maker=False)
        for k in range(5)
    ]
    fetch_calls = []

    def fake_fetch_since_id(symbol, from_id, **kw):
        fetch_calls.append((symbol, from_id))
        return gap_trades

    trade_15 = RawTrade(agg_trade_id=15, price=101.0, quantity=1.0, first_trade_id=0,
                         last_trade_id=0, transact_time_ms=T0 + 16_000, is_buyer_maker=False)
    coll.ingest_trade_with_gap_detection(state, trade_15, now_ms=T0 + 16_000,
                                          fetch_since_id_fn=fake_fetch_since_id)

    assert fetch_calls == [("TEST", 10)]
    assert state.last_processed_agg_trade_id == 15

    finals = coll.finalize_ready_candles(state, T0 + INTERVAL_MS)
    assert len(finals) == 1 and finals[0].is_valid
    candle = finals[0].candle
    # The backfilled trades (price up to 204.0) must be reflected - proving the gap was
    # resolved BEFORE finalization, not silently skipped.
    assert candle.high == pytest.approx(204.0)
    assert candle.count == 16

    # A later WS redelivery of an already-backfilled trade must be recognized as a duplicate,
    # never double-counted.
    duplicate_redelivery = gap_trades[0]
    events_before = state.drift_monitor.event_count
    coll.ingest_trade_with_gap_detection(state, duplicate_redelivery, now_ms=T0 + 17_000)
    assert state.drift_monitor.duplicate_event_count == 1
    assert state.drift_monitor.event_count == events_before + 1
    assert state.last_processed_agg_trade_id == 15  # unchanged by the duplicate


def test_no_gap_means_no_backfill_call():
    model = FakeFrozenModel(label_config=LABEL_CONFIG)
    state = _empty_warm_start_state(model)

    def fail_if_called(symbol, from_id, **kw):
        raise AssertionError("fetch_since_id_fn must not be called when there is no gap")

    for i in range(5):
        trade = RawTrade(agg_trade_id=i, price=100.0, quantity=1.0, first_trade_id=0,
                          last_trade_id=0, transact_time_ms=T0 + i * 1000, is_buyer_maker=False)
        coll.ingest_trade_with_gap_detection(state, trade, now_ms=T0 + i * 1000,
                                              fetch_since_id_fn=fail_if_called)
    assert state.last_processed_agg_trade_id == 4
