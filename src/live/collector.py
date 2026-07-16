"""Milestone 9's live collector (systemplan.txt section 33): the async orchestration loop that
ties every other src.live module together - connect -> reconstruct_warm_state (startup or
post-gap) -> stream -> accumulate -> finalize on timer -> incremental feature update -> EV
decision -> position update/resolution -> checkpoint -> repeat.

Split into two layers on purpose:
  - CollectorState + its pure, synchronous step functions (ingest_trade / finalize_ready_candles
    / try_resolve_position) hold ALL the actual decision logic and are fully unit-testable
    without asyncio or a network connection.
  - run_collector() is thin async glue: owns the WebSocket connection, reconnect-with-backoff,
    gap detection + REST backfill, and periodic checkpoint/cancel callbacks. It contains no
    trading logic of its own - every decision is made by the state-machine layer above.

No candle is ever finalized as valid while a known trade-id gap is unresolved (33.4/34.1): a
detected gap always triggers REST backfill via fetch_agg_trades_since_id before any further
trade is ingested.
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.features.calibration import GridCalibration
from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig
from src.features.scaling import ScalarScalerParams
from src.labels.triple_barrier import LiveSigmaLabelState, live_sigma_label_step
from src.live.aggtrade_rest_backfill import fetch_agg_trades_since_id, fetch_agg_trades_window
from src.live.aggtrade_ws_client import stream_agg_trades
from src.live.drift_monitor import DriftMonitor
from src.live.ev_decision import Decision, FrozenModel
from src.live.live_candle_builder import FinalizedLiveCandle, LiveCandleAccumulator, RawTrade
from src.live.position_tracker import PositionTracker, ResolutionOutcome, ResolvedTrade
from src.live.rolling_feature_state import (
    LiveFeatureState,
    update_with_invalid_candle,
    update_with_valid_candle,
)
from src.live.state_reconstruction import WarmState, reconstruct_warm_state

logger = logging.getLogger(__name__)

DEFAULT_CANDLE_CLOSE_GRACE_MS = 2_000
DEFAULT_RECONNECT_BACKOFF_S = (1.0, 2.0, 5.0, 10.0, 30.0)


@dataclass
class CollectorState:
    symbol: str
    frozen_model: FrozenModel
    calibration: GridCalibration
    scaler: ScalarScalerParams
    scalar_config: ScalarFeatureConfig
    sequence_length: int
    candle_close_grace_ms: int

    accumulator: LiveCandleAccumulator
    feature_state: LiveFeatureState
    sigma_label_state: LiveSigmaLabelState
    sequence_scalar_buffer: deque
    sequence_footprint_buffer: deque
    position_tracker: PositionTracker
    drift_monitor: DriftMonitor

    last_processed_agg_trade_id: int
    last_trade_time_ms: int | None = None
    position_trade_time_ms: list = field(default_factory=list)
    position_trade_id: list = field(default_factory=list)
    position_trade_price: list = field(default_factory=list)
    resolved_trades: list = field(default_factory=list)
    last_decision: Decision | None = None


def build_initial_state(
    symbol: str, frozen_decisions: dict, label_config, up_to_ms: int, *,
    candle_close_grace_ms: int = DEFAULT_CANDLE_CLOSE_GRACE_MS,
    frozen_model: FrozenModel | None = None,
    warm_state: WarmState | None = None,
    resume_open_position: dict | None = None,
) -> CollectorState:
    """warm_state, if provided, skips reconstruct_warm_state's REST call (used by tests, or by
    a caller that already reconstructed it e.g. for a dry-run preview).

    resume_open_position: a persisted checkpoint's open-position record (see
    webapp.backend.app.models.PaperTradingState), if the previous run/attempt had one open when
    it stopped. Feature/candle state is always rebuilt fresh via reconstruct_warm_state
    (recovery IS warmup, per this module's docstring) - but an open PAPER POSITION is real
    bookkeeping state with no "recompute from recent history" equivalent, so it is restored
    explicitly here: its trade buffer since decision_time_ms is re-fetched via REST (the same
    class of backfill reconstruct_warm_state itself uses), rather than silently dropped, so a
    restart never loses track of a position that was genuinely still open."""
    warm = warm_state or reconstruct_warm_state(
        symbol, frozen_decisions, up_to_ms,
        label_volatility_half_life=label_config.label_volatility_half_life,
    )
    model = frozen_model or FrozenModel(symbol, frozen_decisions)

    accumulator = LiveCandleAccumulator(
        warm.calibration, next_expected_candle_start_ms=warm.next_expected_candle_start_ms,
        interval_ms=DEFAULT_INTERVAL_MS,
    )
    sequence_scalar_buffer = deque(
        (row for row in warm.recent_scalar_scaled), maxlen=frozen_decisions["sequence_length"])
    sequence_footprint_buffer = deque(
        (row for row in warm.recent_footprint), maxlen=frozen_decisions["sequence_length"])

    position_tracker = PositionTracker(label_config, frozen_decisions["cost_values"],
                                        funding_table=None)
    position_trade_time_ms: list = []
    position_trade_id: list = []
    position_trade_price: list = []
    if resume_open_position is not None:
        position_tracker.open(
            resume_open_position["decision_candle_start_ms"],
            resume_open_position["decision_time_ms"], resume_open_position["direction"],
            resume_open_position["sigma_label"],
        )
        backfilled = fetch_agg_trades_window(
            symbol, resume_open_position["decision_time_ms"], up_to_ms)
        position_trade_time_ms = [t.transact_time_ms for t in backfilled]
        position_trade_id = [t.agg_trade_id for t in backfilled]
        position_trade_price = [t.price for t in backfilled]

    return CollectorState(
        symbol=symbol, frozen_model=model, calibration=warm.calibration, scaler=warm.scaler,
        scalar_config=warm.scalar_config, sequence_length=frozen_decisions["sequence_length"],
        candle_close_grace_ms=candle_close_grace_ms, accumulator=accumulator,
        feature_state=warm.feature_state,
        sigma_label_state=warm.sigma_label_state or LiveSigmaLabelState(),
        sequence_scalar_buffer=sequence_scalar_buffer,
        sequence_footprint_buffer=sequence_footprint_buffer,
        position_tracker=position_tracker,
        drift_monitor=DriftMonitor(scaler=warm.scaler),
        last_processed_agg_trade_id=warm.last_processed_agg_trade_id,
        position_trade_time_ms=position_trade_time_ms,
        position_trade_id=position_trade_id,
        position_trade_price=position_trade_price,
        last_trade_time_ms=(position_trade_time_ms[-1] if position_trade_time_ms else None),
    )


def ingest_trade(state: CollectorState, trade: RawTrade, *, is_duplicate: bool, is_late: bool,
                  agg_id_gap: bool, ingest_wallclock_ms: int) -> None:
    state.drift_monitor.record_event(
        is_duplicate=is_duplicate, is_late=is_late, is_invalid=False, agg_id_gap=agg_id_gap,
        event_time_ms=trade.transact_time_ms, ingest_wallclock_ms=ingest_wallclock_ms,
    )
    if is_duplicate:
        return
    state.accumulator.ingest_trade(trade)
    state.last_processed_agg_trade_id = max(state.last_processed_agg_trade_id, trade.agg_trade_id)
    state.last_trade_time_ms = trade.transact_time_ms
    if state.position_tracker.has_open_position:
        state.position_trade_time_ms.append(trade.transact_time_ms)
        state.position_trade_id.append(trade.agg_trade_id)
        state.position_trade_price.append(trade.price)


def ingest_trade_with_gap_detection(
    state: CollectorState, trade: RawTrade, *, now_ms: int,
    fetch_since_id_fn: Callable[..., list[RawTrade]] = fetch_agg_trades_since_id,
) -> None:
    """The synchronous, fully-testable core of run_collector's per-trade handling: classify
    duplicate/gap, backfill+ingest any gap via REST BEFORE ingesting the triggering trade
    itself (33.4/34.1: no candle is ever finalized as valid while a known gap is unresolved -
    the accumulator never even sees `trade` until every id strictly between the last-processed
    one and it has been ingested first, in order), then ingest `trade`. Pulled out of
    run_collector as its own function specifically so gap-detection/backfill/dedupe logic can
    be unit-tested without asyncio or a real network connection."""
    is_duplicate = trade.agg_trade_id <= state.last_processed_agg_trade_id
    agg_id_gap = (not is_duplicate
                  and trade.agg_trade_id > state.last_processed_agg_trade_id + 1)
    if agg_id_gap:
        gap_trades = fetch_since_id_fn(state.symbol, state.last_processed_agg_trade_id + 1)
        for gap_trade in gap_trades:
            if gap_trade.agg_trade_id >= trade.agg_trade_id:
                break
            ingest_trade(state, gap_trade, is_duplicate=False, is_late=False, agg_id_gap=False,
                         ingest_wallclock_ms=now_ms)
    is_late = trade.transact_time_ms < state.accumulator.next_expected_candle_start_ms
    ingest_trade(state, trade, is_duplicate=is_duplicate, is_late=is_late, agg_id_gap=agg_id_gap,
                 ingest_wallclock_ms=now_ms)


def _maybe_open_position(state: CollectorState, decision_candle_start_ms: int, sigma_label: float,
                          warmup_complete: bool) -> None:
    if state.position_tracker.has_open_position:
        return
    if not warmup_complete or len(state.sequence_scalar_buffer) < state.sequence_length:
        return
    scalar_window = np.stack(list(state.sequence_scalar_buffer)).astype(np.float32)
    footprint_window = np.stack(list(state.sequence_footprint_buffer)).astype(np.float32)
    decision = state.frozen_model.decide(scalar_window, footprint_window, sigma_label)
    state.last_decision = decision
    state.drift_monitor.record_prediction(
        p_up=decision.p_up, p_down=decision.p_down, p_neutral=decision.p_neutral,
        direction=decision.direction,
    )
    if decision.direction in ("long", "short"):
        decision_time_ms = decision_candle_start_ms + DEFAULT_INTERVAL_MS
        state.position_tracker.open(decision_candle_start_ms, decision_time_ms,
                                     decision.direction, sigma_label)
        state.position_trade_time_ms = []
        state.position_trade_id = []
        state.position_trade_price = []


def finalize_ready_candles(state: CollectorState, now_ms: int) -> list[FinalizedLiveCandle]:
    finals = state.accumulator.maybe_finalize(now_ms, state.candle_close_grace_ms)
    for finalized in finals:
        if not finalized.is_valid:
            state.drift_monitor.record_candle(is_valid=False)
            state.feature_state = update_with_invalid_candle(state.feature_state)
            continue

        candle = finalized.candle
        state.feature_state, scalar_row, (volume_shape, delta_shape) = update_with_valid_candle(
            state.feature_state, candle, finalized.buy_grid, finalized.sell_grid,
            finalized.lower_overflow, finalized.upper_overflow, state.scalar_config, state.scaler,
            minimum_warmup_candles=state.scalar_config.minimum_warmup_candles,
        )
        state.sigma_label_state, sigma_label = live_sigma_label_step(
            state.sigma_label_state, candle.close,
            state.frozen_model.label_config.label_volatility_half_life,
        )
        state.drift_monitor.record_candle(
            is_valid=True, raw_scalars=scalar_row.raw,
            lower_overflow_fraction=scalar_row.raw["lower_overflow_fraction"],
            upper_overflow_fraction=scalar_row.raw["upper_overflow_fraction"],
        )

        scaled_vector = np.array([scalar_row.scaled[name] for name in SCALAR_FEATURE_NAMES],
                                  dtype=np.float32)
        state.sequence_scalar_buffer.append(scaled_vector)
        state.sequence_footprint_buffer.append(
            np.stack([volume_shape, delta_shape]).astype(np.float32))

        _maybe_open_position(state, finalized.candle_start_ms, sigma_label,
                              scalar_row.warmup_complete)
    return finals


def try_resolve_position(state: CollectorState) -> ResolvedTrade | None:
    if not state.position_tracker.has_open_position:
        return None
    if state.last_trade_time_ms is None:
        return None
    outcome, trade = state.position_tracker.try_resolve(
        np.array(state.position_trade_time_ms, dtype=np.int64),
        np.array(state.position_trade_id, dtype=np.int64),
        np.array(state.position_trade_price, dtype=np.float64),
        state.last_trade_time_ms + 1,
    )
    if outcome is ResolutionOutcome.STILL_OPEN:
        return None
    state.position_trade_time_ms = []
    state.position_trade_id = []
    state.position_trade_price = []
    if outcome is ResolutionOutcome.RESOLVED:
        state.resolved_trades.append(trade)
        return trade
    return None


async def run_collector(
    symbol: str, frozen_decisions: dict, label_config, *,
    checkpoint_cb: Callable[[CollectorState], Awaitable[None]],
    cancel_cb: Callable[[], Awaitable[bool]],
    trade_cb: Callable[[ResolvedTrade], Awaitable[None]] | None = None,
    checkpoint_interval_s: float = 30.0,
    candle_close_grace_ms: int = DEFAULT_CANDLE_CLOSE_GRACE_MS,
    reconnect_backoff_s: tuple = DEFAULT_RECONNECT_BACKOFF_S,
    up_to_ms_fn: Callable[[], int] | None = None,
    state: CollectorState | None = None,
    resume_open_position: dict | None = None,
) -> None:
    """Runs until cancel_cb() returns True. `state`, if provided, resumes from an
    already-reconstructed CollectorState (e.g. after a STALE-job recovery in tasks.py) instead
    of reconstructing from scratch - reconstruction itself is always done the same way
    (build_initial_state), just possibly by the caller instead of here. `resume_open_position`
    is forwarded to build_initial_state when `state` is not already provided."""
    import time

    def now_ms() -> int:
        return up_to_ms_fn() if up_to_ms_fn else int(time.time() * 1000)

    if state is None:
        state = build_initial_state(symbol, frozen_decisions, label_config, now_ms(),
                                     candle_close_grace_ms=candle_close_grace_ms,
                                     resume_open_position=resume_open_position)

    last_checkpoint = asyncio.get_event_loop().time()
    reconnect_attempt = 0

    while not await cancel_cb():
        try:
            async for trade in stream_agg_trades(symbol):
                if await cancel_cb():
                    break
                reconnect_attempt = 0
                ingest_trade_with_gap_detection(state, trade, now_ms=now_ms())

                finalize_ready_candles(state, now_ms())
                resolved = try_resolve_position(state)
                if resolved is not None and trade_cb is not None:
                    await trade_cb(resolved)

                loop_time = asyncio.get_event_loop().time()
                if loop_time - last_checkpoint >= checkpoint_interval_s:
                    await checkpoint_cb(state)
                    last_checkpoint = loop_time
        except Exception:
            logger.exception("live collector stream for %s disconnected, reconnecting", symbol)

        if await cancel_cb():
            break
        delay = reconnect_backoff_s[min(reconnect_attempt, len(reconnect_backoff_s) - 1)]
        reconnect_attempt += 1
        await asyncio.sleep(delay)

    await checkpoint_cb(state)
