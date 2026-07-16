"""Mandatory feature prefix-invariance test (systemplan.txt section 28.5).

Procedure: build features on the complete historical dataset, then rebuild using data
truncated at several cutoffs, and compare. A value at time t must be identical whether or not
later data exists - any difference indicates lookahead leakage or unstable state handling.

Scoped to scalar features (src.features.scalars), where the risk actually lives: footprints
have no cross-candle state at all (each candle's footprint depends only on trades inside that
candle, given a fixed R), so they are prefix-invariant by construction and don't need this
check - the rolling EWMA/momentum state in ScalarFeatureBuilder is the only place a bug could
let information leak backward or accumulate incorrectly across a truncation boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig, build_scalar_features


class PrefixInvarianceError(RuntimeError):
    """A feature value changed when later data was added - lookahead leakage or unstable
    state handling. Always fatal; must never be silently tolerated."""


@dataclass
class PrefixInvarianceReport:
    cutoff_indices: list[int]
    passed: bool
    max_abs_diff_by_feature: dict[str, float] = field(default_factory=dict)
    failing_features: list[str] = field(default_factory=list)


def check_scalar_prefix_invariance(
    candles_table: pa.Table,
    lower_overflow_fraction: np.ndarray,
    upper_overflow_fraction: np.ndarray,
    scalar_config: ScalarFeatureConfig,
    cutoff_indices: list[int],
    tolerance: float = 1e-9,
) -> PrefixInvarianceReport:
    full = build_scalar_features(candles_table, lower_overflow_fraction, upper_overflow_fraction,
                                  scalar_config)
    full_values = {name: full.column(name).to_numpy(zero_copy_only=False) for name in SCALAR_FEATURE_NAMES}

    max_diff = {name: 0.0 for name in SCALAR_FEATURE_NAMES}
    failing: set[str] = set()

    for cutoff in cutoff_indices:
        if cutoff <= 0 or cutoff > candles_table.num_rows:
            raise ValueError(f"cutoff {cutoff} out of range for {candles_table.num_rows} candles")
        truncated_candles = candles_table.slice(0, cutoff)
        truncated = build_scalar_features(
            truncated_candles, lower_overflow_fraction[:cutoff], upper_overflow_fraction[:cutoff],
            scalar_config,
        )
        for name in SCALAR_FEATURE_NAMES:
            a = full_values[name][:cutoff]
            b = truncated.column(name).to_numpy(zero_copy_only=False)
            a_nan = np.isnan(a)
            b_nan = np.isnan(b)
            mismatched_nan = a_nan != b_nan
            diff = np.where(a_nan | b_nan, 0.0, np.abs(a - b))
            d = float(diff.max()) if len(diff) else 0.0
            if mismatched_nan.any():
                d = float("inf")
            max_diff[name] = max(max_diff[name], d)
            if d > tolerance:
                failing.add(name)

    if failing:
        raise PrefixInvarianceError(
            f"prefix-invariance violated for feature(s) {sorted(failing)} at cutoffs "
            f"{cutoff_indices} (systemplan.txt 28.5) - max diffs: "
            f"{ {k: max_diff[k] for k in sorted(failing)} }"
        )

    return PrefixInvarianceReport(
        cutoff_indices=cutoff_indices, passed=True,
        max_abs_diff_by_feature=max_diff, failing_features=[],
    )
