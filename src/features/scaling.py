"""Scalar-feature robust scaling (systemplan.txt section 15), fit on training candles only.

This is a second, separate transform applied on top of the 16 already-computed scalar
features (src.features.scalars) - the raw feature values themselves (volume_surprise,
delta_ratio, ...) are kept in the output table for diagnostics/distribution plots; the model
consumes the "*_scaled" columns this module adds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class InsufficientScalingDataError(RuntimeError):
    """Fewer than 2 finite training-window observations for some feature - median/IQR are
    not meaningfully defined."""


@dataclass(frozen=True)
class ScalarScalerParams:
    center: dict[str, float]
    scale: dict[str, float]
    iqr: dict[str, float]
    clip_min: float
    clip_max: float
    scale_floor: float
    fit_start_ms: int
    fit_end_ms: int
    feature_names: tuple[str, ...]


def fit_scalar_scaler(
    scalar_table: pa.Table,
    feature_names: list[str],
    fit_start_ms: int,
    fit_end_ms: int,
    *,
    clip_min: float = -8.0,
    clip_max: float = 8.0,
    scale_floor: float = 1e-6,
) -> ScalarScalerParams:
    mask = pc.and_(
        pc.and_(
            pc.greater_equal(scalar_table.column("candle_start_ms"), fit_start_ms),
            pc.less(scalar_table.column("candle_start_ms"), fit_end_ms),
        ),
        pc.and_(scalar_table.column("is_valid"), scalar_table.column("warmup_complete")),
    )
    fit_rows = scalar_table.filter(mask)

    center: dict[str, float] = {}
    scale: dict[str, float] = {}
    iqr_out: dict[str, float] = {}
    for name in feature_names:
        values = fit_rows.column(name).to_numpy(zero_copy_only=False)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            raise InsufficientScalingDataError(
                f"feature {name!r} has fewer than 2 finite observations in fit window "
                f"[{fit_start_ms}, {fit_end_ms})"
            )
        med = float(np.median(values))
        p75, p25 = np.percentile(values, [75, 25])
        iqr = float(p75 - p25)
        center[name] = med
        iqr_out[name] = iqr
        scale[name] = max(iqr / 1.349, scale_floor)

    return ScalarScalerParams(
        center=center, scale=scale, iqr=iqr_out, clip_min=clip_min, clip_max=clip_max,
        scale_floor=scale_floor, fit_start_ms=fit_start_ms, fit_end_ms=fit_end_ms,
        feature_names=tuple(feature_names),
    )


def apply_scalar_scaler(scalar_table: pa.Table, params: ScalarScalerParams) -> pa.Table:
    out = scalar_table
    for name in params.feature_names:
        raw = out.column(name).to_numpy(zero_copy_only=False)
        scaled = np.clip((raw - params.center[name]) / params.scale[name],
                          params.clip_min, params.clip_max)
        out = out.append_column(f"{name}_scaled", pa.array(scaled, type=pa.float64()))
    return out


def scaler_params_to_dict(params: ScalarScalerParams) -> dict:
    return {
        "feature_names": list(params.feature_names),
        "center": params.center,
        "scale": params.scale,
        "iqr": params.iqr,
        "clip_min": params.clip_min,
        "clip_max": params.clip_max,
        "scale_floor": params.scale_floor,
        "fit_start_ms": params.fit_start_ms,
        "fit_end_ms": params.fit_end_ms,
    }
