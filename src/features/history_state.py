"""Shared causal-history state over the full candle grid (Milestone 4 review, blocking fix 2).

There must be exactly ONE definition of "warm-up complete" in the pipeline. Before this
module, ScalarFeatureBuilder and PurgedFoldBuilder each computed it independently and
disagreed by one candle (position-in-valid-series >= N vs. inclusive-cumulative-count >= N),
so a sample index could mark a sample valid whose scalar features were still flagged
incomplete. Both now call this helper; DatasetAssembler (Milestone 5) should additionally
prefer the warmup_complete column persisted in the selected feature artifact over any
reconstruction, since future feature configs may require different history lengths.

Definition (matches the original ScalarFeatureBuilder semantics, which the feature artifacts
already persist): a VALID candle is warm-up complete iff at least `minimum_warmup_candles`
valid candles exist STRICTLY BEFORE it. Invalid candles are never warm-up complete.
"""
from __future__ import annotations

import numpy as np


def causal_history_state(is_valid: np.ndarray, minimum_warmup_candles: int
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Returns (warmup_complete, valid_run_length), both aligned with the full candle grid.

    warmup_complete[k]  - is_valid[k] and count of valid candles strictly before k >= minimum.
    valid_run_length[k] - number of consecutive valid candles ending at k (0 if k invalid);
                          a sample at k supports sequence length T iff valid_run_length[k] >= T.
    """
    is_valid = np.asarray(is_valid, dtype=bool)
    valid_prior_strict = np.cumsum(is_valid) - is_valid.astype(np.int64)
    warmup_complete = is_valid & (valid_prior_strict >= minimum_warmup_candles)

    n = len(is_valid)
    run_length = np.zeros(n, dtype=np.int64)
    run = 0
    for k in range(n):
        run = run + 1 if is_valid[k] else 0
        run_length[k] = run
    return warmup_complete, run_length
