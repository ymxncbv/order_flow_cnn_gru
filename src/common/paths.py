"""Project-root-anchored paths, shared by the pipeline library and the orchestration web app.

Using relative paths like Path("data/manifests") is fragile - it silently writes wherever the
calling process's cwd happens to be (a test runner, a worker process, a notebook...). Anchor
everything here instead.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MANIFEST_ROOT = DATA_DIR / "manifests" / "archives"
COMPACTED_MANIFEST_TABLE_PATH = DATA_DIR / "manifests" / "download_manifest_compacted.parquet"
BRONZE_ROOT = DATA_DIR / "bronze"
SCRATCH_ROOT = DATA_DIR / "scratch"

# Permanent (FR-B): the compact per-candle table. Not the same tier as SILVER_ROOT below -
# candles are small, aggregated, and cheap to keep forever; the full per-trade enriched view
# is not.
CANDLES_ROOT = DATA_DIR / "candles"

# Ephemeral/rebuildable (FR-B): full per-trade enriched view (candle_open, quote_notional,
# aggressor_sign, relative_bps per trade). Deterministically regenerable from Bronze + the
# candle table, so it is never treated as a permanent artifact.
SILVER_ROOT = DATA_DIR / "silver"

# Permanent (FR-B): fold-specific footprint tensors, scalar feature tables, and
# feature_transform.json calibration artifacts (Milestone 3). Only currently-active
# experiments' footprint arrays are retained per the Milestone 0 retention policy - stale ones
# are cleanable like any other feature-cache entry.
FEATURES_ROOT = DATA_DIR / "features"

# Permanent (FR-B): triple-barrier label artifacts (Milestone 4) - per-candle labels with
# full metadata, content-addressed like feature artifacts.
LABELS_ROOT = DATA_DIR / "labels"

# Permanent (FR-B): purged-fold sample indexes (Milestone 4) - final sample membership with
# fit/inner-calibration/outer-evaluation/HOLDOUT segments and purge flags.
DATASETS_ROOT = DATA_DIR / "datasets"

# Permanent (FR-B): experiment/report artifacts (Milestone 5 onward) - BaselineTrainer and
# later CNNGRUTrainer results. Not under data/: matches the top-level repo scaffold (systemplan
# section 6), since these are research reports/lineage records rather than pipeline data tiers.
REPORTS_ROOT = PROJECT_ROOT / "reports"

# Permanent (FR-B/FR-F): genuinely historical funding-rate events (Milestone 7), fetched from
# Binance's public funding-rate history endpoint - small (one row per ~8h), content-addressed
# and atomically published like every other artifact in this project.
FUNDING_ROOT = DATA_DIR / "funding"
