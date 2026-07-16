import json
from unittest import mock

import pytest

from src.funding.downloader import FundingDownloadError, RawFundingRow, download_funding_history
from src.funding.manifest import (
    FundingArtifactValidationError,
    InsufficientFundingCoverageError,
    build_funding_history,
    funding_artifact_dir,
    list_funding_manifests,
    load_funding_rates_covering,
)
from src.funding.normalizer import FundingNormalizationError, normalize_funding_rows


class _FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, pages):
        self.pages = pages  # list of lists of raw dicts, one per expected call
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        page = self.pages[self.calls] if self.calls < len(self.pages) else []
        self.calls += 1
        return _FakeResponse(200, payload=page)


def _raw(symbol, t, rate, mark=None):
    return {"symbol": symbol, "fundingTime": t, "fundingRate": rate, "markPrice": mark}


# ------------------------------- downloader -------------------------------------------------

def test_download_paginates_until_short_page():
    page1 = [_raw("BTCUSDT", 1000 + i, "0.0001") for i in range(1000)]
    page2 = [_raw("BTCUSDT", 2000, "0.0002")]
    session = _FakeSession([page1, page2])
    rows = download_funding_history("BTCUSDT", 0, 3000, session=session)
    assert len(rows) == 1001
    assert session.calls == 2


def test_download_stops_at_short_first_page():
    page1 = [_raw("BTCUSDT", 1000, "0.0001")]
    session = _FakeSession([page1])
    rows = download_funding_history("BTCUSDT", 0, 3000, session=session)
    assert len(rows) == 1
    assert session.calls == 1


def test_download_raises_on_non_200():
    class _ErrSession:
        def get(self, url, params=None, timeout=None):
            return _FakeResponse(500, text="server error")
    with pytest.raises(FundingDownloadError):
        download_funding_history("BTCUSDT", 0, 1000, session=_ErrSession())


def test_download_raises_on_bad_json():
    class _BadJsonResponse(_FakeResponse):
        def json(self):
            raise ValueError("bad json")

    class _BadSession:
        def get(self, url, params=None, timeout=None):
            return _BadJsonResponse(200)
    with pytest.raises(FundingDownloadError):
        download_funding_history("BTCUSDT", 0, 1000, session=_BadSession())


# ------------------------------- normalizer -------------------------------------------------

def test_normalize_sorts_and_dedupes():
    rows = [
        RawFundingRow("BTCUSDT", 2000, "0.0002", None),
        RawFundingRow("BTCUSDT", 1000, "0.0001", "50000.0"),
        RawFundingRow("BTCUSDT", 2000, "0.0002", None),  # exact duplicate
    ]
    table = normalize_funding_rows(rows, "BTCUSDT")
    assert table.num_rows == 2
    assert table.column("funding_time_ms").to_pylist() == [1000, 2000]
    assert table.column("mark_price").to_pylist()[0] == pytest.approx(50000.0)


def test_normalize_rejects_mismatched_symbol():
    rows = [RawFundingRow("ETHUSDT", 1000, "0.0001", None)]
    with pytest.raises(FundingNormalizationError):
        normalize_funding_rows(rows, "BTCUSDT")


def test_normalize_rejects_malformed_rate():
    rows = [RawFundingRow("BTCUSDT", 1000, "not-a-number", None)]
    with pytest.raises(FundingNormalizationError):
        normalize_funding_rows(rows, "BTCUSDT")


def test_normalize_empty_list():
    table = normalize_funding_rows([], "BTCUSDT")
    assert table.num_rows == 0


# ------------------------------- manifest / build --------------------------------------------

def _patch_download(monkeypatch, rows):
    monkeypatch.setattr("src.funding.manifest.download_funding_history", lambda *a, **k: rows)


def test_build_funding_history_publishes_and_is_idempotent(tmp_path, monkeypatch):
    rows = [RawFundingRow("BTCUSDT", 1000 + i * 28_800_000, "0.0001", None) for i in range(3)]
    _patch_download(monkeypatch, rows)

    first = build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t1")
    assert not first.reused_existing
    assert first.row_count == 3

    second = build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t2")
    assert second.reused_existing
    assert second.artifact_id == first.artifact_id


def test_build_funding_history_raises_on_insufficient_rows(tmp_path, monkeypatch):
    _patch_download(monkeypatch, [])
    with pytest.raises(InsufficientFundingCoverageError):
        build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t1",
                               minimum_expected_rows=1)


def test_list_funding_manifests_excludes_staging_and_corrupted(tmp_path, monkeypatch):
    rows = [RawFundingRow("BTCUSDT", 28_800_000, "0.0001", None)]
    _patch_download(monkeypatch, rows)
    result = build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t1")

    manifests = list_funding_manifests(tmp_path)
    assert len(manifests) == 1

    # corrupt the published bundle
    final_dir = funding_artifact_dir(tmp_path, "BTCUSDT", result.artifact_id)
    (final_dir / "funding_manifest.json").write_text(json.dumps({**json.loads(
        (final_dir / "funding_manifest.json").read_text()), "row_count": 999}))
    assert list_funding_manifests(tmp_path) == []


def test_load_funding_rates_covering_returns_none_when_uncovered(tmp_path, monkeypatch):
    rows = [RawFundingRow("BTCUSDT", 28_800_000, "0.0001", None)]
    _patch_download(monkeypatch, rows)
    build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t1")
    assert load_funding_rates_covering("BTCUSDT", 0, 100_000_000, funding_root=tmp_path) is not None
    assert load_funding_rates_covering("BTCUSDT", 0, 200_000_000, funding_root=tmp_path) is None


def test_load_funding_rates_covering_filters_to_requested_range(tmp_path, monkeypatch):
    rows = [RawFundingRow("BTCUSDT", 10_000_000, "0.0001", None),
            RawFundingRow("BTCUSDT", 90_000_000, "0.0002", None)]
    _patch_download(monkeypatch, rows)
    build_funding_history("BTCUSDT", 0, 100_000_000, funding_root=tmp_path, run_id="t1")
    table = load_funding_rates_covering("BTCUSDT", 0, 50_000_000, funding_root=tmp_path)
    assert table.num_rows == 1
    assert table.column("funding_time_ms").to_pylist() == [10_000_000]
