"""ArchiveDownloader + ArchiveChecksumValidator (systemplan.txt sections 4.1, 7).

Downloads the monthly ZIP and its .CHECKSUM file into a scratch path and verifies the ZIP's
SHA256 against the official checksum before anything downstream is allowed to touch it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from src.common.hashing import file_sha256

ARCHIVE_BASE_URL = "https://data.binance.vision/data/futures/um/monthly/aggTrades"


class ChecksumMismatchError(RuntimeError):
    pass


class DownloadError(RuntimeError):
    pass


def archive_filename(symbol: str, year: int, month: int) -> str:
    return f"{symbol}-aggTrades-{year:04d}-{month:02d}.zip"


def zip_url(symbol: str, year: int, month: int) -> str:
    filename = archive_filename(symbol, year, month)
    return f"{ARCHIVE_BASE_URL}/{symbol}/{filename}"


def checksum_url(symbol: str, year: int, month: int) -> str:
    return zip_url(symbol, year, month) + ".CHECKSUM"


def head_content_length(url: str, timeout: float = 15.0) -> int | None:
    resp = requests.head(url, timeout=timeout, allow_redirects=True)
    resp.raise_for_status()
    length = resp.headers.get("Content-Length")
    return int(length) if length is not None else None


def parse_checksum_text(text: str, expected_filename: str) -> str:
    """Binance .CHECKSUM format: '<sha256>  <filename>'."""
    match = re.match(r"^([0-9a-fA-F]{64})\s+(\S+)$", text.strip())
    if not match:
        raise ChecksumMismatchError(f"unrecognized checksum file format: {text!r}")
    sha256_hex, filename = match.group(1).lower(), match.group(2)
    if filename != expected_filename:
        raise ChecksumMismatchError(
            f"checksum file names {filename!r}, expected {expected_filename!r}"
        )
    return sha256_hex


@dataclass
class DownloadedArchive:
    zip_path: Path
    expected_sha256: str
    actual_sha256: str
    checksum_valid: bool
    file_size_bytes: int


def download_file(url: str, dest_path: Path, timeout: float = 30.0,
                   progress_cb: Callable[[int, int | None], None] | None = None,
                   should_abort: Callable[[], bool] | None = None,
                   chunk_size: int = 1 << 20) -> int:
    """Streams url to dest_path. progress_cb(bytes_downloaded, total_bytes_or_None) is called
    after each chunk. should_abort() is polled between chunks so a job can be cancelled
    mid-download without waiting for the whole file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total is not None else None
        downloaded = 0
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if should_abort is not None and should_abort():
                    f.close()
                    tmp_path.unlink(missing_ok=True)
                    raise DownloadError("download aborted (cancellation requested)")
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes)
        tmp_path.replace(dest_path)
        return downloaded


def download_and_verify(symbol: str, year: int, month: int, scratch_dir: Path,
                         progress_cb: Callable[[int, int | None], None] | None = None,
                         should_abort: Callable[[], bool] | None = None) -> DownloadedArchive:
    filename = archive_filename(symbol, year, month)
    zip_dest = scratch_dir / filename

    checksum_resp = requests.get(checksum_url(symbol, year, month), timeout=15.0)
    checksum_resp.raise_for_status()
    expected_sha256 = parse_checksum_text(checksum_resp.text, filename)

    file_size = download_file(
        zip_url(symbol, year, month), zip_dest,
        progress_cb=progress_cb, should_abort=should_abort,
    )

    actual_sha256 = file_sha256(str(zip_dest))
    checksum_valid = actual_sha256 == expected_sha256
    if not checksum_valid:
        # FR-A: a file with an invalid checksum must never enter Bronze. Left in place for
        # diagnosis - the caller decides whether/when to delete it.
        raise ChecksumMismatchError(
            f"{filename}: expected sha256 {expected_sha256}, got {actual_sha256}"
        )

    return DownloadedArchive(
        zip_path=zip_dest,
        expected_sha256=expected_sha256,
        actual_sha256=actual_sha256,
        checksum_valid=checksum_valid,
        file_size_bytes=file_size,
    )
