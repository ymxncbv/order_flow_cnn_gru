from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


class JobLogger:
    """Append-only JSONL log file per job (FR-C: logs live on disk, not as a growing SQLite text field)."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, level: str, message: str, **fields: Any) -> None:
        record = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "level": level,
            "message": message,
            **fields,
        }
        with self.log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def info(self, message: str, **fields: Any) -> None:
        self.write("info", message, **fields)

    def error(self, message: str, **fields: Any) -> None:
        self.write("error", message, **fields)


def tail_jsonl(log_path: str | Path, n: int = 200) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()[-n:]
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
