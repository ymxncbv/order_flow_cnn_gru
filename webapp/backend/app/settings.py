from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    project_root: Path = PROJECT_ROOT
    orchestration_dir: Path = PROJECT_ROOT / "data" / "orchestration"
    app_db_path: Path = PROJECT_ROOT / "data" / "orchestration" / "app.db"
    huey_db_path: Path = PROJECT_ROOT / "data" / "orchestration" / "huey.db"
    log_dir: Path = PROJECT_ROOT / "data" / "orchestration" / "logs"
    scratch_dir: Path = PROJECT_ROOT / "data" / "scratch"

    # FR-C: resource-class concurrency limits (single local machine).
    resource_limits: dict[str, int] = {"IO": 1, "CPU": 1, "GPU": 1, "LIVE": 1}

    # A RUNNING job whose heartbeat is older than this is considered STALE on reconciliation.
    # Long-running tasks (e.g. ingest_month_task) run a HeartbeatPinger thread every 5s, so 60s
    # leaves a comfortable margin against transient scheduling delays without masking a real
    # crash for long.
    heartbeat_stale_seconds: int = 60
    heartbeat_interval_seconds: int = 5

    # FR-B: storage budget / disk hard-stop defaults (overridable via config/base.yaml storage section).
    storage_budget_gb: float = 200.0
    safety_reserve_gb: float = 10.0

    # Bound to all interfaces so the app is reachable from other machines on the network.
    # There is no authentication in front of this API - anyone who can reach this host/port
    # can submit/cancel jobs, edit/commit configs, and run storage cleanup.
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_prefix": "RNNOF_"}


settings = Settings()
settings.orchestration_dir.mkdir(parents=True, exist_ok=True)
settings.log_dir.mkdir(parents=True, exist_ok=True)
settings.scratch_dir.mkdir(parents=True, exist_ok=True)
