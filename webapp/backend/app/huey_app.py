"""Huey task queue instance, stored in its own SQLite file — deliberately separate from the
application-metadata database (FR-C) so queue bookkeeping and job-state bookkeeping never
contend for the same file/lock.
"""
from __future__ import annotations

from huey import SqliteHuey

from webapp.backend.app.settings import settings

huey = SqliteHuey(filename=str(settings.huey_db_path))
