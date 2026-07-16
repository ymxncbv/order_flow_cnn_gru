"""Tiny shared helper for capturing the current git commit in reproducibility/provenance
records (systemplan.txt 20.6, FR-E's study-generation record) - promoted out of
src.models.cnn_gru_trainer (which used a private, module-local copy) so src.final_test.freeze
can use the exact same logic without duplicating it.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                 cwd=str(Path(__file__).resolve().parents[2]), timeout=5)
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None
