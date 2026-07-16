"""Unit tests for the Milestone 8 single-use governance gate (external review's blocking fix):
`_rerun_eligible` in webapp.backend.app.main is the ONLY place eligibility is decided, and it
must be recomputed from the recorded attempt history - never from a human-supplied assertion.
Pure-function tests (no FastAPI TestClient/httpx dependency needed - see the live-server
verification notes elsewhere for the full HTTP-level governance proof).
"""
from webapp.backend.app.main import _rerun_eligible


def _attempt(outcome: str, usable_result: bool, attempt: int = 1) -> dict:
    return {"attempt": attempt, "job_id": "job", "outcome": outcome,
            "usable_result": usable_result, "failure_reason": None, "report_path": None,
            "recorded_at": "2026-01-01T00:00:00+00:00"}


def test_no_attempts_yet_is_eligible():
    assert _rerun_eligible([]) is True


def test_operational_failure_with_no_usable_result_is_eligible():
    assert _rerun_eligible([_attempt("OPERATIONAL_FAILURE", False)]) is True


def test_success_permanently_blocks():
    assert _rerun_eligible([_attempt("SUCCESS", True)]) is False


def test_failure_with_usable_result_permanently_blocks():
    assert _rerun_eligible([_attempt("FAILURE_WITH_USABLE_RESULT", True)]) is False


def test_only_the_most_recent_attempt_matters():
    # An early operational failure followed by a success must still permanently block - the
    # gate looks at attempts[-1], never "was there ever a safe failure in the history".
    attempts = [_attempt("OPERATIONAL_FAILURE", False, attempt=1),
                _attempt("SUCCESS", True, attempt=2)]
    assert _rerun_eligible(attempts) is False


def test_operational_failure_after_a_prior_operational_failure_stays_eligible():
    attempts = [_attempt("OPERATIONAL_FAILURE", False, attempt=1),
                _attempt("OPERATIONAL_FAILURE", False, attempt=2)]
    assert _rerun_eligible(attempts) is True


def test_usable_result_flag_is_authoritative_even_if_outcome_string_is_tampered():
    # Defense in depth: even if some future bug records outcome="OPERATIONAL_FAILURE" but
    # usable_result=True (self-contradictory), the gate must require BOTH conditions, not just
    # the outcome label alone.
    assert _rerun_eligible([_attempt("OPERATIONAL_FAILURE", True)]) is False
