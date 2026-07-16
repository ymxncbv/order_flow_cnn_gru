from unittest import mock

import numpy as np
import pytest
from sklearn.metrics import log_loss

from src.models.calibration import TemperatureFitError, apply_temperature, fit_temperature

CLASSES = [0, 1, 2]


def test_temperature_is_positive():
    rng = np.random.default_rng(1)
    logits = rng.normal(scale=5, size=(200, 3))
    labels = rng.integers(0, 3, size=200)
    calib = fit_temperature(logits, labels, n_classes=3)
    assert calib.temperature > 0


def test_scaling_overconfident_logits_reduces_inner_log_loss():
    # Genuine overconfidence: the model's "predicted" class is only right 60% of the time,
    # but it always asserts that class with a huge logit margin (as if certain). Unlike a
    # simple "boost the correct-class logit" setup (which is actually well-calibrated, not
    # overconfident, and optimal T there is < 1), this construction has real accuracy well
    # below the implied confidence - temperature scaling (T > 1) should cool it down and
    # reduce log loss on the same data it was fit on.
    rng = np.random.default_rng(3)
    n = 800
    true_label = rng.integers(0, 3, size=n)
    is_correct = rng.random(n) < 0.6
    other_class = (true_label + 1 + rng.integers(0, 2, size=n)) % 3
    predicted_class = np.where(is_correct, true_label, other_class)

    logits = rng.normal(scale=0.3, size=(n, 3))
    logits[np.arange(n), predicted_class] += 8.0  # confidently asserts predicted_class

    raw_proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    raw_loss = log_loss(true_label, raw_proba, labels=CLASSES)

    calib = fit_temperature(logits, true_label, n_classes=3)
    calibrated = apply_temperature(logits, calib)
    calibrated_loss = log_loss(true_label, calibrated, labels=CLASSES)

    assert calib.temperature > 1.0  # cools down overconfidence
    assert calibrated_loss < raw_loss


def test_deterministic_given_same_inputs():
    rng = np.random.default_rng(9)
    logits = rng.normal(size=(100, 3))
    labels = rng.integers(0, 3, size=100)
    calib_a = fit_temperature(logits, labels, n_classes=3)
    calib_b = fit_temperature(logits, labels, n_classes=3)
    assert calib_a.temperature == pytest.approx(calib_b.temperature)


def test_apply_temperature_rows_sum_to_one():
    rng = np.random.default_rng(5)
    logits = rng.normal(size=(50, 3))
    calib = fit_temperature(logits, rng.integers(0, 3, size=50), n_classes=3)
    proba = apply_temperature(logits, calib)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0)


# ------------------------------- Milestone 6 review fix ---------------------------------

def test_fit_temperature_raises_when_optimizer_reports_failure():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(50, 3))
    labels = rng.integers(0, 3, size=50)

    class _FakeResult:
        success = False
        message = "simulated non-convergence"
        x = 0.0

    with mock.patch("src.models.calibration.minimize_scalar", return_value=_FakeResult()):
        with pytest.raises(TemperatureFitError):
            fit_temperature(logits, labels, n_classes=3)


def test_fit_temperature_raises_on_nonfinite_result():
    rng = np.random.default_rng(4)
    logits = rng.normal(size=(50, 3))
    labels = rng.integers(0, 3, size=50)

    class _FakeResult:
        success = True
        x = float("nan")

    with mock.patch("src.models.calibration.minimize_scalar", return_value=_FakeResult()):
        with pytest.raises(TemperatureFitError):
            fit_temperature(logits, labels, n_classes=3)
