import numpy as np
import pytest

from src.models.class_weights import MAX_WEIGHT, compute_class_weights


def test_balanced_classes_get_equal_weight():
    y = np.array([0, 1, 2] * 10)
    w = compute_class_weights(y, n_classes=3)
    assert np.allclose(w, 1.0)


def test_rare_class_gets_higher_weight():
    # class 1 is the overwhelming majority -> classes 0 and 2 should get weight > 1
    y = np.array([1] * 90 + [0] * 5 + [2] * 5)
    w = compute_class_weights(y, n_classes=3)
    assert w[0] > w[1]
    assert w[2] > w[1]


def test_weight_cap_enforced():
    # extreme imbalance would blow raw_weight past 3.0 without the cap
    y = np.array([0] * 998 + [1] * 1 + [2] * 1)
    w = compute_class_weights(y, n_classes=3)
    assert np.all(w <= MAX_WEIGHT + 1e-9)


def test_renormalized_after_capping_mean_is_one():
    y = np.array([0] * 998 + [1] * 1 + [2] * 1)
    w = compute_class_weights(y, n_classes=3)
    assert w.mean() == pytest.approx(1.0)


def test_absent_class_raises():
    y = np.array([0, 0, 1, 1])  # class 2 never appears
    with pytest.raises(ValueError):
        compute_class_weights(y, n_classes=3)


def test_empty_input_raises():
    with pytest.raises(ValueError):
        compute_class_weights(np.array([], dtype=np.int64), n_classes=3)
