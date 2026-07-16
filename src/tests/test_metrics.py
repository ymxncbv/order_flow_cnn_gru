import numpy as np

from src.models.metrics import compute_classification_metrics

CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]


def test_perfect_predictions_yield_ideal_metrics():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_proba = np.eye(3)[y_true]
    m = compute_classification_metrics(y_true, y_proba, CLASS_ORDER)
    assert m.accuracy == 1.0
    assert m.balanced_accuracy == 1.0
    assert m.macro_f1 == 1.0
    assert m.brier_score == 0.0
    assert m.expected_calibration_error == 0.0
    assert m.multiclass_log_loss < 1e-10
    assert m.confusion_matrix == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_hand_computed_brier_and_accuracy():
    # 2 samples: true=DOWN with p=[0.5,0.3,0.2]; true=UP with p=[0.2,0.2,0.6]
    y_true = np.array([0, 2])
    y_proba = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]])
    m = compute_classification_metrics(y_true, y_proba, CLASS_ORDER)
    # argmax matches truth both times -> accuracy 1.0
    assert m.accuracy == 1.0
    # Brier = mean_i sum_k (p_ik - onehot_ik)^2
    expected_brier = np.mean([
        (0.5 - 1) ** 2 + 0.3 ** 2 + 0.2 ** 2,
        0.2 ** 2 + 0.2 ** 2 + (0.6 - 1) ** 2,
    ])
    assert np.isclose(m.brier_score, expected_brier)


def test_majority_class_baseline_style_prediction_gives_expected_accuracy():
    # Constant prediction of class 1 for a set with a known class-1 frequency.
    y_true = np.array([1, 1, 1, 0, 2, 1, 1])
    proba = np.tile(np.array([0.0, 1.0, 0.0]), (len(y_true), 1))
    m = compute_classification_metrics(y_true, proba, CLASS_ORDER)
    expected_accuracy = np.mean(y_true == 1)
    assert np.isclose(m.accuracy, expected_accuracy)


def test_missing_class_in_slice_reports_nan_auc_not_a_crash():
    y_true = np.array([1, 1, 1, 1])  # only NEUTRAL present
    proba = np.tile(np.array([0.1, 0.8, 0.1]), (4, 1))
    m = compute_classification_metrics(y_true, proba, CLASS_ORDER)
    assert np.isnan(m.per_class_roc_auc_ovr["DOWN"])
    assert np.isnan(m.per_class_roc_auc_ovr["UP"])


def test_ece_zero_when_confidence_matches_accuracy_exactly():
    # 10 samples all predicted class 0 with confidence 0.7; 7/10 correct -> ece ~ 0
    y_true = np.array([0] * 7 + [1] * 3)
    proba = np.tile(np.array([0.7, 0.2, 0.1]), (10, 1))
    m = compute_classification_metrics(y_true, proba, CLASS_ORDER, n_calibration_bins=1)
    assert np.isclose(m.expected_calibration_error, abs(0.7 - 0.7), atol=1e-9)
