"""Milestone 6 review: device selection, batched GPU-ready inference, and mixed-precision
handling must be real (or an explicit, recorded no-op), not a documented aspiration."""
import numpy as np
import torch
from torch import nn

from src.models.training_loop import predict_logits, select_device, train_classifier


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scalar_linear = nn.Linear(4, 3)
        self.footprint_linear = nn.Linear(4, 3)

    def forward(self, scalar, footprint):
        return self.scalar_linear(scalar) + self.footprint_linear(footprint.flatten(1))


def _tiny_data(n):
    rng = np.random.default_rng(0)
    scalar = rng.normal(size=(n, 4)).astype(np.float32)
    footprint = rng.normal(size=(n, 2, 2)).astype(np.float32)
    label = rng.integers(0, 3, size=n)
    return scalar, footprint, label


def test_select_device_returns_cpu_without_cuda():
    device = select_device()
    if not torch.cuda.is_available():
        assert device.type == "cpu"


def test_predict_logits_batched_matches_full_batch():
    model = _TinyModel()
    scalar, footprint, _ = _tiny_data(37)  # not a multiple of batch_size, forces a partial batch
    full = predict_logits(model, scalar, footprint, batch_size=1000)
    batched = predict_logits(model, scalar, footprint, batch_size=8)
    assert np.allclose(full, batched, atol=1e-6)
    assert isinstance(full, np.ndarray)
    assert full.shape == (37, 3)


def test_predict_logits_returns_plain_cpu_array():
    model = _TinyModel()
    scalar, footprint, _ = _tiny_data(10)
    logits = predict_logits(model, scalar, footprint, device=torch.device("cpu"))
    assert logits.dtype == np.float32 or logits.dtype == np.float64
    assert not isinstance(logits, torch.Tensor)


def test_train_classifier_returns_mixed_precision_used_flag():
    model = _TinyModel()
    scalar_fit, footprint_fit, y_fit = _tiny_data(64)
    scalar_inner, footprint_inner, y_inner = _tiny_data(32)
    _, _, _, used = train_classifier(
        model, scalar_fit, footprint_fit, y_fit, scalar_inner, footprint_inner, y_inner,
        learning_rate=0.01, weight_decay=0.0, maximum_epochs=2, early_stopping_patience=2,
        lr_reduce_factor=0.5, lr_reduce_patience=1, gradient_clip_norm=1.0,
        effective_batch_size=16, seed=1, mixed_precision=True, device=torch.device("cpu"),
    )
    # Requesting mixed precision on CPU must be an explicit no-op, not a silent pretense.
    assert used is False


def test_train_classifier_mixed_precision_false_on_cpu_when_not_requested():
    model = _TinyModel()
    scalar_fit, footprint_fit, y_fit = _tiny_data(64)
    scalar_inner, footprint_inner, y_inner = _tiny_data(32)
    _, _, _, used = train_classifier(
        model, scalar_fit, footprint_fit, y_fit, scalar_inner, footprint_inner, y_inner,
        learning_rate=0.01, weight_decay=0.0, maximum_epochs=2, early_stopping_patience=2,
        lr_reduce_factor=0.5, lr_reduce_patience=1, gradient_clip_norm=1.0,
        effective_batch_size=16, seed=1, mixed_precision=False, device=torch.device("cpu"),
    )
    assert used is False


def test_train_classifier_still_trains_correctly_with_device_param():
    model = _TinyModel()
    scalar_fit, footprint_fit, y_fit = _tiny_data(64)
    scalar_inner, footprint_inner, y_inner = _tiny_data(32)
    trained_model, history, best_epoch, _used = train_classifier(
        model, scalar_fit, footprint_fit, y_fit, scalar_inner, footprint_inner, y_inner,
        learning_rate=0.01, weight_decay=0.0, maximum_epochs=3, early_stopping_patience=3,
        lr_reduce_factor=0.5, lr_reduce_patience=1, gradient_clip_norm=1.0,
        effective_batch_size=16, seed=1, device=torch.device("cpu"),
    )
    assert len(history) >= 1
    assert best_epoch >= 1
    assert next(trained_model.parameters()).device.type == "cpu"
