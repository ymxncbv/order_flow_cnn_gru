"""Shared torch training loop (systemplan.txt 20.1-20.3), used by both Milestone 5's neural
baselines (one_candle_mlp/cnn) and Milestone 6's CNNGRUTrainer - one implementation of
"fit on `fit`, early-stop and reduce LR on `inner_calibration` loss, clip gradients" rather
than two that could silently diverge on the FR-D discipline (outer_evaluation never touched
here, not even to peek).

Model-agnostic: model(scalar_batch, footprint_batch) -> logits is the only contract, so the
same loop trains a single-candle MLP/CNN ([B, num_scalars]/[B, C, K] inputs) and the CNN-GRU
([B, T, num_scalars]/[B, T, C, K] inputs) without caring about the extra time dimension.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn


def derived_seed(seed: int, name: str) -> int:
    """Deterministic, name-specific seed derived from a run's base seed - stable across
    processes/platforms (unlike Python's randomized str hash), so re-running the exact same
    experiment always initializes each named model identically, and different models/loss
    variants trained under the "same" nominal seed never accidentally share initialization."""
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2 ** 31 - 1)


def select_device() -> torch.device:
    """FR-C's GPU resource class: use CUDA whenever it's actually available, CPU otherwise.
    This environment has no GPU, so every run here resolves to CPU - but the selection is
    real, not hardcoded, so the exact same code path runs on GPU wherever one exists."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_logits(model: nn.Module, x_scalar: np.ndarray, x_footprint: np.ndarray, *,
                    device: torch.device | None = None, batch_size: int = 512) -> np.ndarray:
    """Batched inference (never one giant forward pass, which would be the first thing to
    blow out GPU memory on a real deployment): moves the model to `device`, iterates in
    chunks under no_grad, and always returns a plain CPU numpy array via
    .detach().cpu().numpy() - calling .numpy() directly on a CUDA tensor raises, so this is
    the one place that boundary is crossed correctly for every caller."""
    device = device or torch.device("cpu")
    model = model.to(device)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x_scalar), batch_size):
            end = start + batch_size
            scalar_t = torch.tensor(x_scalar[start:end], dtype=torch.float32, device=device)
            footprint_t = torch.tensor(x_footprint[start:end], dtype=torch.float32, device=device)
            logits = model(scalar_t, footprint_t)
            outputs.append(logits.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def train_classifier(
    model: nn.Module, x_scalar_fit: np.ndarray, x_footprint_fit: np.ndarray, y_fit: np.ndarray,
    x_scalar_inner: np.ndarray, x_footprint_inner: np.ndarray, y_inner: np.ndarray, *,
    learning_rate: float, weight_decay: float, maximum_epochs: int, early_stopping_patience: int,
    lr_reduce_factor: float, lr_reduce_patience: int, gradient_clip_norm: float,
    effective_batch_size: int, seed: int, class_weights: np.ndarray | None = None,
    device: torch.device | None = None, mixed_precision: bool = False,
) -> tuple[nn.Module, list[dict], int, bool]:
    """Fits on `fit`, early-stops and reduces LR on plateau using `inner_calibration` loss only
    (FR-D) - outer_evaluation is not visible to this function at all, by construction (its
    arrays are never passed in). `device` defaults to CPU via select_device() semantics if not
    given. Mixed precision (config's training.mixed_precision) is only ever actually used when
    `device` is CUDA - torch.autocast + GradScaler are applied for real in that case; on CPU
    it is explicitly a documented no-op, never a silent pretend-implementation, and the actual
    outcome is returned as `mixed_precision_used` so callers can record what really happened
    rather than just what was requested. Returns (model_with_best_epoch_weights_loaded,
    per_epoch_history, best_epoch, mixed_precision_used)."""
    device = device or torch.device("cpu")
    use_amp = bool(mixed_precision and device.type == "cuda")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=lr_reduce_factor, patience=lr_reduce_patience)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weight_t = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=weight_t)

    scalar_fit_t = torch.tensor(x_scalar_fit, dtype=torch.float32, device=device)
    footprint_fit_t = torch.tensor(x_footprint_fit, dtype=torch.float32, device=device)
    y_fit_t = torch.tensor(y_fit.astype(np.int64), dtype=torch.long, device=device)
    scalar_inner_t = torch.tensor(x_scalar_inner, dtype=torch.float32, device=device)
    footprint_inner_t = torch.tensor(x_footprint_inner, dtype=torch.float32, device=device)
    y_inner_t = torch.tensor(y_inner.astype(np.int64), dtype=torch.long, device=device)

    n_fit = len(y_fit)
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    epochs_since_improve = 0
    history: list[dict] = []

    for epoch in range(1, maximum_epochs + 1):
        model.train()
        perm = rng.permutation(n_fit)
        epoch_losses = []
        for start in range(0, n_fit, effective_batch_size):
            batch_idx = perm[start:start + effective_batch_size]
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(scalar_fit_t[batch_idx], footprint_fit_t[batch_idx])
                loss = loss_fn(logits, y_fit_t[batch_idx])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(float(loss.item()))
        training_loss = float(np.mean(epoch_losses))

        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
            inner_logits = model(scalar_inner_t, footprint_inner_t)
            inner_loss = float(loss_fn(inner_logits, y_inner_t).item())
        scheduler.step(inner_loss)

        history.append({"epoch": epoch, "training_loss": training_loss,
                         "inner_calibration_loss": inner_loss,
                         "learning_rate": optimizer.param_groups[0]["lr"]})

        if inner_loss < best_loss - 1e-6:
            best_loss = inner_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= early_stopping_patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch, use_amp
