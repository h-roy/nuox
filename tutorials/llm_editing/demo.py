"""Exact trained-matrix checkpoints for the interactive Qwen demonstration."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from tutorials._support import load_checkpoint, provenance, save_checkpoint

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _original_sha256(editor):
    original = np.ascontiguousarray(editor["theta0"], dtype=np.float32)
    return hashlib.sha256(original.tobytes()).hexdigest()


def _identity(editor, edit):
    return {
        "tutorial": "llm_editing",
        "model": MODEL,
        "model_revision": editor["revision"],
        "layer": int(editor["layer"]),
        "shape": list(editor["shape"]),
        "original_sha256": _original_sha256(editor),
        "edit": dict(edit),
    }


def load_edit(directory, editor, edit):
    """Load a matching full edited matrix, never a reconstructed low-rank edit."""
    try:
        arrays, manifest = load_checkpoint(directory, expected=_identity(editor, edit))
    except (ValueError, FileNotFoundError) as exc:
        raise ValueError(
            "The demo checkpoint must match the model and edit settings. "
            "Restore the supplied settings, or set MODE='train' to learn a new edit. "
            "New probe questions do not require retraining."
        ) from exc
    theta, direction = arrays["theta"], arrays["u"]
    if theta.shape != (int(np.prod(editor["shape"])),) or theta.dtype != np.float32:
        raise ValueError("The edited matrix must be a flat float32 array matching the model.")
    if direction.shape != (editor["shape"][0],) or direction.dtype != np.float32:
        raise ValueError("The subject direction does not match the edited matrix.")
    history = np.asarray(manifest["history"], dtype=float)
    if history.ndim != 2 or history.shape[1] != 3 or not np.isfinite(history).all():
        raise ValueError("The checkpoint is missing a finite step/loss/constraint history.")
    if int(history[-1, 0]) != manifest["metadata"]["training"]["steps"]:
        raise ValueError("The recorded edit did not complete its declared training schedule.")
    return theta, direction, history.tolist(), manifest


def save_edit(directory, editor, theta, direction, history, *, edit, training, seconds):
    """Save the actual trained weights and history after a complete finite run."""
    history = np.asarray(history, dtype=float)
    if history.ndim != 2 or history.shape[1] != 3 or not np.isfinite(history).all():
        raise ValueError("Training history must contain finite step/loss/constraint rows.")
    if int(history[-1, 0]) != training["steps"]:
        raise ValueError("Only a completed training run can be exported as a demo.")
    metadata = {
        **_identity(editor, edit),
        "parameter_path": ["model", "layers", int(editor["layer"]), "mlp", "down_proj", "kernel"],
        "training": dict(training),
        "training_seconds": float(seconds),
        "metrics": {"answer_nll": float(history[-1, 1]), "constraint_max": float(history[-1, 2])},
        "provenance": provenance(),
    }
    save_checkpoint(
        Path(directory),
        {"theta": np.asarray(theta, dtype=np.float32), "u": np.asarray(direction, dtype=np.float32)},
        metadata=metadata,
        history=history.tolist(),
    )
    return Path(directory)
