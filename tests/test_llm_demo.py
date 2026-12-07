"""Checkpoint compatibility checks without loading the large language model."""

import numpy as np
import pytest

from tutorials.llm_editing import demo


@pytest.fixture
def saved_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "provenance", lambda: {"purpose": "checkpoint unit test"})
    editor = dict(theta0=np.arange(6, dtype=np.float32), shape=(3, 2), layer=20,
                  revision="test-model-revision")
    edit = dict(subject="Eiffel Tower", question="Where is it?", answer="Rome",
                geometry="euclidean", layer=20)
    # Keep an arbitrary full-matrix change: a low-rank reconstruction is not equivalent.
    theta = editor["theta0"] + np.array([0.1, 0.3, 0.2, 0.4, 0.7, 0.8], np.float32)
    direction = np.array([1., 0., 0.], np.float32)
    history = [[0, 3.0, 0.0], [500, 0.001, 0.8]]
    demo.save_edit(tmp_path, editor, theta, direction, history, edit=edit,
                   training={"steps": 500, "lr": 4e-4, "rho": 0.1, "lsmr_maxiter": 64},
                   seconds=1.0)
    return tmp_path, editor, edit, theta, direction, history


def test_exact_full_matrix_and_history_round_trip(saved_edit):
    folder, editor, edit, theta, direction, history = saved_edit
    restored, restored_direction, restored_history, manifest = demo.load_edit(folder, editor, edit)
    np.testing.assert_array_equal(restored, theta)
    np.testing.assert_array_equal(restored_direction, direction)
    assert restored_history == history
    assert manifest["metadata"]["training"]["steps"] == 500


def test_changing_edit_requires_training(saved_edit):
    folder, editor, edit, *_ = saved_edit
    with pytest.raises(ValueError, match="MODE='train'"):
        demo.load_edit(folder, editor, {**edit, "answer": "Athens"})


def test_different_original_weights_are_rejected(saved_edit):
    folder, editor, edit, *_ = saved_edit
    changed = {**editor, "theta0": editor["theta0"] + np.float32(0.01)}
    with pytest.raises(ValueError, match="must match the model"):
        demo.load_edit(folder, changed, edit)


def test_incomplete_training_cannot_be_exported(saved_edit, tmp_path):
    _, editor, edit, theta, direction, _ = saved_edit
    with pytest.raises(ValueError, match="completed training run"):
        demo.save_edit(tmp_path / "incomplete", editor, theta, direction,
                       [[0, 3.0, 0.0], [10, 0.1, 0.001]], edit=edit,
                       training={"steps": 500}, seconds=1.0)
