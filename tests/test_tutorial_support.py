"""Publication checks reject inconsistent notebook runs and damaged reference files."""

import json

import numpy as np
import pytest

from scripts.check_tutorials import check_notebook
from tutorials._support import TutorialSetupError, load_checkpoint, save_checkpoint, setup


def test_reference_round_trip_and_changed_settings(tmp_path):
    weights = np.array([1., 2., 3.], dtype=np.float32)
    save_checkpoint(tmp_path, {"params": weights}, metadata={"seed": 7},
                    history={"loss": [3., 1.]})
    arrays, manifest = load_checkpoint(tmp_path, expected={"seed": 7})
    np.testing.assert_array_equal(arrays["params"], weights)
    assert manifest["history"] == {"loss": [3., 1.]}
    with pytest.raises(ValueError, match="MODE='train'"):
        load_checkpoint(tmp_path, expected={"seed": 8})
    with (tmp_path / "weights.npz").open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        load_checkpoint(tmp_path)


def test_reject_nonfinite_reference_and_wrong_shape(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        save_checkpoint(tmp_path, {"params": [float("nan")]}, metadata={})
    save_checkpoint(tmp_path, {"params": np.zeros(3)}, metadata={})
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["arrays"]["params"]["shape"] = [4]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="shape"):
        load_checkpoint(tmp_path)


def test_publication_rejects_stale_output_after_failure():
    notebook = {"cells": [
        {"cell_type": "code", "source": "train()", "execution_count": 1,
         "outputs": [{"output_type": "error", "ename": "RuntimeError", "evalue": "line search failed"}]},
        {"cell_type": "code", "source": "plot()", "execution_count": None,
         "outputs": [{"output_type": "display_data", "data": {"image/png": "old figure"}}]},
    ]}
    errors = check_notebook(notebook)
    assert any("line search failed" in error for error in errors)
    assert any("sequential execution" in error for error in errors)


def test_publication_rejects_cuda_traceback_stream():
    notebook = {"cells": [{"cell_type": "code", "source": "jax.devices()", "execution_count": 1,
                           "outputs": [{"output_type": "stream", "name": "stderr",
                                        "text": "Jax plugin configuration error"}]}]}
    assert check_notebook(notebook)


def test_local_setup_never_installs_dependencies(monkeypatch):
    monkeypatch.setattr("tutorials._support._version", lambda _: None)
    monkeypatch.setattr("tutorials._support._gpu_available", lambda: False)
    monkeypatch.setattr("tutorials._support._colab", lambda: False)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr("tutorials._support._install", lambda _: pytest.fail("modified the local environment"))
    with pytest.raises(TutorialSetupError, match="fresh virtual environment"):
        setup("beginner")
