"""The presented PINN references must represent complete, coherent experiments."""

from pathlib import Path

import numpy as np
import pytest

from tutorials._support import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tutorial, parameter_count", [("pinns", 7851), ("pinns_simple", 1185)])
def test_pinn_reference_is_complete_and_finite(tutorial, parameter_count):
    arrays, manifest = load_checkpoint(
        ROOT / "tutorials" / tutorial / "reference", expected={"tutorial": tutorial}
    )
    assert manifest["metadata"]["complete_training_run"] is True
    assert set(arrays) == {"nuox", "penalty"}
    for params in arrays.values():
        assert params.shape == (parameter_count,)
        assert params.dtype == np.float64
    for metrics in manifest["metadata"]["metrics"].values():
        assert all(np.isfinite(value) for value in metrics.values())
    assert not np.array_equal(arrays["nuox"], arrays["penalty"])


def test_original_pinn_has_no_skipped_curriculum_updates():
    _, manifest = load_checkpoint(ROOT / "tutorials/pinns/reference")
    history = manifest["history"]
    curriculum = [row for row in history["NUOX"] if row["phase"] < 3]
    assert len(curriculum) == 258
    assert len(history["Penalty PINN"]) == 330
    assert len(history["NUOX"]) <= 288
    for row in curriculum:
        assert row["accepted"] is True
        # Guard-gradient recovery must preserve the original acceptance rule.
        assert row["merit_after"] < row["merit_before"]
        if row["recovery_kind"] == "damped_guard_merit":
            assert row["recovery_solver_damping"] > 0


def test_simple_pinn_uses_equal_training_budgets():
    _, manifest = load_checkpoint(ROOT / "tutorials/pinns_simple/reference")
    budget = manifest["metadata"]["steps"]
    assert budget == 2000
    for history in manifest["history"].values():
        assert [row["step"] for row in history] == list(range(100, budget + 1, 100))
        assert all(np.isfinite(row["pde_mse"] + row["constraint_rms"]) for row in history)
