"""Focused regression tests for edge cases found during repository audit."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.ensemble.model import EnsembleModel
from src.noise.noise_models import add_gaussian_noise
from src.physics.fem_model import FEMModelConfig


class _ConstantMember(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def predict(self, theta: torch.Tensor) -> torch.Tensor:
        batch = theta.shape[0] if theta.ndim == 2 else 1
        return torch.full((batch, 3), self.value, dtype=theta.dtype)


def test_single_member_ensemble_has_zero_finite_spread() -> None:
    ensemble = EnsembleModel([_ConstantMember(1.0)])
    mean, spread = ensemble.predict(torch.zeros(4))

    assert torch.equal(mean, torch.ones(3))
    assert torch.equal(spread, torch.zeros(3))


def test_fem_measurement_counts_follow_electrode_count() -> None:
    config = FEMModelConfig(n_elec=4)

    assert config.n_stim == 6
    assert config.n_meas == 24
    assert config.measurement_matrix().shape == (4, 4)


@pytest.mark.parametrize("noise_fraction", [-0.1, np.nan, np.inf])
def test_noise_rejects_invalid_fraction(noise_fraction: float) -> None:
    with pytest.raises(ValueError, match="noise_fraction"):
        add_gaussian_noise(np.ones(3), noise_fraction)


def test_noise_rejects_nonfinite_voltage() -> None:
    with pytest.raises(ValueError, match="voltage"):
        add_gaussian_noise(np.array([1.0, np.nan]), 0.01)
