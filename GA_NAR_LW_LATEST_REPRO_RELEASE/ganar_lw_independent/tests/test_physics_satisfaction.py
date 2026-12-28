import numpy as np

from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.physics_satisfaction import _heat_residual


def test_exact_heat_fem_residual_matches_registered_states():
    data = load_independent_dataset("nonlinear_heat_fem")
    raw = np.load("data_store/processed/nonlinear_heat_fem/dataset.npz")
    values = []
    for index in data.test[:5]:
        values.append(np.linalg.norm(_heat_residual(raw["z"][index], raw["q"][index])))
    assert max(values) < 1e-8
