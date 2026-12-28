"""Three stylized monotone implicit equilibria in distinct physical domains."""

from __future__ import annotations

import numpy as np
from scipy.optimize import root


def grid_incidence(side: int) -> tuple[np.ndarray, np.ndarray]:
    edges, groups = [], []
    half = side // 2
    for row in range(side):
        for col in range(side):
            tail = row * side + col
            group = 2 * min(row // half, 1) + min(col // half, 1)
            if col + 1 < side:
                edges.append((tail, tail + 1))
                groups.append(group)
            if row + 1 < side:
                edges.append((tail, tail + side))
                groups.append(group)
    incidence = np.zeros((len(edges), side * side), dtype=np.float64)
    for index, (tail, head) in enumerate(edges):
        incidence[index, tail] = 1.0
        incidence[index, head] = -1.0
    return incidence, np.asarray(groups, dtype=int)


def spatial_basis(side: int, count: int) -> np.ndarray:
    axis = np.linspace(0, 1, side)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    modes = []
    for i in range(1, 5):
        for j in range(1, 4):
            modes.append((np.sin(i * np.pi * xx) *
                          np.sin(j * np.pi * yy)).ravel())
            if len(modes) == count:
                matrix = np.stack(modes, axis=1)
                return matrix / np.linalg.norm(matrix, axis=0, keepdims=True)
    raise ValueError("not enough spatial modes")


class MonotoneEquilibrium:
    state_dimension: int
    parameter_dimension: int

    def solve_state(self, parameter: np.ndarray) -> np.ndarray:
        parameter = np.asarray(parameter, dtype=np.float64)
        initial = np.zeros(self.state_dimension)
        initial -= np.linalg.solve(self.state_jacobian(initial, parameter),
                                   self.residual(initial, parameter))
        result = root(lambda state: self.residual(state, parameter), initial,
                      jac=lambda state: self.state_jacobian(state, parameter),
                      method="hybr", options={"xtol": 1e-11})
        state = np.asarray(result.x, dtype=np.float64)
        error = float(np.max(np.abs(self.residual(state, parameter))))
        if not np.isfinite(state).all() or not error < 1e-9:
            raise RuntimeError(f"{self.benchmark_id} equilibrium failed: {error}")
        return state

    def solve_states(self, parameters: np.ndarray) -> np.ndarray:
        return np.stack([self.solve_state(parameter) for parameter in parameters])


class ReactionNetwork8(MonotoneEquilibrium):
    """Eight mixed compartments with diffusive exchange and nonlinear reaction."""

    benchmark_id = "reaction_network_8"
    state_dimension = 8
    parameter_dimension = 10

    def __init__(self):
        incidence = np.zeros((8, 8))
        for i in range(8):
            incidence[i, i] = 1.0
            incidence[i, (i + 1) % 8] = -1.0
        self.laplacian = incidence.T @ incidence
        self.feed = np.zeros((8, 6))
        for col, node in enumerate((0, 1, 3, 4, 6, 7)):
            self.feed[node, col] = 1.0
        self.groups = np.arange(8) // 2

    def sample_parameters(self, count: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        feed = rng.normal(0, .12, size=(count, 6))
        regime = rng.integers(0, 3, size=count)
        feed[np.arange(count), 2 * regime] += rng.choice((-.55, .55), size=count)
        feed[np.arange(count), 2 * regime + 1] += rng.choice((-.25, .25), size=count)
        rates = rng.normal(0, .13, size=(count, 4))
        rates[np.arange(count), rng.integers(0, 4, size=count)] += rng.choice(
            (-.55, .55), size=count)
        return np.concatenate((feed, rates), axis=1)

    def _rates(self, parameter: np.ndarray) -> np.ndarray:
        return .45 * np.exp(parameter[6:][self.groups])

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        return (.18 * self.laplacian @ state + .32 * state +
                self._rates(parameter) * np.sinh(state) - self.feed @ parameter[:6])

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        return (.18 * self.laplacian +
                np.diag(.32 + self._rates(parameter) * np.cosh(state)))

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((8, 10))
        jacobian[:, :6] = -self.feed
        local = self._rates(parameter) * np.sinh(state)
        for group in range(4):
            jacobian[:, 6 + group] = local * (self.groups == group)
        return jacobian


class ElasticMembrane5x5(MonotoneEquilibrium):
    """Nonlinear spring membrane with four spatial stiffness regions."""

    benchmark_id = "elastic_membrane_5x5"
    state_dimension = 25
    parameter_dimension = 12

    def __init__(self):
        self.incidence, self.groups = grid_incidence(5)
        self.load_basis = spatial_basis(5, 8)

    def sample_parameters(self, count: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        loads = rng.normal(0, .08, size=(count, 8))
        regime = rng.integers(0, 8, size=count)
        loads[np.arange(count), regime] += rng.choice((-.9, .9), size=count)
        stiffness = rng.normal(0, .13, size=(count, 4))
        stiffness[np.arange(count), rng.integers(0, 4, size=count)] += rng.choice(
            (-.65, .65), size=count)
        return np.concatenate((loads, stiffness), axis=1)

    def _stiffness(self, parameter: np.ndarray) -> np.ndarray:
        return .28 * np.exp(parameter[8:][self.groups])

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        drop = self.incidence @ state
        force = self._stiffness(parameter) * (drop + .18 * drop**3)
        return (self.incidence.T @ force + .55 * state + .08 * state**3 -
                self.load_basis @ parameter[:8])

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        drop = self.incidence @ state
        weights = self._stiffness(parameter) * (1.0 + .54 * drop**2)
        return ((self.incidence.T * weights) @ self.incidence +
                np.diag(.55 + .24 * state**2))

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((25, 12))
        jacobian[:, :8] = -self.load_basis
        drop = self.incidence @ state
        force = self._stiffness(parameter) * (drop + .18 * drop**3)
        for group in range(4):
            jacobian[:, 8 + group] = self.incidence.T @ (
                force * (self.groups == group))
        return jacobian


class PoissonBoltzmann6x6(MonotoneEquilibrium):
    """Charge-driven electrostatic grid with variable dielectric regions."""

    benchmark_id = "poisson_boltzmann_6x6"
    state_dimension = 36
    parameter_dimension = 14

    def __init__(self):
        self.incidence, self.groups = grid_incidence(6)
        self.charge_basis = spatial_basis(6, 10)

    def sample_parameters(self, count: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        charge = rng.normal(0, .06, size=(count, 10))
        regime = rng.integers(0, 10, size=count)
        charge[np.arange(count), regime] += rng.choice((-.75, .75), size=count)
        dielectric = rng.normal(0, .14, size=(count, 4))
        dielectric[np.arange(count), rng.integers(0, 4, size=count)] += rng.choice(
            (-.7, .7), size=count)
        return np.concatenate((charge, dielectric), axis=1)

    def _dielectric(self, parameter: np.ndarray) -> np.ndarray:
        return .16 * np.exp(parameter[10:][self.groups])

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        drop = self.incidence @ state
        return (self.incidence.T @ (self._dielectric(parameter) * drop) +
                .6 * np.sinh(state) + .06 * state**3 -
                self.charge_basis @ parameter[:10])

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        weights = self._dielectric(parameter)
        return ((self.incidence.T * weights) @ self.incidence +
                np.diag(.6 * np.cosh(state) + .18 * state**2))

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((36, 14))
        jacobian[:, :10] = -self.charge_basis
        drop = self.incidence @ state
        flux = self._dielectric(parameter) * drop
        for group in range(4):
            jacobian[:, 10 + group] = self.incidence.T @ (
                flux * (self.groups == group))
        return jacobian


SYSTEMS = {
    "reaction_network_8": ReactionNetwork8,
    "elastic_membrane_5x5": ElasticMembrane5x5,
    "poisson_boltzmann_6x6": PoissonBoltzmann6x6,
}


def load_system(name: str) -> MonotoneEquilibrium:
    return SYSTEMS[name]()
