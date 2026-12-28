"""Monotone nonlinear resistor network with variable conductance regimes."""

from __future__ import annotations

import numpy as np


class NonlinearResistorNetwork:
    """A 4x4 circuit whose 12 controls set injections and edge conductances.

    The edge law is I_e = g_e sinh(v_head-v_tail). The positive ground
    conductance makes the equilibrium unique for every sampled control.
    """

    benchmark_id = "nonlinear_resistor_4x4"

    def __init__(self) -> None:
        self.side = 4
        self.state_dimension = 16
        self.parameter_dimension = 12
        edges = []
        groups = []
        for row in range(self.side):
            for col in range(self.side):
                node = row * self.side + col
                if col + 1 < self.side:
                    edges.append((node, node + 1))
                    groups.append(row // 2)
                if row + 1 < self.side:
                    edges.append((node, node + self.side))
                    groups.append(2 + col // 2)
        self.incidence = np.zeros((len(edges), self.state_dimension))
        for index, (tail, head) in enumerate(edges):
            self.incidence[index, tail] = 1.0
            self.incidence[index, head] = -1.0
        self.edge_groups = np.asarray(groups, dtype=int)
        self.injection = np.zeros((self.state_dimension, 8))
        ports = (0, 2, 5, 7, 8, 10, 13, 15)
        for col, node in enumerate(ports):
            self.injection[node, col] = 1.0

    def sample_parameters(self, count: int, seed: int = 2025) -> np.ndarray:
        rng = np.random.default_rng(seed)
        injection = rng.normal(0.0, 0.27, size=(count, 8))
        regime = rng.integers(0, 4, size=count)
        conductance = rng.normal(0.0, 0.12, size=(count, 4))
        conductance[np.arange(count), regime] += rng.choice((-0.4, 0.4), size=count)
        return np.concatenate((injection, conductance), axis=1)

    def _conductance(self, parameter: np.ndarray) -> np.ndarray:
        return 0.35 * np.exp(parameter[8:][self.edge_groups])

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        state, parameter = np.asarray(state), np.asarray(parameter)
        edge_drop = self.incidence @ state
        edge_current = self._conductance(parameter) * np.sinh(edge_drop)
        ground_current = 0.4 * state + 0.08 * np.sinh(state)
        return self.incidence.T @ edge_current + ground_current - self.injection @ parameter[:8]

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        state, parameter = np.asarray(state), np.asarray(parameter)
        weights = self._conductance(parameter) * np.cosh(self.incidence @ state)
        return ((self.incidence.T * weights) @ self.incidence +
                np.diag(0.4 + 0.08 * np.cosh(state)))

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((self.state_dimension, self.parameter_dimension))
        jacobian[:, :8] = -self.injection
        edge_current = self._conductance(parameter) * np.sinh(self.incidence @ state)
        for group in range(4):
            jacobian[:, 8 + group] = self.incidence.T @ (
                edge_current * (self.edge_groups == group))
        return jacobian

    def solve_state(self, parameter: np.ndarray, *, tolerance: float = 1e-10,
                    max_iterations: int = 30) -> np.ndarray:
        state = np.zeros(self.state_dimension)
        for _ in range(max_iterations):
            residual = self.residual(state, parameter)
            if np.max(np.abs(residual)) < tolerance:
                return state
            delta = np.linalg.solve(self.state_jacobian(state, parameter), residual)
            step = 1.0
            while step >= 2.0 ** -16:
                candidate = state - step * delta
                if np.max(np.abs(self.residual(candidate, parameter))) < np.max(np.abs(residual)):
                    state = candidate
                    break
                step *= 0.5
            else:
                raise RuntimeError("Resistor Newton line search failed")
        raise RuntimeError("Resistor Newton solver did not converge")

    def solve_states(self, parameters: np.ndarray) -> np.ndarray:
        return np.stack([self.solve_state(parameter) for parameter in parameters])
