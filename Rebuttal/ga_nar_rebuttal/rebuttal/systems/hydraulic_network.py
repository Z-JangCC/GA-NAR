"""Nonlinear hydraulic-head equilibrium on a variable-conductance pipe grid."""

from __future__ import annotations

import numpy as np


class HydraulicPipeNetwork:
    """An 8x8 pipe network with 12 injections and four roughness controls."""

    benchmark_id = "hydraulic_pipe_8x8"

    def __init__(self) -> None:
        self.side = 8
        self.state_dimension = 64
        self.parameter_dimension = 16
        edges, groups = [], []
        for row in range(8):
            for col in range(8):
                node = row * 8 + col
                if col + 1 < 8:
                    edges.append((node, node + 1))
                    groups.append(row // 2 % 4)
                if row + 1 < 8:
                    edges.append((node, node + 8))
                    groups.append(col // 2)
        self.incidence = np.zeros((len(edges), 64))
        for index, (tail, head) in enumerate(edges):
            self.incidence[index, tail] = 1.0
            self.incidence[index, head] = -1.0
        self.edge_groups = np.asarray(groups, dtype=int)
        self.pumps = np.zeros((64, 12))
        for col, node in enumerate((0, 5, 9, 14, 20, 27, 36, 43, 49, 54, 58, 63)):
            self.pumps[node, col] = 1.0

    def sample_parameters(self, count: int, seed: int = 2025) -> np.ndarray:
        rng = np.random.default_rng(seed)
        injection = rng.normal(0.0, 0.34, size=(count, 12))
        roughness = rng.normal(0.0, 0.12, size=(count, 4))
        regime = rng.integers(0, 4, size=count)
        roughness[np.arange(count), regime] += rng.choice((-0.42, 0.42), size=count)
        return np.concatenate((injection, roughness), axis=1)

    def _conductance(self, parameter: np.ndarray) -> np.ndarray:
        return 0.3 * np.exp(parameter[12:][self.edge_groups])

    def _edge_flow(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        drop = self.incidence @ state
        return self._conductance(parameter) * drop * np.sqrt(1.0 + (drop / 0.24) ** 2)

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        head = np.asarray(state)
        return (self.incidence.T @ self._edge_flow(head, parameter) +
                0.3 * head + 0.05 * np.tanh(head) -
                self.pumps @ parameter[:12])

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        head = np.asarray(state)
        drop = self.incidence @ head
        scaled = (drop / 0.24) ** 2
        derivative = (self._conductance(parameter) * (1.0 + 2.0 * scaled) /
                      np.sqrt(1.0 + scaled))
        return ((self.incidence.T * derivative) @ self.incidence +
                np.diag(0.3 + 0.05 / np.cosh(head) ** 2))

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        jacobian = np.zeros((self.state_dimension, self.parameter_dimension))
        jacobian[:, :12] = -self.pumps
        flow = self._edge_flow(state, parameter)
        for group in range(4):
            jacobian[:, 12 + group] = self.incidence.T @ (
                flow * (self.edge_groups == group))
        return jacobian

    def solve_state(self, parameter: np.ndarray, *, tolerance: float = 1e-10,
                    max_iterations: int = 35) -> np.ndarray:
        state = np.zeros(self.state_dimension)
        for _ in range(max_iterations):
            residual = self.residual(state, parameter)
            norm = np.max(np.abs(residual))
            if norm < tolerance:
                return state
            delta = np.linalg.solve(self.state_jacobian(state, parameter), residual)
            step = 1.0
            while step >= 2.0 ** -16:
                candidate = state - step * delta
                if np.max(np.abs(self.residual(candidate, parameter))) < norm:
                    state = candidate
                    break
                step *= 0.5
            else:
                raise RuntimeError("Hydraulic Newton line search failed")
        raise RuntimeError("Hydraulic Newton solver did not converge")

    def solve_states(self, parameters: np.ndarray) -> np.ndarray:
        return np.stack([self.solve_state(parameter) for parameter in parameters])
