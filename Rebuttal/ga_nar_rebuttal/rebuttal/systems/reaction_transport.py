"""Monotone reaction-transport equilibrium with variable kinetic regimes."""

from __future__ import annotations

import numpy as np


class ReactionTransportNetwork:
    """A 5x5 concentration field with saturating local consumption.

    Controls specify eight feed perturbations and four regional reaction rates.
    Positive linear decay and diffusion make the sampled equilibrium unique.
    """

    benchmark_id = "reaction_transport_5x5"

    def __init__(self) -> None:
        self.side = 5
        self.state_dimension = 25
        self.parameter_dimension = 12
        self.decay = 0.35
        self.diffusion = 0.18
        self.half_saturation = 0.3
        self.laplacian = np.zeros((25, 25))
        for row in range(5):
            for col in range(5):
                node = row * 5 + col
                for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < 5 and 0 <= nc < 5:
                        self.laplacian[node, node] += 1
                        self.laplacian[node, nr * 5 + nc] = -1
        self.feed_ports = np.zeros((25, 8))
        for index, node in enumerate((0, 4, 6, 8, 12, 16, 20, 24)):
            self.feed_ports[node, index] = 1.0
        self.regions = np.empty(25, dtype=int)
        for row in range(5):
            for col in range(5):
                self.regions[row * 5 + col] = 2 * int(row >= 3) + int(col >= 3)

    def sample_parameters(self, count: int, seed: int = 2025) -> np.ndarray:
        rng = np.random.default_rng(seed)
        feed = rng.uniform(-0.9, 0.9, size=(count, 8))
        kinetics = rng.normal(0.0, 0.13, size=(count, 4))
        region = rng.integers(0, 4, size=count)
        kinetics[np.arange(count), region] += rng.choice((-0.42, 0.42), size=count)
        return np.concatenate((feed, kinetics), axis=1)

    def _rate(self, parameter: np.ndarray) -> np.ndarray:
        return 0.65 * np.exp(parameter[8:][self.regions])

    def residual(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        concentration = np.asarray(state)
        feed = 0.44 + 0.18 * (self.feed_ports @ parameter[:8])
        consumption = self._rate(parameter) * concentration / (
            self.half_saturation + concentration)
        return (self.decay * concentration + self.diffusion *
                (self.laplacian @ concentration) + consumption - feed)

    def state_jacobian(self, state: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        concentration = np.asarray(state)
        diagonal = (self.decay + self._rate(parameter) * self.half_saturation /
                    (self.half_saturation + concentration) ** 2)
        return self.diffusion * self.laplacian + np.diag(diagonal)

    def parameter_jacobian(self, state: np.ndarray,
                           parameter: np.ndarray) -> np.ndarray:
        concentration = np.asarray(state)
        jacobian = np.zeros((self.state_dimension, self.parameter_dimension))
        jacobian[:, :8] = -0.18 * self.feed_ports
        consumption = self._rate(parameter) * concentration / (
            self.half_saturation + concentration)
        for region in range(4):
            jacobian[:, 8 + region] = consumption * (self.regions == region)
        return jacobian

    def solve_state(self, parameter: np.ndarray, *, tolerance: float = 1e-10,
                    max_iterations: int = 40) -> np.ndarray:
        state = np.full(self.state_dimension, 0.25)
        for _ in range(max_iterations):
            residual = self.residual(state, parameter)
            norm = np.max(np.abs(residual))
            if norm < tolerance:
                return state
            delta = np.linalg.solve(self.state_jacobian(state, parameter), residual)
            step = 1.0
            while step >= 2.0 ** -16:
                candidate = state - step * delta
                if (np.min(candidate) > 0 and
                        np.max(np.abs(self.residual(candidate, parameter))) < norm):
                    state = candidate
                    break
                step *= 0.5
            else:
                raise RuntimeError("Reaction-transport Newton line search failed")
        raise RuntimeError("Reaction-transport Newton solver did not converge")

    def solve_states(self, parameters: np.ndarray) -> np.ndarray:
        return np.stack([self.solve_state(parameter) for parameter in parameters])
