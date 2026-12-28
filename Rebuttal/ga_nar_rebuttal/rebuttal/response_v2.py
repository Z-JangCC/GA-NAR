"""IEEE response scores after train-only removal of a constant state coordinate."""

from __future__ import annotations

import numpy as np

from ganar.sensitivity.implicit_jvp import solution_sensitivity_jvps
from ganar.solvers.continuation import continue_from_center


def standardized_response_v2(system, full_state, q_center, q_scale, reduced_z_scale,
                             retained, direction, h, hutchinson):
    """Differentiate the full physical system, then standardize retained states."""
    z = np.asarray(full_state, dtype=np.float64)
    q = np.asarray(q_center, dtype=np.float64)
    q_scale = np.asarray(q_scale, dtype=np.float64)
    z_scale = np.asarray(reduced_z_scale, dtype=np.float64)
    retained = np.asarray(retained, dtype=int)
    direction = np.asarray(direction, dtype=np.float64)
    hutchinson = np.asarray(hutchinson, dtype=np.float64)
    if (z.shape != (system.state_dimension,) or q.shape != (system.parameter_dimension,)
            or q_scale.shape != q.shape or direction.shape != q.shape
            or z_scale.shape != retained.shape
            or hutchinson.ndim != 2 or hutchinson.shape[1] != len(q)
            or len(np.unique(retained)) != len(retained)
            or np.any(retained < 0) or np.any(retained >= len(z))
            or np.any(~np.isfinite(z_scale)) or np.any(z_scale <= 0)
            or not np.isfinite(h) or h <= 0):
        raise ValueError("inconsistent full-state/reduced-output response inputs")
    plus = q + h * q_scale * direction
    minus = q - h * q_scale * direction
    plus_track, plus_ok, _ = continue_from_center(system, z, q, plus)
    minus_track, minus_ok, _ = continue_from_center(system, z, q, minus)
    if not (plus_ok and minus_ok):
        return None, False
    probes = q_scale * hutchinson
    plus_jvp = solution_sensitivity_jvps(system, plus_track[-1][0], plus, probes)
    minus_jvp = solution_sensitivity_jvps(system, minus_track[-1][0], minus, probes)
    difference = ((plus_jvp[:, retained] - minus_jvp[:, retained]) /
                  (2 * h * z_scale))
    return difference, True


def response_scores_v2(system, full_state, q_center, q_scale, reduced_z_scale,
                       retained, direction, h, hutchinson):
    difference, valid = standardized_response_v2(
        system, full_state, q_center, q_scale, reduced_z_scale, retained,
        direction, h, hutchinson)
    if not valid:
        return None, False
    scores = np.sum(difference**2, axis=-1)
    return scores, bool(np.isfinite(scores).all())
