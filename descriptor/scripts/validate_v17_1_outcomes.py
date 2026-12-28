"""Independent mathematical checks for the GA-NRL V17.1 evidence package."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from implicit_surrogate.core.protocol import active_protocol_id
from implicit_surrogate.pipeline.stages import build_context
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.systems.power_flow import ACPowerFlowSystem, ReducedStateACPowerFlowSystem


class _GenericSystemProxy:
    """Expose a system while deliberately hiding its batch estimator."""

    def __init__(self, wrapped):
        object.__setattr__(self, "_wrapped", wrapped)

    def __getattribute__(self, name):
        if name in {"_wrapped", "__class__", "batch_directional_variation"}:
            if name == "batch_directional_variation":
                raise AttributeError(name)
            return object.__getattribute__(self, name)
        return getattr(object.__getattribute__(self, "_wrapped"), name)


def _synthetic_reference() -> dict[str, float]:
    context = build_context("synthetic", mode="smoke")
    bundle = context.dataset
    count = 2
    directions = context.geometry_directions.unit_directions[:count, :4]
    probes = context.geometry_directions.rademacher_probes[:count, :4]
    stats = bundle.standardization
    kwargs = dict(
        centers_std=bundle.sensitivity.x_std[:count],
        center_states=bundle.sensitivity.z_phys[:count],
        center_parameters=bundle.sensitivity.q_phys[:count],
        input_std=stats.q_std,
        state_std=stats.z_std,
        retained_q_indices=stats.retained_q_indices,
        unit_directions=directions,
        rademacher_probes=probes,
        scales=(0.02,),
        estimator="full_jacobian",
    )
    exact = estimate_directional_variation(context.system, **kwargs)
    generic = estimate_directional_variation(_GenericSystemProxy(context.system), **kwargs)
    difference = np.abs(exact.energies[0.02] - generic.energies[0.02])
    return {
        "formal_full_jacobian_recompute_max_abs_difference": float(np.max(difference)),
        "full_jacobian_frobenius_mean": float(np.mean(exact.energies[0.02])),
        "pairs_checked": int(difference.size),
    }


def _ieee_reference() -> dict[str, float | int | str]:
    canonical = ACPowerFlowSystem()
    reduced = ReducedStateACPowerFlowSystem(canonical)
    try:
        from pypower.api import ppoption, runpf
    except ImportError as exc:  # pragma: no cover - project requires PYPOWER
        raise RuntimeError("PYPOWER is required for the independent IEEE reference") from exc
    payload = {
        "baseMVA": canonical.case.base_mva,
        "bus": canonical.case.bus.copy(),
        "gen": canonical.case.generator.copy(),
        "branch": canonical.case.branch.copy(),
    }
    solved, success = runpf(payload, ppoption(VERBOSE=0, OUT_ALL=0, PF_TOL=1e-12))
    if not success:
        raise RuntimeError("PYPOWER reference solve failed")
    angle = np.deg2rad(solved["bus"][:, 8])
    magnitude = solved["bus"][:, 7]
    reference_state = np.concatenate((angle[canonical.nonreference_bus_indices], magnitude[canonical.pq_bus_indices]))
    max_difference = float(np.max(np.abs(reference_state - canonical.base_state)))
    return {
        "max_abs_state_difference": max_difference,
        "reduced_state_dimension": int(reduced.state_dimension),
        "canonical_state_dimension": int(canonical.state_dimension),
        "removed_state_index": int(reduced.invariant_state_indices[0]),
        "state_definition": reduced.state_definition_id,
    }


def main() -> int:
    os.environ.setdefault("IMPLICIT_SURROGATE_PROTOCOL_ID", "GA-NRL-17.1-RE-FROZEN")
    result_root = Path(os.environ.get("IMPLICIT_SURROGATE_RESULTS_ROOT", "results/v17_1"))
    result_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "study_protocol_id": active_protocol_id(),
        "synthetic_full_jacobian_reference": _synthetic_reference(),
        "ieee118_reference_check": _ieee_reference(),
    }
    path = result_root / "protocol_outcome_validation.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
