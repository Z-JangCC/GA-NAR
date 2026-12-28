"""Named prerequisite predicates used by stage runners and reports."""

from __future__ import annotations


def dataset_available(context) -> bool:
    return context.dataset is not None


def geometry_resolved(context) -> bool:
    return context.selected_scale is not None and context.status.get("system_sensitivity") == "RESOLVED"


def activity_resolved(context) -> bool:
    return context.status.get("local_nonlinearity") == "RESOLVED"


def geometry_informed_models_allowed(context) -> bool:
    return geometry_resolved(context) and context.subspace is not None


__all__ = ["dataset_available", "geometry_resolved", "activity_resolved", "geometry_informed_models_allowed"]
