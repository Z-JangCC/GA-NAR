from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

from .. import __version__
from ..core.protocol import active_protocol, active_protocol_id
from ..core.hashing import sha256_file, stable_json_hash


def run_audit(
    project_root: str | Path = ".",
    *,
    artifact_root: str | Path | None = None,
    results_root: str | Path | None = None,
    paper_root: str | Path | None = None,
    verification_root: str | Path | None = None,
    paper_assets_root: str | Path | None = None,
) -> dict:
    root = Path(project_root)
    artifact_root = Path(artifact_root) if artifact_root is not None else root / "artifacts"
    results_root = Path(results_root) if results_root is not None else root / "results"
    paper_root = Path(paper_root) if paper_root is not None else root / "paper_outputs"
    verification_root = Path(verification_root) if verification_root is not None else root / "verification"
    paper_assets_root = Path(paper_assets_root) if paper_assets_root is not None else root / "paper_assets"
    protocol = active_protocol()
    source_files = [path for path in (root / "src").rglob("*.py") if path.name != "audit.py"]
    source_text = "\n".join(path.read_text(errors="replace") for path in source_files)
    non_random_source_text = "\n".join(path.read_text(errors="replace") for path in source_files if path.name != "random.py")
    formal_payloads = [path for path in (artifact_root / "formal_runs").rglob("*") if path.is_file() and not path.name.endswith(".metadata.json")]
    required_metadata = {"software_version", "study_protocol_id", "git_commit", "configuration_hash", "environment_hash", "benchmark_name", "pipeline_stage", "random_seed", "formal_flag", "input_artifact_hashes", "created_at", "status"}
    formal_metadata_complete = True
    for payload in formal_payloads:
        sidecar = payload.with_suffix(payload.suffix + ".metadata.json")
        if not sidecar.exists():
            formal_metadata_complete = False
            break
        try:
            metadata = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            formal_metadata_complete = False
            break
        if not required_metadata.issubset(metadata):
            formal_metadata_complete = False
            break
    configuration_path = root / "configs" / ("study_protocol_v17_1.yaml" if protocol.revision == "17.1" else "study_protocol.yaml")
    configuration = yaml.safe_load(configuration_path.read_text()) if configuration_path.exists() else {}
    sensitivity_config = configuration.get("sensitivity_analysis", {})
    training_config = configuration.get("surrogate_model", {})
    expected_scales = [0.02, 0.01, 0.005, 0.0025]
    expected_budgets = list(protocol.geometry_pair_budgets)
    expected_formal_seeds = [0, 1, 2]
    validation_path = results_root / "protocol_outcome_validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    hutchinson_check = validation.get(
        "synthetic_hutchinson_explicit_check",
        validation.get("synthetic_full_jacobian_reference", {}),
    )
    reference_check = validation.get("ieee118_reference_check", {})
    system_rows = []
    system_path = results_root / "system_sensitivity.csv"
    if system_path.exists():
        import csv

        with system_path.open(newline="") as handle:
            system_rows = list(csv.DictReader(handle))
    ieee_status_path = results_root / "experiment_status_ieee118.csv"
    ieee_status_rows = []
    if ieee_status_path.exists():
        import csv

        with ieee_status_path.open(newline="") as handle:
            ieee_status_rows = list(csv.DictReader(handle))

    checks = {
        "protocol_identifier": active_protocol_id() == protocol.identifier,
        "software_version": __version__ == "0.1.0",
        "no_explicit_state_inverse": "np.linalg.inv(" not in source_text and "scipy.linalg.inv(" not in source_text,
        "no_flat_start_branch_rescue": "flat_start" not in source_text.lower() and "flat-start-rescue" not in source_text.lower(),
        "no_last_point_as_fold": "last_converged_point" not in source_text.lower(),
        "train_only_scaling_api": (root / "src/implicit_surrogate/data/standardization.py").exists(),
        "test_time_model_has_no_solver": "solve_state" not in (root / "src/implicit_surrogate/models/sensitivity_informed_surrogate.py").read_text(),
        "formal_smoke_separation": (artifact_root / "formal_runs").exists() and (artifact_root / "smoke_runs").exists(),
        "formal_artifact_metadata_complete": formal_metadata_complete,
        "canonical_case_artifact": (artifact_root / "frozen_inputs/case118.npz").exists() and (artifact_root / "frozen_inputs/case118.npz.metadata.json").exists(),
        "project_manifest": (results_root / "project_manifest.json").exists() and (results_root / "project_manifest.json.metadata.json").exists(),
        "central_random_manager": "np.random.seed(" not in non_random_source_text and "np.random.default_rng(" not in non_random_source_text,
        "required_result_database": all((results_root / name).exists() for name in ("system_sensitivity.csv", "sensitivity_reliability.csv", "sensitivity_reliability_synthetic.csv", "local_nonlinearity.csv", "nominal_prediction.csv", "stress_prediction.csv", "representation_alignment.csv", "efficiency.csv", "offline_preprocessing_cost.csv", "paired_comparisons.csv", "experiment_status.csv", "protocol_outcome_validation.json")),
        "ga_nrl_allocation_module": (root / "src" / "implicit_surrogate" / "ga_nrl").is_dir(),
        "required_paper_outputs": all((paper_root / name).exists() for name in ("01_experimental_setup.md", "02_system_sensitivity_results.md", "03_representation_analysis.md", "04_surrogate_prediction_results.md", "05_stress_generalization.md", "06_efficiency_analysis.md", "07_ablation_and_controls.md", "08_hypothesis_validation.md", "09_limitations.md", "10_final_evidence_chain.md", "results_section_draft.md", "discussion_draft.md", "hypothesis_validation_matrix.csv")),
        "required_paper_tables": all((paper_root / "tables" / name).exists() for name in ("table1_system_sensitivity.csv", "table2_nominal_prediction.csv", "table3_paired_controls.csv", "table4_representation_alignment.csv", "table5_cpf_stress.csv", "table6_computational_cost.csv")),
        "required_paper_figures": all((paper_root / "figures" / name).exists() for name in ("figure1_system_sensitivity_status.png", "figure2_synthetic_subspace_recovery.png", "figure3_representation_alignment.png", "figure4_training_dynamics.png", "figure5_nominal_prediction.png", "figure6_cpf_stress_status.png")),
        "stage_cli_handlers": all(command in source_text for command in ("estimate-sensitivity", "analyze-representations", "run-cpf", "run-all")) and "def _execute_pipeline" in source_text,
        "required_verification_outputs": (not formal_payloads) or all((verification_root / name).exists() for name in ("synthetic_verification.md", "ieee118_verification.md", "derivative_checks.md", "verification_summary.json")),
        "required_paper_assets": (not formal_payloads) or all((paper_assets_root / name).exists() for name in ("README.md",)) and all((paper_assets_root / "tables" / name).exists() for name in ("table1_sensitivity.tex", "table2_prediction.tex", "table3_ablation.tex", "table4_alignment.tex", "table5_stress.tex", "table6_efficiency.tex")),
        "canonical_dataset_views": (not formal_payloads) or (artifact_root / "datasets" / "synthetic" / "synthetic_train.npz").exists(),
        "representation_schema_has_scale": (not (results_root / "representation_alignment.csv").exists()) or "scale" in (results_root / "representation_alignment.csv").read_text().splitlines()[0],
        "formal_q1_checkpoint_trajectory": (not formal_payloads) or any(path.name == "initial.pt" for path in (artifact_root / "formal_runs" / "checkpoints").rglob("initial.pt")) and any(path.name.startswith("epoch_") for path in (artifact_root / "formal_runs" / "checkpoints").rglob("epoch_*.pt")),
    }
    scientific_protocol_audit = {
        "frozen_scales": sensitivity_config.get("scales") == expected_scales,
        "nested_pair_budgets": sensitivity_config.get("pair_budgets") == expected_budgets,
        "frozen_probe_count": sensitivity_config.get("num_rademacher_probes") == protocol.num_rademacher_probes,
        "frozen_direction_count": sensitivity_config.get("directions_per_center") == protocol.geometry_directions_per_center,
        "v17_1_ieee_matrix_estimator": protocol.revision != "17.1" or sensitivity_config.get("ieee_estimator") == protocol.ieee_geometry_estimator == "full_jacobian_matrix",
        "v17_1_ieee_activity_direction_count": protocol.revision != "17.1" or configuration.get("ieee118", {}).get("activity_directions_per_center") == protocol.ieee_activity_directions_per_center,
        "frozen_reliability_thresholds": (
            sensitivity_config.get("split_half_relative_error_threshold") == 0.25
            and sensitivity_config.get("split_half_snr_threshold") == 2.0
            and sensitivity_config.get("adjacent_cosine_threshold") == 0.98
            and sensitivity_config.get("adjacent_relative_error_threshold") == 0.10
        ),
        "formal_seed_set": training_config.get("formal_seeds") == expected_formal_seeds,
        "tuning_seed": training_config.get("tuning_seed") == 999,
        "train_only_scaling": "Standardizer.fit(q_phys[: counts[\"prediction\"] + counts[\"sensitivity\"]]" in source_text,
        "no_test_leakage_in_scaling": "counts[\"test\"]" not in source_text.split("Standardizer.fit", 1)[-1].split("return", 1)[0] if "Standardizer.fit" in source_text else False,
        "stress_reuses_nominal_scaling": "Standardizer(context.dataset.standardization)" in source_text,
        "no_p_values_or_posthoc_metrics": re.search(r"\bp[_-]?value\b|\bp-value\b|\bbootstrap\b", source_text.lower()) is None,
        "status_rows_cover_benchmarks": {row.get("benchmark") for row in system_rows} >= {"synthetic", "ieee118"} and bool(ieee_status_rows),
        "gate_outcomes_are_recorded": any(row.get("system_status") in {"UNRESOLVED", "RESOLVED"} for row in system_rows) and bool(ieee_status_rows),
    }
    mathematical_audit = {
        "synthetic_hutchinson_recompute": bool(hutchinson_check) and hutchinson_check.get("formal_recompute_max_abs_difference", hutchinson_check.get("formal_full_jacobian_recompute_max_abs_difference", np.inf)) <= 1e-12,
        "synthetic_hutchinson_reference_recorded": bool(hutchinson_check) and hutchinson_check.get("explicit_frobenius_mean", hutchinson_check.get("full_jacobian_frobenius_mean", 0.0)) > 0.0,
        "ieee_reference_match": bool(reference_check) and reference_check.get("max_abs_state_difference", np.inf) <= 1e-10,
        "synthetic_jvp_test_present": (root / "tests" / "unit" / "test_synthetic.py").exists(),
        "ieee_jvp_test_present": (root / "tests" / "unit" / "test_power_flow.py").exists() and "richardson" in (root / "tests" / "unit" / "test_power_flow.py").read_text().lower(),
        "spectral_projection_formula": "(dimension + 2.0) * normalized_matrix - np.eye(dimension)" in source_text,
        "projector_forward_formula": "projected_coordinates @ self.sensitivity_basis.T" in source_text,
        "physical_residual_after_destandardization": "prediction_std * standardization.z_std + standardization.z_mean" in source_text,
    }
    checks["scientific_protocol_audit"] = all(scientific_protocol_audit.values())
    checks["mathematical_audit"] = all(mathematical_audit.values())
    status = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "status": status,
        "checks": checks,
        "scientific_protocol_audit": scientific_protocol_audit,
        "mathematical_audit": mathematical_audit,
        "software_version": __version__,
        "study_protocol_id": active_protocol_id(),
    }
    output = results_root / "final_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report
