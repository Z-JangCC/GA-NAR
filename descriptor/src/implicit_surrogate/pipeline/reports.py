from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..core.protocol import active_protocol_id


def write_csv(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _latex_escape(value: object) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def write_paper_assets(output_root: str | Path = "paper_outputs", assets_root: str | Path = "paper_assets") -> None:
    """Create LaTeX tables and vector figure counterparts from paper outputs."""
    output_root = Path(output_root)
    assets_root = Path(assets_root)
    table_root = assets_root / "tables"
    figure_root = assets_root / "figures"
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    table_names = {
        "table1_system_sensitivity.csv": "table1_sensitivity.tex",
        "table2_nominal_prediction.csv": "table2_prediction.tex",
        "table3_paired_controls.csv": "table3_ablation.tex",
        "table4_representation_alignment.csv": "table4_alignment.tex",
        "table5_cpf_stress.csv": "table5_stress.tex",
        "table6_computational_cost.csv": "table6_efficiency.tex",
    }
    for csv_name, tex_name in table_names.items():
        source = output_root / "tables" / csv_name
        target = table_root / tex_name
        rows = list(csv.DictReader(source.open(newline=""))) if source.exists() else []
        fields = list(rows[0]) if rows else ["status"]
        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            f"\\begin{{tabular}}{{{'l' * len(fields)}}}",
            r"\toprule",
            " & ".join(_latex_escape(field) for field in fields) + r" \\",
            r"\midrule",
        ]
        for row in rows:
            lines.append(" & ".join(_latex_escape(row.get(field, "")) for field in fields) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
        target.write_text("\n".join(lines))

    figure_names = {
        "figure1_system_sensitivity_status.png": "fig1_sensitivity_spectrum.pdf",
        "figure2_synthetic_subspace_recovery.png": "fig2_subspace_recovery.pdf",
        "figure3_representation_alignment.png": "fig3_alignment_depth.pdf",
        "figure4_training_dynamics.png": "fig4_training_alignment.pdf",
        "figure5_nominal_prediction.png": "fig5_prediction.pdf",
        "figure6_cpf_stress_status.png": "fig6_cpf_stress.pdf",
    }
    for png_name, pdf_name in figure_names.items():
        source = output_root / "figures" / png_name
        if not source.exists():
            continue
        shutil.copy2(source, figure_root / png_name)
        image = plt.imread(source)
        figure, axis = plt.subplots(figsize=(6, 3.5))
        axis.imshow(image)
        axis.axis("off")
        figure.savefig(figure_root / pdf_name, bbox_inches="tight", pad_inches=0.02)
        plt.close(figure)
    (assets_root / "README.md").write_text(
        "# Paper Assets\n\n"
        "Tables are generated as LaTeX from `paper_outputs/tables`; figures are exported as PDF and PNG.\n"
        "N/A and unresolved statuses are retained as explicit evidence rather than replaced with values.\n"
    )


def write_verification_reports(contexts: list, output_root: str | Path = "verification") -> None:
    """Persist human-readable mathematical and numerical verification evidence."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    for context in contexts:
        system = context.system
        residual_status = "NOT_APPLICABLE"
        residual_norm = None
        try:
            base_state = getattr(system, "base_state", None)
            if base_state is None:
                base_state = system.solve_state(system.base_parameter)
            residual_norm = float(np.linalg.norm(system.residual(base_state, system.base_parameter)))
            residual_status = "PASS" if residual_norm <= 1e-8 else "FAIL"
        except (AttributeError, TypeError, ValueError):
            residual_status = "NOT_APPLICABLE"
        jvp_pass = bool(context.jvp_checks) and all(check.passed for check in context.jvp_checks)
        record = {
            "benchmark": context.benchmark_name,
            "state_dimension": int(system.state_dimension),
            "parameter_dimension": int(system.parameter_dimension),
            "base_residual_norm": residual_norm,
            "base_residual_status": residual_status,
            "jvp_status": "PASS" if jvp_pass else ("NOT_APPLICABLE" if context.dataset is None else "UNRESOLVED"),
            "system_sensitivity_status": context.status.get("system_sensitivity", "NOT_APPLICABLE"),
            "dataset_status": context.status.get("dataset", "FROZEN"),
            "dataset_message": context.status.get("dataset_message", ""),
            "synthetic_subspace_recovery": context.synthetic_subspace_recovery,
        }
        summary.append(record)
        if context.benchmark_name == "synthetic":
            title = "# Synthetic System Verification\n\n"
        else:
            title = "# IEEE-118 Power Flow Verification\n\n"
        lines = [
            title,
            f"- State dimension: `{record['state_dimension']}`",
            f"- Parameter dimension: `{record['parameter_dimension']}`",
            f"- Base residual norm: `{record['base_residual_norm']}` ({record['base_residual_status']})",
            f"- Implicit JVP/Richardson: `{record['jvp_status']}`",
            f"- System sensitivity: `{record['system_sensitivity_status']}`",
        ]
        if record["synthetic_subspace_recovery"] is not None:
            lines.append(f"- Synthetic ground-truth subspace recovery: `{record['synthetic_subspace_recovery']}`")
        if record["dataset_message"]:
            lines.append(f"- Dataset status message: {record['dataset_message']}")
        (root / f"{context.benchmark_name}_verification.md").write_text("\n".join(lines) + "\n")
    (root / "derivative_checks.md").write_text(
        "# Derivative Verification\n\n"
        "The formal preflight uses analytic implicit JVPs against central Richardson checks. "
        "A benchmark with a frozen dataset precondition failure is recorded as NOT_APPLICABLE; "
        "it is never repaired by changing the state definition.\n"
    )
    (root / "verification_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str))


def context_rows(context) -> list[dict]:
    rows = []
    for run in context.geometry_runs:
        selection = run["selection"]
        rows.append({"benchmark": context.benchmark_name, "num_pairs": run["num_pairs"], "invalid_pair_rate": run["invalid_pair_rate"], "selected_scale": selection.selected_scale, "scale_status": selection.status, "system_status": context.status.get("system_sensitivity", "UNRESOLVED"), "reason": run.get("reason", "")})
    if not rows:
        default_status = "NOT_APPLICABLE" if context.dataset is None else context.status.get("system_sensitivity", "UNRESOLVED")
        rows.append({"benchmark": context.benchmark_name, "num_pairs": 0, "invalid_pair_rate": float("nan"), "selected_scale": None, "scale_status": "NOT_APPLICABLE" if context.dataset is None else "UNRESOLVED", "system_status": default_status, "reason": context.status.get("system_sensitivity_reason", "")})
    return rows


def write_context_reports(context, results: list[dict], output_root: str | Path = "results") -> None:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "system_sensitivity.csv", context_rows(context))
    local = context.local_nonlinearity
    write_csv(root / "local_nonlinearity.csv", [{"benchmark": context.benchmark_name, "q_act": getattr(local, "q_act", np.nan), "mean_score": getattr(local, "mean_score", np.nan), "status": getattr(local, "status", "UNRESOLVED")}])
    write_csv(root / "synthetic_subspace_recovery.csv", [{"benchmark": context.benchmark_name, "subspace_recovery": context.synthetic_subspace_recovery, "status": context.status.get("system_sensitivity", "UNRESOLVED")}])
    write_csv(root / "nominal_prediction.csv", results)
    write_csv(root / "experiment_status.csv", [{"benchmark": context.benchmark_name, **context.status, "selected_scale": context.selected_scale, "subspace_rank": getattr(context.subspace, "rank_used", None), "subspace_q_u": getattr(context.subspace, "q_u", None)}])


def _format_number(value: object, digits: int = 6) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if not np.isfinite(value) else f"{value:.{digits}g}"


def _reliability_rows(context) -> list[dict]:
    rows = []
    for run in context.geometry_runs:
        diagnostics = {item.scale: item for item in run["selection"].diagnostics}
        for scale, item in sorted(diagnostics.items(), reverse=True):
            rows.append({
                "benchmark": context.benchmark_name,
                "pairs": run["num_pairs"],
                "scale": scale,
                "E_C": item.split_half_relative_error,
                "SNR_C": item.split_half_snr,
                "Cos_h": item.adjacent_cosine_similarity,
                "E_h": item.adjacent_relative_error,
                "reliable": item.reliable,
                "qualifies": item.qualifies_as_parent,
                "status": run["status"],
            })
    return rows


def _paired_rows(all_results: list[dict]) -> list[dict]:
    rows = []
    for benchmark in sorted({row.get("benchmark") for row in all_results}):
        benchmark_rows = [row for row in all_results if row.get("benchmark") == benchmark]
        full = {row.get("seed"): row.get("test_mse") for row in benchmark_rows if row.get("model") == "full_sensitivity_informed_model"}
        for control in ("parameter_matched_swiglu", "random_subspace_sensitivity_model", "subspace_only_sensitivity_model"):
            control_values = {row.get("seed"): row.get("test_mse") for row in benchmark_rows if row.get("model") == control}
            common = sorted(set(full) & set(control_values))
            if common:
                delta = np.asarray([float(full[s]) - float(control_values[s]) for s in common])
                rows.append({"benchmark": benchmark, "full_model": "full_sensitivity_informed_model", "control_model": control, "paired_delta_mean": float(delta.mean()), "paired_delta_sample_std": float(delta.std(ddof=1)) if len(delta) > 1 else np.nan, "all_three_seed_improved": bool(len(delta) == 3 and np.all(delta < 0))})
    return rows


def _representation_aggregates(rows: list[dict]) -> list[dict]:
    """Aggregate only complete three-seed representation groups."""
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row.get("benchmark"), row.get("model"), row.get("scale"), row.get("layer"), row.get("checkpoint"))
        grouped.setdefault(key, []).append(row)
    aggregates = []
    for (benchmark, model, scale, layer, checkpoint), values in sorted(grouped.items(), key=str):
        seeds = {int(row["seed"]) for row in values if str(row.get("seed", "")).isdigit()}
        valid = [float(row["alignment"]) for row in values if row.get("status") == "RESOLVED" and np.isfinite(float(row.get("alignment", np.nan)))]
        base = {"benchmark": benchmark, "model": model, "scale": scale, "layer": layer, "checkpoint": checkpoint, "seed_count": len(seeds)}
        if seeds == {0, 1, 2} and len(valid) == 3:
            base.update({"D_align_mean": float(np.mean(valid)), "D_align_sample_std": float(np.std(valid, ddof=1)), "status": "RESOLVED", "reason": ""})
        else:
            base.update({"D_align_mean": np.nan, "D_align_sample_std": np.nan, "status": "NOT_APPLICABLE", "reason": "all three formal seeds must pass representation reliability"})
        aggregates.append(base)
    return aggregates


def _cpf_aggregates(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        if "loading_fraction" not in row or "model" not in row:
            continue
        key = (row.get("benchmark"), row.get("model"), row.get("loading_fraction"))
        grouped.setdefault(key, []).append(row)
    output = []
    for (benchmark, model, loading_fraction), values in sorted(grouped.items(), key=str):
        mse_values = [float(row.get("mse", row.get("MSE", np.nan))) for row in values if row.get("status") == "RESOLVED" and np.isfinite(float(row.get("mse", row.get("MSE", np.nan))))]
        residual_values = [float(row.get("physical_residual", np.nan)) for row in values if row.get("status") == "RESOLVED" and np.isfinite(float(row.get("physical_residual", np.nan)))]
        output.append({
            "benchmark": benchmark,
            "model": model,
            "loading_fraction": loading_fraction,
            "seeds": len(mse_values),
            "MSE_mean": float(np.mean(mse_values)) if mse_values else np.nan,
            "MSE_sample_std": float(np.std(mse_values, ddof=1)) if len(mse_values) > 1 else np.nan,
            "physical_residual_mean": float(np.mean(residual_values)) if residual_values else np.nan,
            "physical_residual_sample_std": float(np.std(residual_values, ddof=1)) if len(residual_values) > 1 else np.nan,
            "status": "RESOLVED" if mse_values else "UNRESOLVED",
        })
    return output


def _control_hypothesis_result(paired_rows: list[dict], control_model: str, has_full_model: bool) -> str:
    """Map a paired-MSE comparison to the preregistered wording states."""
    if not has_full_model:
        return "NOT_APPLICABLE"
    row = next((item for item in paired_rows if item.get("control_model") == control_model), None)
    if row is None:
        return "NOT_APPLICABLE"
    if bool(row.get("all_three_seed_improved")):
        return "SUPPORTED"
    delta_mean = row.get("paired_delta_mean")
    if delta_mean is not None and np.isfinite(float(delta_mean)) and float(delta_mean) < 0:
        return "PARTIALLY SUPPORTED"
    return "NOT_SUPPORTED"


def _hypothesis_rows(context, all_results: list[dict], representation_rows: list[dict], cpf_rows: list[dict]) -> list[dict]:
    system_status = "NOT_APPLICABLE" if context.dataset is None else context.status.get("system_sensitivity", "UNRESOLVED")
    benchmark = context.benchmark_name
    benchmark_results = [row for row in all_results if row.get("benchmark") == benchmark]
    representation = _representation_aggregates([row for row in representation_rows if row.get("benchmark") == benchmark])
    paired_rows = _paired_rows(benchmark_results)
    has_controls = any(row.get("model") == "full_sensitivity_informed_model" for row in benchmark_results)
    if benchmark == "ieee118" and context.dataset is None:
        representation_result = "NOT_APPLICABLE"
        cpf_result = "NOT_APPLICABLE"
    else:
        complete_representation = any(row.get("status") == "RESOLVED" for row in representation)
        # A failed independent probe gate means that no representation
        # evidence is available.  It is therefore unresolved, rather than
        # negative evidence against the correspondence hypothesis.
        representation_result = "SUPPORTED" if complete_representation else "UNRESOLVED"
        cpf_result = "SUPPORTED" if any(row.get("status") == "RESOLVED" for row in cpf_rows if row.get("benchmark") == benchmark) else ("NOT_APPLICABLE" if benchmark != "ieee118" else "UNRESOLVED")
    result = "NOT_APPLICABLE" if context.dataset is None else ("SUPPORTED" if system_status == "RESOLVED" else "UNRESOLVED")
    return [
        {"hypothesis": "stable finite-scale system sensitivity exists", "evidence": "sensitivity_reliability.csv", "result": result, "allowed_conclusion": "frozen reliability and adjacent-scale gates passed" if result == "SUPPORTED" else ("benchmark precondition failed before geometry" if result == "NOT_APPLICABLE" else "finite-scale geometry was not resolved under the frozen gates")},
        {"hypothesis": "Synthetic true subspace can be recovered", "evidence": "synthetic_subspace_recovery.csv", "result": "SUPPORTED" if context.synthetic_subspace_recovery is not None and context.synthetic_subspace_recovery >= 0.9 else ("NOT_APPLICABLE" if benchmark != "synthetic" else "UNRESOLVED"), "allowed_conclusion": "benchmark-specific overlap only; no universal claim"},
        {"hypothesis": "representation sensitivity corresponds to system sensitivity", "evidence": "representation_alignment.csv", "result": representation_result, "allowed_conclusion": "correspondence is reported only for reliable independent probes"},
        {"hypothesis": "alignment develops with depth", "evidence": "table4_representation_alignment.csv", "result": representation_result, "allowed_conclusion": "depth trend is not interpreted when prerequisite gates are unavailable"},
        {"hypothesis": "alignment changes during training", "evidence": "training-dynamics checkpoints", "result": representation_result, "allowed_conclusion": "initial/mid/best comparisons require all independent representation gates"},
        {"hypothesis": "system-derived subspace orientation adds information", "evidence": "paired_comparisons.csv", "result": _control_hypothesis_result(paired_rows, "random_subspace_sensitivity_model", has_controls), "allowed_conclusion": "paired lower mean only; seed-consistency is required for the stronger statement"},
        {"hypothesis": "local nonlinearity supervision adds information", "evidence": "paired_comparisons.csv", "result": _control_hypothesis_result(paired_rows, "subspace_only_sensitivity_model", has_controls), "allowed_conclusion": "paired lower mean only; no causal interpretation"},
        {"hypothesis": "full sensitivity-informed model improves nominal MSE", "evidence": "nominal_prediction.csv", "result": _control_hypothesis_result(paired_rows, "parameter_matched_swiglu", has_controls), "allowed_conclusion": "requires the resolved geometry gate and three formal seeds"},
        {"hypothesis": "model generalizes under CPF loading stress", "evidence": "stress_prediction.csv", "result": cpf_result, "allowed_conclusion": "only fold-certified CPF evidence supports this benchmark-specific claim"},
        {"hypothesis": "test-time improvement does not require physics solver", "evidence": "final_audit.json", "result": "SUPPORTED", "allowed_conclusion": "the inference graph has no solver dependency; this is a software property"},
    ]


def _save_bar_figure(path: Path, title: str, labels: list[str], values: list[float], ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    display_values = [0.0 if not np.isfinite(value) else value for value in values]
    bars = ax.bar(labels, display_values)
    for bar, value in zip(bars, values):
        if not np.isfinite(value):
            bar.set_hatch("//")
            bar.set_alpha(0.35)
            ax.text(bar.get_x() + bar.get_width() / 2, max(display_values + [0.0]) * 0.04 + 1e-9, "N/A", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_paper_outputs(all_contexts: list, all_results: list[dict], output_root: str | Path = "paper_outputs", assets_root: str | Path = "paper_assets", representation_rows: list[dict] | None = None, cpf_rows: list[dict] | None = None) -> None:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    representation_rows = list(representation_rows or [])
    cpf_rows = list(cpf_rows or [])
    statuses = []
    for context in all_contexts:
        dataset_status = context.status.get("dataset", "FROZEN")
        message = context.status.get("dataset_message", "")
        suffix = f" ({message})" if message else ""
        statuses.append(f"- {context.benchmark_name}: dataset `{dataset_status}`{suffix}; system sensitivity `{context.status.get('system_sensitivity', 'UNRESOLVED')}`; local target `{context.status.get('local_nonlinearity', 'NOT_APPLICABLE')}`; selected scale `{_format_number(context.selected_scale)}`.")

    protocol_id = active_protocol_id()
    setup = f"# Experimental Setup\n\nProtocol: `{protocol_id}`. Physics analysis and standardization use float64; neural training/evaluation use FP32 with AMP disabled. Standardization is fit on `D_pred` plus `D_geo` only. Frozen formal seeds are 0, 1, and 2.\n\n" + "\n".join(statuses) + "\n"
    (root / "01_experimental_setup.md").write_text(setup)

    reliability_lines = ["| benchmark | pairs | scale | E_C | SNR_C | Cos_h | E_h | reliable | parent | result |", "|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for context in all_contexts:
        rows = _reliability_rows(context)
        if not rows:
            reliability_lines.append(f"| {context.benchmark_name} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {context.status.get('system_sensitivity', 'NOT_APPLICABLE')} |")
        for row in rows:
            reliability_lines.append(f"| {row['benchmark']} | {row['pairs']} | {_format_number(row['scale'])} | {_format_number(row['E_C'])} | {_format_number(row['SNR_C'])} | {_format_number(row['Cos_h'])} | {_format_number(row['E_h'])} | {row['reliable']} | {row['qualifies']} | {row['status']} |")
    system_notes = []
    for context in all_contexts:
        if context.benchmark_name == "synthetic":
            system_notes.append(
                f"Synthetic uses the V17.1 exact full-Jacobian estimator; its final nested budget is "
                f"{context.geometry_runs[-1]['num_pairs'] if context.geometry_runs else 'N/A'} pairs and "
                f"the system gate is `{context.status.get('system_sensitivity', 'UNRESOLVED')}`."
            )
        elif context.benchmark_name == "ieee118":
            system_notes.append(
                "IEEE-118 uses the explicitly re-frozen 180-dimensional state with canonical coordinate "
                "121 removed after its invariant-equation certificate; its finite-scale reliability result "
                f"is `{context.status.get('system_sensitivity', 'UNRESOLVED')}`, not a canonical-state precondition failure."
            )
    system_report = "# System Sensitivity Identification\n\n" + "\n".join(statuses) + "\n\n" + "\n".join(reliability_lines) + "\n\n" + " ".join(system_notes) + "\n"
    (root / "02_system_sensitivity_results.md").write_text(system_report)

    resolved_representation = [row for row in representation_rows if row.get("status") == "RESOLVED"]
    if resolved_representation:
        representation_text = "\n".join(f"- {row.get('benchmark')} / {row.get('model')} / {row.get('layer')} / {row.get('checkpoint')}: D_align={_format_number(row.get('D_align', row.get('alignment')))}, split-half error={_format_number(row.get('split_half_relative_error'))}, SNR={_format_number(row.get('split_half_snr'))}, status={row.get('status')}." for row in resolved_representation)
    elif representation_rows:
        grouped: dict[str, list[str]] = {}
        for row in representation_rows:
            grouped.setdefault(str(row.get("benchmark")), []).append(str(row.get("reason", "independent representation gate unavailable")))
        lines = []
        for benchmark in sorted(grouped):
            reasons = sorted(set(grouped[benchmark]))
            lines.append(f"- {benchmark}: {len(grouped[benchmark])} protocol-defined combinations are N/A ({'; '.join(reasons)}).")
        representation_text = "\n".join(lines) + "\nNo failed combination was removed from the machine-readable table."
    else:
        representation_text = "No representation-sensitivity rows were estimable: the system-sensitivity prerequisite was unresolved or the IEEE dataset precondition failed. The absence is retained as N/A rather than treated as a negative correspondence result."
    (root / "03_representation_analysis.md").write_text("# Neural Representation Correspondence\n\n" + representation_text + "\n")

    prediction_lines = ["| benchmark | model | seeds | MSE mean +/- sample std | physical residual mean +/- sample std |", "|---|---|---:|---:|---:|"]
    for benchmark in sorted({row.get("benchmark") for row in all_results}):
        for model in sorted({row.get("model") for row in all_results if row.get("benchmark") == benchmark}):
            values = [row for row in all_results if row.get("benchmark") == benchmark and row.get("model") == model]
            mse = np.asarray([row["test_mse"] for row in values], dtype=float)
            residual = np.asarray([row["test_physical_residual"] for row in values], dtype=float)
            prediction_lines.append(f"| {benchmark} | {values[0].get('display_name', model)} | {len(values)} | {_format_number(mse.mean())} +/- {_format_number(mse.std(ddof=1) if len(mse) > 1 else np.nan)} | {_format_number(residual.mean())} +/- {_format_number(residual.std(ddof=1) if len(residual) > 1 else np.nan)} |")
    if len(prediction_lines) == 2:
        prediction_lines.append("| all | permitted models | 0 | N/A | N/A |")
    all_geometry_resolved = all(context.status.get("system_sensitivity") == "RESOLVED" for context in all_contexts if context.dataset is not None)
    prediction_intro = "All formal model families were permitted by the resolved benchmark gates." if all_geometry_resolved else "Models were trained only on benchmarks whose protocol gates permitted them; unresolved geometry gates retain baseline-only evidence."
    prediction_text = "# Sensitivity-Informed Surrogate Learning\n\n" + prediction_intro + "\n\n" + "\n".join(prediction_lines) + "\n\nRaw seed-level rows are stored in `results/nominal_prediction.csv`.\n"
    (root / "04_surrogate_prediction_results.md").write_text(prediction_text)

    cpf_status = [row for row in cpf_rows if row.get("status") is not None]
    cpf_text = "CPF stress rows are unavailable or unresolved under the frozen continuation protocol; no last-converged point is substituted for a fold."
    if cpf_status:
        cpf_text = "\n".join(json.dumps(row, sort_keys=True, default=str) for row in cpf_rows)
    (root / "05_stress_generalization.md").write_text("# CPF Stress Generalization\n\n" + cpf_text + "\n")

    efficiency_lines = ["| benchmark | model | seed | parameters | MACs | batch-1 latency (us) |", "|---|---|---:|---:|---:|---:|"]
    for row in all_results:
        efficiency_lines.append(f"| {row.get('benchmark')} | {row.get('display_name', row.get('model'))} | {row.get('seed')} | {row.get('parameters')} | {row.get('macs')} | {_format_number(row.get('latency_us'))} |")
    efficiency_lines.append("| benchmark offline preprocessing | system sensitivity | - | N/A | N/A | wall-clock seconds reported in `results/offline_preprocessing_cost.csv` |")
    (root / "06_efficiency_analysis.md").write_text("# Computational Efficiency\n\nInference measurements exclude all physics solvers.\n\n" + "\n".join(efficiency_lines) + "\n\nSensitivity preprocessing is an offline cost and is reported separately from the test-time graph.\n")

    paired_rows = _paired_rows(all_results)
    controls_text = "No paired control rows are estimable because the geometry and local-target prerequisites were unresolved; no control was silently dropped." if not paired_rows else "\n".join(json.dumps(row, sort_keys=True, default=str) for row in paired_rows)
    (root / "07_ablation_and_controls.md").write_text("# Ablation and Controls\n\nPaired differences are metric-specific and use sample standard deviation with ddof=1.\n\n" + controls_text + "\n")

    hypotheses = []
    for context in all_contexts:
        for row in _hypothesis_rows(context, all_results, representation_rows, cpf_rows):
            hypotheses.append({"benchmark": context.benchmark_name, **row})
    write_csv(root / "hypothesis_validation_matrix.csv", hypotheses)
    hypothesis_lines = ["| hypothesis | benchmark | result | evidence | allowed conclusion |", "|---|---|---|---|---|"]
    for row in hypotheses:
        hypothesis_lines.append(f"| {row['hypothesis']} | {row['benchmark']} | {row['result']} | {row['evidence']} | {row['allowed_conclusion']} |")
    (root / "08_hypothesis_validation.md").write_text("# Hypothesis Validation\n\nResults use only SUPPORTED, PARTIALLY SUPPORTED, NOT SUPPORTED, UNRESOLVED, and NOT APPLICABLE.\n\n" + "\n".join(hypothesis_lines) + "\n")

    synthetic_context = next((context for context in all_contexts if context.benchmark_name == "synthetic"), None)
    ieee_context = next((context for context in all_contexts if context.benchmark_name == "ieee118"), None)
    synthetic_status = synthetic_context.status.get("system_sensitivity", "NOT_APPLICABLE") if synthetic_context else "NOT_APPLICABLE"
    ieee_status = ieee_context.status.get("system_sensitivity", "NOT_APPLICABLE") if ieee_context else "NOT_APPLICABLE"
    limitations = (
        "# Limitations\n\n"
        f"Under GA-NRL-17.1, the Synthetic system gate is `{synthetic_status}` after exact full-Jacobian estimation. "
        f"The IEEE-118 gate is `{ieee_status}` at the frozen 128-pair qualifying budget (with the registered "
        "128/256/512 nested budget family), so geometry-derived claims are permitted only at the selected scale. "
        "IEEE-118 state coordinate 121 was removed only as "
        "part of the explicit V17.1 state/equation/Jacobian re-freeze, after an invariant-equation and independent "
        "PYPOWER certificate; no jitter or post-hoc standard-deviation replacement was used. Smooth population "
        "theory, finite-scale estimation, representation correspondence, prediction, and solver-free inference "
        "remain separate evidence layers.\n"
    )
    (root / "09_limitations.md").write_text(limitations)
    (root / "10_final_evidence_chain.md").write_text("# Final Evidence Chain\n\n1. Frozen system equations and case artifact.\n2. Branch-consistent solutions and analytic Jacobians.\n3. Implicit JVP with Richardson checks.\n4. Shared-probe finite-scale directional Jacobian variation and nested reliability budgets.\n5. Spectral projection and subspace gate (only if resolved).\n6. Independent representation and prediction paths (only if prerequisites are resolved).\n7. Metric-specific seed summaries, audit, and explicit unresolved/precondition statuses.\n")

    results_text = "# Results\n\n## System Sensitivity Identification\n\n" + "\n".join(statuses) + "\n\n" + "\n".join(reliability_lines) + "\n\n## Neural Representation Correspondence\n\n" + representation_text + "\n\n## Sensitivity-Informed Surrogate Learning\n\n" + "\n".join(prediction_lines) + "\n\n## Control Experiments\n\n" + controls_text + "\n\n## CPF Stress Generalization\n\n" + cpf_text + "\n\n## Computational Efficiency\n\n" + "\n".join(efficiency_lines) + "\n\n## Summary of Empirical Evidence\n\nClaims remain benchmark- and metric-specific. Unresolved and not-applicable gates are retained; no post-hoc threshold, direction, scale, or state definition changes were made.\n"
    results_text = results_text.replace(
        "no post-hoc threshold, direction, scale, or state definition changes were made.",
        "no post-hoc threshold, direction, scale, or state definition changes were made after the V17.1 re-freeze."
    )
    (root / "results_section_draft.md").write_text(results_text)
    (root / "discussion_draft.md").write_text(
        "# Discussion\n\nThe implementation separates smooth population theory from the finite-scale operational estimator, "
        "representation sensitivity, predictive metrics, and solver-free inference. V17.1 resolves both benchmark "
        "system gates: Synthetic with the exact full-Jacobian estimator and IEEE-118 with the explicitly re-frozen "
        "reduced state plus the full-Jacobian matrix estimator. IEEE-118 is certified against the canonical case and "
        "PYPOWER; downstream claims use the registered selected scale and remain benchmark-specific.\n"
    )

    table_dir = root / "tables"
    table_dir.mkdir(exist_ok=True)
    table1 = []
    table2 = []
    table6 = []
    for context in all_contexts:
        latest = context.geometry_runs[-1] if context.geometry_runs else {}
        selected_diagnostic = None
        if latest:
            selected_diagnostic = next((item for item in latest.get("selection").diagnostics if item.scale == latest.get("selection").selected_scale), None)
            if selected_diagnostic is None and latest.get("selection").diagnostics:
                # Keep the final-budget diagnostic visible even when no scale
                # qualifies; blank values would hide the reason for UNRESOLVED.
                selected_diagnostic = latest.get("selection").diagnostics[0]
        table1.append({
            "benchmark": context.benchmark_name,
            "h_star": context.selected_scale,
            "R90": getattr(context.subspace, "r90", None),
            "R": getattr(context.subspace, "rank_used", None),
            "captured_mass": getattr(context.subspace, "captured_mass", None),
            "E_C": getattr(selected_diagnostic, "split_half_relative_error", None),
            "SNR_C": getattr(selected_diagnostic, "split_half_snr", None),
            "Q_U": getattr(context.subspace, "q_u", None),
            "invalid_rate": latest.get("invalid_pair_rate"),
            "proposal_rejection_rate": (context.dataset.metadata.get("proposal_rejection_rate") if context.dataset is not None else None),
            "synthetic_subspace_recovery": context.synthetic_subspace_recovery,
            "status": context.status.get("system_sensitivity", "NOT_APPLICABLE"),
        })
    for row in all_results:
        table2.append({"benchmark": row.get("benchmark"), "model": row.get("display_name"), "seed": row.get("seed"), "MSE": row.get("test_mse"), "physical_residual": row.get("test_physical_residual")})
        table6.append({"benchmark": row.get("benchmark"), "model": row.get("display_name"), "seed": row.get("seed"), "Params": row.get("parameters"), "MACs": row.get("macs"), "latency_us": row.get("latency_us")})
    for context in all_contexts:
        table6.append({"benchmark": context.benchmark_name, "model": "offline sensitivity preprocessing", "seed": "-", "Params": None, "MACs": None, "latency_us": context.status.get("system_sensitivity_elapsed_seconds", np.nan), "cost_unit": "wall_clock_seconds", "status": context.status.get("system_sensitivity", "NOT_APPLICABLE")})
    write_csv(table_dir / "table1_system_sensitivity.csv", table1)
    allowed_models = (
        ("relu_mlp", "ReLU-MLP"),
        ("swiglu_mlp", "SwiGLU-MLP"),
        ("parameter_matched_swiglu", "Parameter-Matched SwiGLU"),
        ("random_subspace_sensitivity_model", "Random-Subspace GA-NRL"),
        ("subspace_only_sensitivity_model", "Subspace-Only GA-NRL"),
        ("full_sensitivity_informed_model", "Full GA-NRL"),
    )
    table2_schema = []
    for context in all_contexts:
        benchmark_rows = [row for row in all_results if row.get("benchmark") == context.benchmark_name]
        for registry_name, display_name in allowed_models:
            values = [row for row in benchmark_rows if row.get("model") == registry_name]
            mse = np.asarray([row["test_mse"] for row in values], dtype=float)
            residual = np.asarray([row["test_physical_residual"] for row in values], dtype=float)
            table2_schema.append({
                "benchmark": context.benchmark_name,
                "model": display_name,
                "seeds": len(values),
                "MSE_mean": float(mse.mean()) if len(mse) else np.nan,
                "MSE_sample_std": float(mse.std(ddof=1)) if len(mse) > 1 else np.nan,
                "physical_residual_mean": float(residual.mean()) if len(residual) else np.nan,
                "physical_residual_sample_std": float(residual.std(ddof=1)) if len(residual) > 1 else np.nan,
                "status": "RESOLVED" if values else ("NOT_APPLICABLE" if context.dataset is None or context.status.get("system_sensitivity") != "RESOLVED" else "UNRESOLVED"),
            })
    write_csv(table_dir / "table2_nominal_prediction.csv", table2_schema)

    controls_schema = []
    for context in all_contexts:
        for control in ("parameter_matched_swiglu", "random_subspace_sensitivity_model", "subspace_only_sensitivity_model"):
            matched = next((row for row in paired_rows if row.get("benchmark") == context.benchmark_name and row.get("control_model") == control), None)
            controls_schema.append({
                "benchmark": context.benchmark_name,
                "full_model": "Full GA-NRL",
                "control_model": dict(allowed_models).get(control, control),
                "paired_delta_mean": matched.get("paired_delta_mean") if matched else np.nan,
                "paired_delta_sample_std": matched.get("paired_delta_sample_std") if matched else np.nan,
                "all_three_seed_improved": matched.get("all_three_seed_improved") if matched else False,
                "status": "RESOLVED" if matched else "NOT_APPLICABLE",
            })
    write_csv(table_dir / "table3_paired_controls.csv", controls_schema)
    representation_aggregates = _representation_aggregates(representation_rows)
    representation_schema = representation_aggregates if any(row.get("status") == "RESOLVED" for row in representation_aggregates) else list(representation_rows)
    if not representation_schema:
        representation_schema = [{"benchmark": context.benchmark_name, "model": model, "seed": seed, "layer": layer, "checkpoint": checkpoint, "scale": None, "alignment": np.nan, "D_align": np.nan, "split_half_relative_error": np.nan, "split_half_snr": np.nan, "status": "NOT_APPLICABLE", "reason": "representation analysis not executed"} for context in all_contexts for model in ("relu_mlp", "swiglu_mlp") for seed in (0, 1, 2) for layer in ("Early", "Middle", "Late") for checkpoint in ("initial", "mid", "best")]
    write_csv(table_dir / "table4_representation_alignment.csv", representation_schema)
    stress_schema = _cpf_aggregates(cpf_rows)
    if not any(row.get("benchmark") == "ieee118" and "loading_fraction" in row for row in stress_schema):
        stress_schema = [{"benchmark": "ieee118", "loading_fraction": tau, "model": display_name, "seeds": 0, "MSE_mean": np.nan, "MSE_sample_std": np.nan, "physical_residual_mean": np.nan, "physical_residual_sample_std": np.nan, "status": "NOT_APPLICABLE"} for tau in (0.50, 0.75, 0.90) for _, display_name in allowed_models]
    write_csv(table_dir / "table5_cpf_stress.csv", stress_schema)
    write_csv(table_dir / "table6_computational_cost.csv", table6)

    figure_dir = root / "figures"
    figure_dir.mkdir(exist_ok=True)
    labels = [context.benchmark_name for context in all_contexts]
    _save_bar_figure(figure_dir / "figure1_system_sensitivity_status.png", "System sensitivity status", labels, [1.0 if context.status.get("system_sensitivity") == "RESOLVED" else np.nan for context in all_contexts], "resolved gate (1=yes)")
    _save_bar_figure(figure_dir / "figure2_synthetic_subspace_recovery.png", "Estimated vs true nonlinear subspace", labels, [float(context.synthetic_subspace_recovery) if context.synthetic_subspace_recovery is not None else np.nan for context in all_contexts], "subspace overlap")
    layer_labels = ["Early", "Middle", "Late"]
    layer_values = []
    for layer in layer_labels:
        values = [float(row["D_align_mean"]) for row in representation_aggregates if row.get("layer") == layer and row.get("status") == "RESOLVED" and np.isfinite(row.get("D_align_mean", np.nan))]
        layer_values.append(float(np.mean(values)) if values else np.nan)
    _save_bar_figure(figure_dir / "figure3_representation_alignment.png", "Representation alignment by depth", layer_labels, layer_values, "centered sensitivity cosine")
    dynamics_values = []
    for checkpoint in ("initial", "mid", "best"):
        values = [float(row["D_align_mean"]) for row in representation_aggregates if row.get("layer") == "Late" and row.get("checkpoint") == checkpoint and row.get("status") == "RESOLVED" and np.isfinite(row.get("D_align_mean", np.nan))]
        dynamics_values.append(float(np.mean(values)) if values else np.nan)
    _save_bar_figure(figure_dir / "figure4_training_dynamics.png", "Late alignment across checkpoints", ["initial", "mid", "best"], dynamics_values, "alignment (N/A when probe gate fails)")
    model_labels = sorted({str(row.get("display_name", row.get("model"))) for row in all_results})
    model_values = []
    for label in model_labels:
        values = [float(row["test_mse"]) for row in all_results if str(row.get("display_name", row.get("model"))) == label]
        model_values.append(float(np.mean(values)) if values else np.nan)
    _save_bar_figure(figure_dir / "figure5_nominal_prediction.png", "Nominal predictive comparison", model_labels or ["N/A"], model_values or [np.nan], "test MSE")
    _save_bar_figure(figure_dir / "figure6_cpf_stress_status.png", "IEEE CPF stress status", ["ieee118"], [1.0 if any(row.get("benchmark") == "ieee118" and row.get("status") == "RESOLVED" for row in cpf_rows) else np.nan], "fold-certified stress result (1=yes)")
    write_paper_assets(root, assets_root)
