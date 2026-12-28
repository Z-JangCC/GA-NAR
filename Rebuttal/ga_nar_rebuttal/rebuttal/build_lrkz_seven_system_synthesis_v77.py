"""Combine all seven new-system P/R/U matrices at the system level."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_cross_system_data_v74 import sha


DOMAINS = {
    "coupled_duffing": "mechanics",
    "allen_cahn_2d": "reaction-diffusion",
    "shallow_water_2d": "hydrodynamics",
    "nonlinear_resistor_4x4": "electrical network",
    "reaction_network_8": "chemical network",
    "elastic_membrane_5x5": "solid mechanics",
    "poisson_boltzmann_6x6": "electrochemistry",
}


def paired_effect(values: list[float], seed: int) -> dict:
    array = np.asarray(values)
    observed = float(array.mean())
    signs = np.asarray(list(itertools.product((-1., 1.), repeat=len(array))))
    rng = np.random.default_rng(seed)
    resampled = array[rng.integers(0, len(array), (20000, len(array)))].mean(axis=1)
    return {"independent_system_blocks": len(array),
            "system_wins": int(np.sum(array > 0)),
            "geometric_mean_control_over_physical": math.exp(observed),
            "system_bootstrap_95pct_ratio": [float(math.exp(v)) for v in
                                             np.quantile(resampled, [.025, .975])],
            "exact_one_sided_system_sign_flip_p": float(np.mean(
                (signs * array).mean(axis=1) >= observed - 1e-15))}


def build(root: Path, markdown_path: Path, json_path: Path) -> dict:
    source_paths = {
        "V75": root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_EVAL_V75/summary.json",
        "V77": root / "rebuttal_runs/LRKZ_NEW_DOMAINS_EVAL_V77/summary.json",
    }
    sources = {name: json.loads(path.read_text()) for name, path in source_paths.items()}
    verifications = {
        "V75": root / "audits/lrkz_cross_system_v75_holdout_verification.json",
        "V77": root / "audits/lrkz_new_domains_v77_holdout_verification.json",
    }
    for version, expected, count in (("V75", "PASS_LRKZ_V75_72_MODEL_VECTOR_AND_EQUATION_REPLAY", 72),
                                     ("V77", "PASS_LRKZ_V77_54_MODEL_VECTOR_AND_EQUATION_REPLAY", 54)):
        verified = json.loads(verifications[version].read_text())
        if (verified["status"] != expected or verified["models"] != count or
                verified["source_hashes"]["evaluation"] != sha(source_paths[version]) or
                sources[version]["models"] != count):
            raise ValueError(f"{version} full replay not verified")
    summaries = [row for source in sources.values() for row in source["summaries"]]
    lookup = {(row["system"], row["activation"], row["variant"]): row for row in summaries}
    if len(lookup) != 42 or set(DOMAINS) != {row["system"] for row in summaries}:
        raise ValueError("seven-system result matrix incomplete")
    lines = ["# LrKz: seven-system cross-domain physical-origin synthesis", "",
             "Seven systems span chemical, electrical, electrochemical, mechanical, "
             "reaction-diffusion and free-surface equilibria. Four systems were "
             "evaluated in V75 and three newly implemented systems in V77. "
             "Each system uses the same two prespecified activations (GELU, Softplus), "
             "P/R/U controls and three paired seeds, with 512 new physical test inputs. "
             "Ratios above 1 favor P on the primary equation-residual endpoint. "
             "The three V77 systems are stylized monotone equilibria: an eight-compartment "
             "diffusive reaction network with feed/rate controls, a 5x5 nonlinear spring "
             "membrane with load/stiffness controls, and a 6x6 Poisson-Boltzmann grid "
             "with charge/dielectric controls. Their implicit Jacobians were checked "
             "by finite differences, and all train-only response-scale gates passed.", "",
             "| System | Domain | Input/state | DRS rank | R/P residual, GELU | R/P, Softplus | U/P, GELU | U/P, Softplus |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    system_rows = []
    for name, domain in DOMAINS.items():
        version = "V75" if name in {"coupled_duffing", "allen_cahn_2d",
                                    "shallow_water_2d", "nonlinear_resistor_4x4"} else "V77"
        if version == "V75":
            geometry_path = (root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_GEOMETRY_V74" /
                             name / "manifest.json")
            data_path = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74" / name / "manifest.json"
            data = json.loads(data_path.read_text())
            dims = data["parameter_dimension"], data["state_dimension"]
        else:
            geometry_path = (root / "rebuttal_runs/LRKZ_NEW_DOMAINS_GEOMETRY_V76" /
                             name / "manifest.json")
            data_path = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_DATA_V76" / name / "manifest.json"
            data = json.loads(data_path.read_text())
            dims = data["input_dimension"], data["state_dimension"]
        geometry = json.loads(geometry_path.read_text())
        ratios = {}
        for activation in ("gelu", "softplus"):
            p = lookup[(name, activation, "physics_true")]["residual_mean"]
            for variant in ("projector_random", "allocation_uniform"):
                ratios[f"{variant}/{activation}"] = lookup[(name, activation, variant)]["residual_mean"] / p
        system_rows.append({"system": name, "domain": domain,
                            "source_version": version, "input_dimension": dims[0],
                            "state_dimension": dims[1], "rank": geometry["rank"],
                            "physical_pi_sd": geometry["physical_pi_dominant_sd"],
                            "ratios": ratios})
        lines.append(f"| {name} | {domain} | {dims[0]}/{dims[1]} | {geometry['rank']} | " +
                     " | ".join(f"{ratios[f'{variant}/{activation}']:.4f}"
                                for variant in ("projector_random", "allocation_uniform")
                                for activation in ("gelu", "softplus")) + " |")
    lines.extend(["", "## System-blocked inference", ""])
    effects = {}
    for metric in ("residual_mean", "mse_mean"):
        for variant in ("projector_random", "allocation_uniform"):
            values = []
            for name in DOMAINS:
                values.append(sum(math.log(
                    lookup[(name, activation, variant)][metric] /
                    lookup[(name, activation, "physics_true")][metric])
                    for activation in ("gelu", "softplus")) / 2)
            effects[f"{metric}/{variant}"] = paired_effect(
                values, 2026117700 + (1 if metric == "mse_mean" else 0) +
                (10 if variant == "allocation_uniform" else 0))
            label = "R" if variant == "projector_random" else "U"
            item = effects[f"{metric}/{variant}"]
            lines.append(f"- {metric}, P vs {label}: {item['system_wins']}/7 system blocks; "
                         f"geometric {label}/P={item['geometric_mean_control_over_physical']:.4f}, "
                         f"system-bootstrap 95% interval "
                         f"[{item['system_bootstrap_95pct_ratio'][0]:.4f}, "
                         f"{item['system_bootstrap_95pct_ratio'][1]:.4f}], "
                         f"exact one-sided system sign-flip p="
                         f"{item['exact_one_sided_system_sign_flip_p']:.4f}.")
    lines.extend(["", "GELU and Softplus share each system's data and are combined "
                  "within a system before inference. V77 systems were designed after "
                  "V75 results were available, so these cross-version p-values describe "
                  "the observed seven-system evidence rather than one preregistered "
                  "confirmatory family. Residual effects are small; MSE effects remain mixed. "
                  "The [full eight-setting V75 matrix](result_tables/lrkz_cross_system_v75.md) "
                  "and [six-setting V77 matrix](result_tables/lrkz_new_domains_v77.md) "
                  "retain every arm and seed.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    report = {"status": "LRKZ_SEVEN_SYSTEM_CROSS_DOMAIN_SYNTHESIS_V77",
              "systems": 7, "settings": 14, "models": 126,
              "system_rows": system_rows, "system_blocked_effects": effects,
              "sequential_design_not_single_confirmatory_family": True,
              "source_hashes": {"v75_evaluation": sha(source_paths["V75"]),
                                "v77_evaluation": sha(source_paths["V77"]),
                                "v75_verification": sha(verifications["V75"]),
                                "v77_verification": sha(verifications["V77"]),
                                "markdown": sha(markdown_path),
                                "builder": sha(Path(__file__))}}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.markdown.resolve(), args.json.resolve())
    print(json.dumps({key: report[key] for key in ("status", "systems", "settings", "models")}, indent=2))


if __name__ == "__main__":
    main()
