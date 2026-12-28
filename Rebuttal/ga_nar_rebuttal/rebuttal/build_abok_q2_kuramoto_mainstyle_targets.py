"""Build three bank-specific Kuramoto rho/pi targets with the frozen Heat-style protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.build_abok_q2_heat_mainstyle_targets import one_bank, sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q2_KURAMOTO_MAINSTYLE_BANK_TARGETS_V1" or
            config["system"] != "kuramoto64" or
            config["bank_seeds"] != [101, 202, 303] or
            config["geometry_centers_per_bank"] != 512 or
            config["response_scales"] != [0.02, 0.01, 0.005, 0.0025] or
            config["rho_loss_weight"] != .5 or config["pi_loss_weight"] != .5 or
            config["test_used_for_target_construction"] or config["paper_faithful_result"]):
        raise ValueError("Kuramoto main-style target protocol changed")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "bank_seeds": config["bank_seeds"],
                          "source_present": [bool((root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" /
                                                   config["system"] / str(seed) / "response_bank.npz").is_file())
                                             for seed in config["bank_seeds"]],
                          "out": str(out)}, indent=2))
        return
    results = [one_bank(workspace, root, config, seed, out)
               for seed in config["bank_seeds"]]
    summary = {"status": "PASS_THREE_TRAIN_ONLY_KURAMOTO_MAINSTYLE_TARGETS",
               "banks": results, "config_sha256": sha(config_path),
               "builder_sha256": sha(Path(__file__)),
               "test_used": False, "paper_faithful_result": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "bank_count": len(results),
                      "ranks": [row["rank"] for row in results]}, indent=2))


if __name__ == "__main__":
    main()
