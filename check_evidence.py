"""Link published summaries to archived plot coordinates and physical holdouts."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from rebuttal.audit_appendix_c_quintiles import extract_pdf_curves
from rebuttal.build_gypj_revision_stats_v73 import source_rows

root = Path(__file__).resolve().parent
base = root / "Rebuttal/ga_nar_rebuttal"


def check_curves():
    points = extract_pdf_curves((root / "paper/figures/response_quintiles_verified.pdf").read_bytes())
    source = root / "ganar_reproducibility/results/ganr_shared_physics_factorial/quintiles.csv"
    with source.open() as stream:
        records = [r for r in csv.DictReader(stream)
                   if r["family"] == "all_physics_factorial" and r["variant"] == "physics"]
    for key, value in points.items():
        group = [r for r in records if (r["system"], r["model"], r["quintile"]) == key]
        if sorted(int(r["seed"]) for r in group) != [11, 29, 47]:
            raise ValueError(key)
        np.testing.assert_allclose(mean(float(r["nrmse"]) for r in group), value, atol=1e-7, rtol=0)
    print(f"Figure 15: verified {len(points)} PDF coordinates against three seeds each.")


def check_operators():
    index = json.loads((root / "archives.json").read_text())["operators"]["members"]
    files = {digest: root / path for path, digest in index.values()}
    count = 0
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        dataset = (base / "data_store/processed/ieee118_acpf_v2/dataset.npz" if system == "ieee118_acpf"
                   else root / "data_store/processed" / system / "dataset.npz")
        with np.load(dataset) as data:
            for family in ("deeponet", "fno1d", "pinn"):
                summary, rows = source_rows(system, family)
                labels = Path(str(summary.parent).replace("_EVAL_", "_HOLDOUT_")) / "labels.npz"
                with np.load(labels) as holdout:
                    z = holdout["z"]
                if system == "ieee118_acpf":
                    z = z[:, data["retained_output_indices"].astype(int)]
                y = (z - data["z_mean"]) / data["z_scale"]
                for r in rows:
                    for field in ("vector_sha256", "checkpoint_sha256"):
                        if hashlib.sha256(files[r[field]].read_bytes()).hexdigest() != r[field]:
                            raise ValueError(r[field])
                    with np.load(files[r["vector_sha256"]]) as vectors:
                        pred = vectors["prediction_std"]
                        if pred.shape != y.shape:
                            raise ValueError(system)
                        np.testing.assert_allclose(np.mean((pred-y)**2), r["mse"], atol=1e-12)
                        np.testing.assert_allclose(vectors["residual_per_sample"].mean(), r["residual"], atol=1e-12)
                    count += 1
    if count != 81:
        raise ValueError(count)
    print("Table 17: verified 81 checkpoint hashes, prediction errors and residual means.")


if __name__ == "__main__":
    check_curves()
    check_operators()
