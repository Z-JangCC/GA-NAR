"""Run the P2/P3 comparator set on the selected final feature configuration.

This is deliberately separate from the earlier raw-input benchmark runner.  It
uses the formal data bundle, the selected response feature, and the same O03
optimization schedule for the geometry-aware comparator variants.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch

from ..data import load_dataset, load_geometry_targets
from ..models import (GeometryAdaptiveNonlinearRepresentation,
                      ResidualGeometryAdaptiveNAR, ParameterMatchedSwiGLU,
                      ParameterMatchedReLU, GANRUniformDepth, GANRPreBackbone)
from ..models.baselines import (parameter_count_ga_nar, parameter_count_pm_relu,
                                parameter_count_pm_swiglu)
from ..systems import Kuramoto64, NonlinearHeatFEM
from ..training import train_model, initialize_registered, cast_evaluation_model_fp64
from ..training.optimization import train_optimization_candidate


def _feature_bundle(system, b):
    tr, va, te = b.split["train"], b.split["val"], b.split["test"]
    if system == "ieee118_acpf":
        meta = json.loads((Path("data_store/geometry") / system / "geometry.json").read_text())
        projector = np.asarray(meta["projector"])
        feature = lambda q: b.q_stats.transform(q) @ projector.T
        tr = b.split["train"]; ftr = feature(b.q[tr]); mu = ftr.mean(0)
        sd = np.where(ftr.std(0) > 0, ftr.std(0), 1.)
        kind = "p1_nrgd_projector_response_feature"
    elif system == "kuramoto64":
        s = Kuramoto64()
        feature = lambda q: np.asarray([s.linear_response_feature(v) for v in q])
        ftr = feature(b.q[tr]); mu = ftr.mean(0)
        sd = np.where(ftr.std(0) > 0, ftr.std(0), 1.)
        kind = "graph_laplacian_inverse"
    else:
        from scipy.sparse.linalg import splu
        s = NonlinearHeatFEM()
        lu = splu(s.jacobian_state(np.zeros(529), np.zeros(16)).tocsc())
        jq = s.jacobian_parameter(np.zeros(529), np.zeros(16))
        base = -s.residual(np.zeros(529), np.zeros(16))
        raw = lambda q: lu.solve((base[:, None] - jq @ np.asarray(q).T)).T
        ftr0 = raw(b.q[tr]); mu0 = ftr0.mean(0)
        _, _, vt = np.linalg.svd(ftr0 - mu0, full_matrices=False)
        basis = vt[:16]
        feature = lambda q: (raw(q) - mu0) @ basis.T
        ftr = feature(b.q[tr]); mu = np.zeros(16)
        sd = np.where(ftr.std(0) > 0, ftr.std(0), 1.)
        kind = "rank16_fem_linear_response"
    norm = lambda q: (feature(q) - mu) / sd
    return norm, kind, tr, va, te


def _width_for_target(d, m, kind, target):
    fn = parameter_count_pm_relu if kind == "relu" else parameter_count_pm_swiglu
    return min(range(1, 2049), key=lambda r: abs(fn(d, m, r) - target))


def _random_projector_and_pi(system, qg, rank, d, seed):
    rng = np.random.default_rng(20260924 + seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    p = q[:, :rank] @ q[:, :rank].T
    geom = np.load(Path("data_store/geometry") / system / "geometry.npz")
    # The selected final allocation scale is the first registered scale (0.02).
    dirs = geom["directions"]
    scores = geom["scores"][:, 0]
    w = np.einsum("nki,ij,nkj->nk", dirs, p, dirs)
    tr = np.sum(scores * w, axis=1)
    tc = np.sum(scores * (1.0 - w), axis=1)
    pi = np.stack([tr / (tr + tc + 1e-12), tc / (tr + tc + 1e-12)], axis=1)
    return p, pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"], required=True)
    ap.add_argument("--method", choices=["pm_relu", "pm_swiglu", "ganr_pred", "ganr_int", "ganr_alloc", "ganar_randproj", "uniformdepth", "prebackbone", "pm_feature_matched", "pm_feature_capacity_matched"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    b = load_dataset(a.system)
    norm_feature, feature_kind, tr, va, te = _feature_bundle(a.system, b)
    xtr = np.c_[b.x[tr], norm_feature(b.q[tr])]
    xv = np.c_[b.x[va], norm_feature(b.q[va])]
    xt = np.c_[b.x[te], norm_feature(b.q[te])]
    ytr, yv, yt = b.y[tr], b.y[va], b.y[te]
    qg_std, rho, pi, _ = load_geometry_targets(a.system)
    qg = np.load(Path("data_store/geometry") / a.system / "geometry.npz")["centers"]
    xg = np.c_[qg_std, norm_feature(qg)]
    meta = json.loads((Path("data_store/geometry") / a.system / "geometry.json").read_text())
    rank = int(meta["rank"])
    p0 = np.asarray(meta["projector"])
    if a.system == "ieee118_acpf":
        p = np.zeros((198, 198)); p0 = np.asarray(meta["projector"]); p[:99, :99] = p0; p[99:, 99:] = p0
        target_params = parameter_count_ga_nar(xtr.shape[1], ytr.shape[1])
    elif a.system == "kuramoto64":
        p = np.zeros((126, 126)); p[:63, :63] = p0; p[63:, 63:] = p0
        target_params = 855305
    else:
        p = np.zeros((32, 32)); p[:16, :16] = p0; p[16:, 16:] = np.eye(16)
        target_params = 948421
    if a.method == "ganar_randproj":
        pr, pi = _random_projector_and_pi(a.system, qg, rank, p0.shape[0], a.seed)
        p[:] = 0; p[:p0.shape[0], :p0.shape[0]] = pr
        if a.system == "kuramoto64": p[63:, 63:] = pr
        else: p[16:, 16:] = np.eye(16)
    use_int = a.method in {"ganr_int", "ganar_randproj", "uniformdepth", "prebackbone"}
    use_alloc = a.method in {"ganr_alloc", "ganar_randproj", "uniformdepth", "prebackbone"}
    if a.method in {"uniformdepth", "prebackbone"}:
        cls = GANRUniformDepth if a.method == "uniformdepth" else GANRPreBackbone
        model = cls(xtr.shape[1], ytr.shape[1], p)
        model, train = train_optimization_candidate(model, "O03", xtr, ytr, xv, yv, xg, rho, pi, seed=a.seed, epochs=a.epochs, use_int=True, use_alloc=True)
    elif a.method in {"pm_feature_matched", "pm_feature_capacity_matched", "pm_relu", "pm_swiglu"}:
        capacity_target = target_params
        if a.method == "pm_feature_capacity_matched":
            width = _width_for_target(xtr.shape[1], ytr.shape[1], "swiglu", capacity_target)
        elif a.method == "pm_feature_matched":
            width = _width_for_target(xtr.shape[1], ytr.shape[1], "swiglu", parameter_count_ga_nar(xtr.shape[1], ytr.shape[1]))
        elif a.method == "pm_relu":
            width = _width_for_target(xtr.shape[1], ytr.shape[1], "relu", capacity_target)
        else:
            width = _width_for_target(xtr.shape[1], ytr.shape[1], "swiglu", capacity_target)
        if a.method == "pm_relu":
            model = initialize_registered(ParameterMatchedReLU(xtr.shape[1], ytr.shape[1], width))
        else:
            model = initialize_registered(ParameterMatchedSwiGLU(xtr.shape[1], ytr.shape[1], width))
        train = train_model(model, xtr, ytr, xv, yv, epochs=a.epochs, seed=a.seed, x_geometry=xg, lr=1e-3)
    elif a.method == "pm_relu":
        width = _width_for_target(xtr.shape[1], ytr.shape[1], "relu", target_params)
        model = initialize_registered(ParameterMatchedReLU(xtr.shape[1], ytr.shape[1], width))
        train = train_model(model, xtr, ytr, xv, yv, epochs=a.epochs, seed=a.seed, x_geometry=xg, lr=1e-3)
    elif a.method == "pm_swiglu":
        width = _width_for_target(xtr.shape[1], ytr.shape[1], "swiglu", target_params)
        model = initialize_registered(ParameterMatchedSwiGLU(xtr.shape[1], ytr.shape[1], width))
        train = train_model(model, xtr, ytr, xv, yv, epochs=a.epochs, seed=a.seed, x_geometry=xg, lr=1e-3)
    else:
        cls = ResidualGeometryAdaptiveNAR if a.system == "nonlinear_heat_fem" else GeometryAdaptiveNonlinearRepresentation
        model = cls(xtr.shape[1], ytr.shape[1], p)
        model, train = train_optimization_candidate(
            model, "O03", xtr, ytr, xv, yv, xg, rho, pi,
            seed=a.seed, epochs=a.epochs, use_int=use_int, use_alloc=use_alloc)
    model = cast_evaluation_model_fp64(model)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    with torch.no_grad():
        pred = model(torch.tensor(xt, dtype=torch.float64, device=dev)).cpu().numpy()
    row = {
        "system": a.system, "method": a.method, "seed": a.seed,
        "feature_kind": feature_kind, "feature_dim": int(xtr.shape[1]),
        "feature_hash": hashlib.sha256(np.ascontiguousarray(xtr).tobytes()).hexdigest(),
        "mse_std": float(np.mean((pred - yt) ** 2)),
        "best_val": float(train["best_val"]), "train": train,
        "final_comparator_protocol": "ganar-final-feature-comparator-v1",
    }
    out = Path("optimization_outputs/final_comparators") / a.system / a.method / str(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "checkpoint.pt")
    (out / "metrics.json").write_text(json.dumps(row, indent=2, default=str))
    print(json.dumps({k: v for k, v in row.items() if k != "train"}, indent=2))


if __name__ == "__main__":
    main()
