"""Low-label implicit-system stress test for sample-specific physical guidance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ganar_reproducibility.src.nonlinear_geometry.systems import ControlledImplicitSystem

from .local_physics_attribution import ExactLocalAnchorAdapter, descriptor_losses
from .models.baselines import MatchedActivation
from .training.trainer import order_for, seed_everything, train_model


SYSTEM_KWARGS = dict(state_dim=8, input_dim=8, alpha=0.4, coupling=0.5,
                     rank=4, condition=5.0, localization=2.0,
                     interaction=0.5, matrix_seed=1729)
VARIANTS = ("physical", "physical_mean", "shuffled", "prediction_only")


class DescriptorOnlyGateAdapter(nn.Module):
    """Only predicted rho/pi may vary the frozen anchor's four gate offsets."""

    def __init__(self, anchor, projector, scale):
        super().__init__()
        self.anchor = anchor
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("projector", torch.as_tensor(projector, dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(16, 64), nn.SiLU(),
                                     nn.Linear(64, 64), nn.SiLU())
        self.rho_head = nn.Linear(64, 1)
        self.pi_head = nn.Linear(64, 2)
        self.dominant = nn.Parameter(torch.randn(4, 256) * 0.02)
        self.complement = nn.Parameter(torch.randn(4, 256) * 0.02)
        self.scale = float(scale)
        self.last = None
        nn.init.zeros_(self.rho_head.weight)
        nn.init.zeros_(self.rho_head.bias)
        nn.init.zeros_(self.pi_head.weight)
        nn.init.zeros_(self.pi_head.bias)

    def _descriptors(self, x):
        # The projector is fixed across arms and visible only to the controller.
        p = self.projector.to(x)
        features = self.encoder(torch.cat((x @ p, x @ (torch.eye(8,device=x.device,dtype=x.dtype)-p)),dim=-1))
        rho = torch.sigmoid(self.rho_head(features)).squeeze(-1)
        pi = torch.softmax(self.pi_head(features), dim=-1)
        return rho, pi

    def forward(self, x, rho_override=None, pi_override=None):
        rho, pi = self._descriptors(x)
        used_rho = rho if rho_override is None else rho_override.to(rho)
        used_pi = pi if pi_override is None else pi_override.to(pi)
        h = self.anchor.stem(x)
        modulation_rms = []
        gate_rms = []
        for layer, block in enumerate(self.anchor.blocks):
            u = self.dominant[layer]
            u = u / torch.sqrt(u.square().mean() + 1e-8)
            v = self.complement[layer]
            v = v - (v*u).mean()*u
            v = v / torch.sqrt(v.square().mean() + 1e-8)
            direction = (torch.sqrt(used_pi[:, :1])*u +
                         torch.sqrt(used_pi[:, 1:])*v)
            modulation = self.scale*used_rho[:, None]*direction*0.5
            gate = block[0](self.anchor.norms[layer](h))
            h = h + block[2](block[1](gate + modulation))
            modulation_rms.append(modulation.square().mean().sqrt())
            gate_rms.append(gate.square().mean().sqrt())
        self.last = {"rho":rho,"pi":pi,
                     "modulation_rms":torch.stack(modulation_rms),
                     "gate_rms":torch.stack(gate_rms)}
        return self.anchor.output(h)


class KernelDescriptorGateAdapter(DescriptorOnlyGateAdapter):
    """Same active gate path with a frozen train-center descriptor regressor."""

    def __init__(self, anchor, projector, scale, centers, rho_target, pi_target,
                 gamma=32.0, ridge=1e-3):
        super().__init__(anchor, projector, scale)
        del self.encoder, self.rho_head, self.pi_head
        centers = np.asarray(centers[:, :2], dtype=np.float64)
        target = np.stack((rho_target, pi_target[:, 0]), axis=1)
        center = target.mean(axis=0)
        distance = ((centers[:, None, :] - centers[None, :, :])**2).sum(axis=-1)
        kernel = np.exp(-gamma*distance)
        dual = np.linalg.solve(kernel + ridge*np.eye(len(centers)), target-center)
        self.register_buffer("kernel_centers", torch.as_tensor(centers, dtype=torch.float32))
        self.register_buffer("kernel_dual", torch.as_tensor(dual, dtype=torch.float32))
        self.register_buffer("kernel_mean", torch.as_tensor(center, dtype=torch.float32))
        self.gamma = float(gamma)
        self.ridge = float(ridge)

    def _descriptors(self, x):
        squared = torch.cdist(x[:, :2], self.kernel_centers.to(x)).square()
        values = (torch.exp(-self.gamma*squared) @ self.kernel_dual.to(x)
                  + self.kernel_mean.to(x))
        rho = values[:, 0].clamp(1e-4, 1-1e-4)
        pi0 = values[:, 1].clamp(1e-4, 1-1e-4)
        return rho, torch.stack((pi0, 1-pi0), dim=1)


def _sample_operating_sweep(system, n, seed):
    q = system.sample_inputs(n, seed=seed, margin=0.1)
    q[:, 2:] = 0.0
    return q


def _jacobian(system, q, z):
    argument = system.localization * (z @ system.B.T + q @ system.C.T)
    gain = system.alpha * system.localization * (1.0 - np.tanh(argument)**2)
    jz = system.A[None] + gain[:, :, None] * system.B[None]
    pq = q @ system.P.T
    qq = q @ system.Q.T
    product_jacobian = (qq[:, :, None] * system.P[None] +
                        pq[:, :, None] * system.Q[None])
    jq = (system.D[None] + gain[:, :, None] * system.C[None] +
          system.interaction * np.einsum("ij,njk->nik", system.E, product_jacobian))
    return -np.linalg.solve(jz, jq)


def prepare(root: Path):
    system = ControlledImplicitSystem(**SYSTEM_KWARGS)
    qtrain = _sample_operating_sweep(system, 256, 1001)
    qval = _sample_operating_sweep(system, 256, 1002)
    qtest = _sample_operating_sweep(system, 1000, 1003)
    qgeo = _sample_operating_sweep(system, 2048, 1004)
    ztrain, _ = system.solve(qtrain)
    zval, _ = system.solve(qval)
    ztest, _ = system.solve(qtest)
    zmean = ztrain.mean(axis=0)
    zscale = np.maximum(ztrain.std(axis=0), 1e-6)
    h = 0.05
    scores = []
    for j in range(8):
        direction = np.eye(8)[j]
        qp, qm = qgeo+h*direction, qgeo-h*direction
        zp, _ = system.solve(qp)
        zm, _ = system.solve(qm)
        jp = _jacobian(system, qp, zp) / zscale[None, :, None]
        jm = _jacobian(system, qm, zm) / zscale[None, :, None]
        scores.append(np.sum(((jp-jm)/(2*h))**2, axis=(1,2)))
    scores = np.stack(scores, axis=1)
    geo_train = np.arange(len(qgeo)) % 4 != 0
    dominant = np.sort(np.argsort(scores[geo_train].mean(axis=0))[-4:])
    projector = np.diag(np.isin(np.arange(8), dominant).astype(float))
    total = scores.sum(axis=1)
    rho = total / (total + total[geo_train].mean())
    pi0 = scores[:, dominant].sum(axis=1) / total
    pi = np.stack((pi0, 1-pi0), axis=1)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "dataset.npz"
    np.savez_compressed(path, qtrain=qtrain, qval=qval, qtest=qtest,
                        ztrain=ztrain, zval=zval, ztest=ztest,
                        qgeo=qgeo, rho=rho, pi=pi, scores=scores,
                        projector=projector, zmean=zmean, zscale=zscale)
    manifest = {"system": SYSTEM_KWARGS, "operating_sweep": "q0,q1 uniform [-0.9,0.9]; q2:q7=0",
                "response_score": "sum squared Frobenius finite difference of exact implicit input Jacobian",
                "h": h, "dominant_axes": dominant.tolist(),
                "rho_sd": float(rho.std()), "pi_dominant_sd": float(pi0.std()),
                "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "test_access_for_selection": False}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train_anchor(root, seed, labels):
    data = np.load(root / "dataset.npz")
    seed_everything(seed)
    model = MatchedActivation(8, 8, "relu")
    ytrain = (data["ztrain"][:labels]-data["zmean"])/data["zscale"]
    yval = (data["zval"]-data["zmean"])/data["zscale"]
    result = train_model(model, data["qtrain"][:labels], ytrain,
                         data["qval"], yval, epochs=300, patience=80,
                         batch_size=64, lr_max=1e-3, seed=seed)
    out = root / "anchors" / str(labels) / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), out / "checkpoint.pt")
    row = {"labels": labels, "seed": seed, "val_mse": result.best_val,
           "best_epoch": result.best_epoch, "epochs_completed": result.epochs_completed}
    (out / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def train_adapter(root, seed, labels, variant, scale, epochs, test=False,
                  aux_weight=1.0, adapter="full_geometry", aux_loss_mode="raw",
                  learnable_layer_gain=False, run_tag=None):
    if variant not in VARIANTS:
        raise ValueError(variant)
    data = np.load(root / "dataset.npz")
    anchor_path = root / "anchors" / str(labels) / str(seed) / "checkpoint.pt"
    if not anchor_path.exists():
        train_anchor(root, seed, labels)
    anchor_row = json.loads(anchor_path.with_name("metrics.json").read_text())
    seed_everything(seed)
    torch.set_num_threads(1)
    anchor = MatchedActivation(8, 8, "relu")
    anchor.load_state_dict(torch.load(anchor_path, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geo_train = np.flatnonzero(np.arange(len(data["qgeo"])) % 4 != 0)
    geo_val = np.flatnonzero(np.arange(len(data["qgeo"])) % 4 == 0)
    rho = data["rho"][geo_train].copy()
    pi = data["pi"][geo_train].copy()
    permutation_hash = None
    if variant == "shuffled":
        permutation = np.random.default_rng(20261118+seed).permutation(len(geo_train))
        rho, pi = rho[permutation], pi[permutation]
        permutation_hash = hashlib.sha256(np.ascontiguousarray(permutation).view(np.uint8)).hexdigest()
    elif variant == "physical_mean":
        rho[:] = rho.mean()
        pi[:] = pi.mean(axis=0)
    elif variant == "prediction_only" and adapter == "kernel_descriptor":
        rho[:] = 0.5
        pi[:] = 0.5
    if adapter == "kernel_descriptor":
        model = KernelDescriptorGateAdapter(anchor, data["projector"], scale,
                                            data["qgeo"][geo_train], rho, pi)
    elif adapter == "descriptor_only":
        model = DescriptorOnlyGateAdapter(anchor, data["projector"], scale)
    elif adapter == "full_geometry":
        model = ExactLocalAnchorAdapter(anchor, data["projector"], scale=scale,
                                        learnable_layer_gain=learnable_layer_gain)
    else:
        raise ValueError(adapter)
    model = model.to(device).float()
    xt = torch.as_tensor(data["qtrain"][:labels], dtype=torch.float32, device=device)
    yt = torch.as_tensor((data["ztrain"][:labels]-data["zmean"])/data["zscale"],
                         dtype=torch.float32, device=device)
    xg = torch.as_tensor(data["qgeo"][geo_train], dtype=torch.float32, device=device)
    rt = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi, dtype=torch.float32, device=device)
    rho_target_sd = (float(max(data["rho"][geo_train].std(), 1e-3))
                     if variant != "prediction_only" else 1.0)
    pi_target_sd = (float(max(data["pi"][geo_train, 0].std(), 1e-3))
                    if variant != "prediction_only" else 1.0)
    pred_scale = 0.1 / anchor_row["val_mse"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    steps = int(np.ceil(labels/64))
    for epoch in range(epochs):
        model.train()
        pred_order = order_for(seed, epoch, labels, "controlled_local_pred")
        geo_order = order_for(seed, epoch, len(xg), "controlled_local_geo")
        for step in range(steps):
            ids = pred_order[step*64:(step+1)*64]
            gids = geo_order[(np.arange(len(ids))+step*64) % len(xg)]
            pred = model(xt[ids])
            loss = pred_scale * (pred-yt[ids]).square().mean()
            if variant != "prediction_only" and adapter != "kernel_descriptor":
                model(xg[gids])
                aux = model.last
                rho_loss, pi_loss = descriptor_losses(
                    aux, rt[gids], pt[gids], rho_target_sd, pi_target_sd,
                    aux_loss_mode)
                loss = loss + aux_weight * (rho_loss + pi_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
            opt.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        xv = torch.as_tensor(data["qval"], dtype=torch.float32, device=device)
        yv = torch.as_tensor((data["zval"]-data["zmean"])/data["zscale"],
                             dtype=torch.float32, device=device)
        val_mse = float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(data["qgeo"][geo_val],dtype=torch.float32,device=device))
        aux = model.last
        rho_pred = aux["rho"].cpu().numpy()
        pi_pred = aux["pi"].cpu().numpy()
        ratios = (aux["modulation_rms"]/aux["gate_rms"]).cpu().numpy().tolist()
    row = {"protocol":"controlled-exact-local-stress-v1", "seed":seed,"labels":labels,
           "variant":variant,"scale":scale,"epochs":epochs,"val_mse":val_mse,
           "adapter":adapter,
           "aux_weight":aux_weight,
           "aux_loss_mode":aux_loss_mode,
           "learnable_layer_gain":bool(learnable_layer_gain),
           "rho_rmse_heldout":float(np.mean((rho_pred-data["rho"][geo_val])**2)**.5),
           "pi_rmse_heldout":float(np.mean((pi_pred-data["pi"][geo_val])**2)**.5),
           "rho_constant_rmse_heldout":float(np.mean((data["rho"][geo_val]-data["rho"][geo_train].mean())**2)**.5),
           "pi_constant_rmse_heldout":float(np.mean((data["pi"][geo_val]-data["pi"][geo_train].mean(axis=0))**2)**.5),
           "modulation_gate_rms_ratio":ratios,"anchor_val_mse":anchor_row["val_mse"],
           "prediction_loss_scale":pred_scale,"target_permutation_sha256":permutation_hash,
           "geometry_train_count":len(geo_train),"geometry_heldout_count":len(geo_val),
           "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    if test:
        with torch.no_grad():
            xte = torch.as_tensor(data["qtest"],dtype=torch.float32,device=device)
            yte = torch.as_tensor((data["ztest"]-data["zmean"])/data["zscale"],
                                  dtype=torch.float32,device=device)
            pred = model(xte)
            rho_hat = model.last["rho"].detach()
            pi_hat = model.last["pi"].detach()
            shuffled = model(xte,rho_override=rho_hat.roll(1,dims=0),
                             pi_override=pi_hat.roll(1,dims=0))
            mean = model(xte,rho_override=torch.full_like(rho_hat,float(data["rho"][geo_train].mean())),
                         pi_override=torch.as_tensor(data["pi"][geo_train].mean(axis=0),dtype=pred.dtype,device=device).expand_as(pi_hat))
            row["test_mse"] = float((pred-yte).square().mean().cpu())
            row["test_mse_shuffled_intervention"] = float((shuffled-yte).square().mean().cpu())
            row["test_mse_mean_intervention"] = float((mean-yte).square().mean().cpu())
            row["prediction_rms_change_shuffled"] = float((shuffled-pred).square().mean().sqrt().cpu())
            row["prediction_rms_change_mean"] = float((mean-pred).square().mean().sqrt().cpu())
            system = ControlledImplicitSystem(**SYSTEM_KWARGS)
            for name, prediction in (("natural",pred),("shuffled",shuffled),("mean",mean)):
                z = prediction.cpu().numpy()*data["zscale"]+data["zmean"]
                residual = system.residual(z,data["qtest"])
                row[f"test_residual_{name}"] = float(np.mean(residual**2)**.5)
    adapter_name = run_tag or ("descriptor_only_v2" if adapter=="descriptor_only" else adapter)
    out = (root / "runs" / adapter_name / str(labels) / f"scale_{scale:g}" /
           f"aux_{aux_weight:g}" / variant / str(seed))
    out.mkdir(parents=True,exist_ok=True)
    torch.save(model.cpu().state_dict(),out/"checkpoint.pt")
    (out/"metrics.json").write_text(json.dumps(row,indent=2)+"\n")
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("ganar_lw_controlled_local_stress"))
    parser.add_argument("--stage",choices=("prepare","anchor","adapter"),required=True)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--labels",type=int,default=128)
    parser.add_argument("--variant",choices=VARIANTS,default="physical")
    parser.add_argument("--scale",type=float,default=.15)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--aux-weight",type=float,default=1.0)
    parser.add_argument("--adapter",choices=("full_geometry","descriptor_only","kernel_descriptor"),default="full_geometry")
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--aux-loss-mode",choices=("raw","variance_normalized"),default="raw")
    parser.add_argument("--learnable-layer-gain",action="store_true")
    parser.add_argument("--run-tag",default=None)
    args=parser.parse_args()
    if args.stage=="prepare": result=prepare(args.root)
    elif args.stage=="anchor":result=train_anchor(args.root,args.seed,args.labels)
    else:result=train_adapter(args.root,args.seed,args.labels,args.variant,args.scale,
                              args.epochs,args.test,args.aux_weight,args.adapter,
                              args.aux_loss_mode,args.learnable_layer_gain,args.run_tag)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
