"""Train on a coupled quadratic map using an analytic Jacobian action."""
import numpy as np
import torch

from ga_nar import GeometryAdaptiveSurrogate, build_response_geometry
from ga_nar.data import Benchmark
from ga_nar.training import fit, predict_batches


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    q = np.random.default_rng(0).normal(size=(256, 3))
    z = (q[:, 0] ** 2 + 0.2 * q[:, 0] * q[:, 1] + q[:, 2])[:, None]
    train, val, test = np.split(np.arange(len(q)), [192, 224])
    mu, scale = q[train].mean(0), q[train].std(0)
    offset, spread = z[train].mean(0), z[train].std(0)
    x = ((q - mu) / scale).astype("float32")
    y = ((z - offset) / spread).astype("float32")

    def jvp(point, vector):
        a, b, _ = mu + scale * point
        return np.dot([2 * a + 0.2 * b, 0.2 * a, 1], scale * vector) / spread

    centers = x[train[:48]]
    geometry = build_response_geometry(centers, jvp, directions_per_center=16)
    data = Benchmark("quadratic", x, y, train, val, test, centers,
                     geometry.intensity.astype("float32"), geometry.allocation.astype("float32"),
                     geometry.projector, mu, scale, offset, spread, {})
    model = GeometryAdaptiveSurrogate(3, 1, geometry.projector, activation="silu",
                                      hidden_dim=32, ff_width=64)
    fit(model, data, epochs=40, batch_size=32)
    prediction = predict_batches(model, x[test]) * spread + offset
    print(f"Response rank {geometry.rank}, test RMSE {np.sqrt(np.mean((prediction-z[test])**2)):.5f}")


if __name__ == "__main__":
    main()
