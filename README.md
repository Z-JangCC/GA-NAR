# GA-NAR

**Geometry-Adaptive Nonlinearity Allocation and Representation for Complex Physical Systems**

[Paper](https://github.com/Z-JangCC/GA-NAR/blob/Full/paper/GA-NAR.pdf) · [Quick start](#quick-start) · [Benchmarks](#physical-benchmarks) · [Reproducibility](#reproducibility) · [Data and checkpoints](https://github.com/Z-JangCC/GA-NAR/tree/Full)

GA-NAR is a PyTorch library for learning the map from physical parameters to equilibrium states. It uses changes in the physical solution Jacobian to guide where and how strongly a network modulates its activations. Once trained, the predictor needs only the input parameters.

![GA-NAR architecture showing physical response measurements, the controller and residual blocks](https://raw.githubusercontent.com/Z-JangCC/GA-NAR/465706af7e3812fd1b70b46e2bf3e34d1b025761/ganar_reproducibility/assets/figures/figure_1_architecture.png)

*Figure 1. The projector is fixed at inference. The controller predicts the modulation for each input and distributes it across the network.*

## Quick start

Use Python 3.10 or later. The CPU example builds the geometry of a coupled quadratic map, trains a four-block surrogate and reports held-out RMSE in the original state units. It generates its own data.

```bash
git clone --depth 1 --branch release https://github.com/Z-JangCC/GA-NAR.git
cd GA-NAR
python -m pip install -e .
python example.py
```

## How GA-NAR works

[Nonlinear Response Geometry Decomposition](src/ga_nar/geometry.py) (NRGD) measures how the Jacobian of the standardized solution map changes along a direction. It estimates a global dominant subspace and two local quantities, response intensity and the share of response in each subspace.

```math
\Delta_G^h(x,n)=\frac{J_G(x+hn)-J_G(x-hn)}{2h},
\qquad r_G^h(x,n)=\|\Delta_G^h(x,n)\|_F^2.
```

[Geometry-Adaptive Nonlinear Representation](src/ga_nar/model.py) (GANR) encodes both projected inputs. A shared controller mixes their layer projections and assigns a weight to each residual block. The shift preserves the activation family and follows the scale of the unshifted preactivation.

```math
\widetilde u_\ell=u_\ell+
\alpha_A\rho_\phi\sqrt{\beta_{\phi,\ell}}
\frac{a_\ell^{\mathrm{geo}}}{\mathrm{RMS}(a_\ell^{\mathrm{geo}})+\epsilon_A}
\mathrm{RMS}(u_\ell).
```

To integrate your own solver, provide training centers and a function returning the solution Jacobian applied to a vector, both in standardized coordinates. [The example](example.py) shows how to account for the input and state scales.

```python
from ga_nar import GeometryAdaptiveSurrogate, build_response_geometry

geometry = build_response_geometry(centers, jvp)
model = GeometryAdaptiveSurrogate(
    centers.shape[1], output_dim, geometry.projector, activation="swiglu"
)
prediction, controls = model(x, return_aux=True)
```

Use a batch of float32 tensors for `x`. The controller returns intensity (`rho`), subspace weights (`pi`) and depth weights (`beta`). Training supervises intensity and subspace allocation with NRGD targets. Prediction loss determines depth allocation.

<details>
<summary>Explore the physical response and the learned activation shifts</summary>

![Synthetic system response surface and local geometry](https://raw.githubusercontent.com/Z-JangCC/GA-NAR/465706af7e3812fd1b70b46e2bf3e34d1b025761/ganar_reproducibility/assets/figures/figure_8_synthetic_response.png)

*Figure 8. Coupling changes the fourth state even when the fourth input stays at zero. The maps distinguish response intensity from directional allocation.*

![SwiGLU output changes in four IEEE-118 residual blocks](https://raw.githubusercontent.com/Z-JangCC/GA-NAR/465706af7e3812fd1b70b46e2bf3e34d1b025761/ganar_reproducibility/assets/figures/figure_19_swiglu_activation.png)

*Figure 19. GANR shifts the SiLU gate and keeps the value branch fixed. Blue cells count signed changes in the gated product. Red curves show the RMS change within each preactivation bin.*

</details>

## Physical benchmarks

Download one system with curl and run a short training job. The downloader checks each file against the SHA-256 of the archived benchmark.

```bash
python benchmark.py kuramoto64
ga-nar train --system kuramoto64 --activation silu --epochs 1 --output runs/kuramoto
ga-nar evaluate --checkpoint runs/kuramoto/model.pt
```

| System | Dataset |
| --- | --- |
| IEEE-118 AC power flow | `ieee118_acpf` |
| Coupled oscillators | `kuramoto64` |
| Nonlinear heat conduction | `nonlinear_heat_fem` |

Choose `relu`, `gelu`, `silu`, `mish`, `softplus` or `swiglu`. For inference, supply an unstandardized NumPy array of shape `(samples, input_dim)`. The checkpoint stores the normalization and projector.

```bash
ga-nar predict --checkpoint runs/kuramoto/model.pt --input inputs.npy --output states.npy
```

## Reproducibility

The paper reports lower mean standardized MSE across 18 activation–system pairs. The archived paired models use an anchor correction. This package implements the layer-wise preactivation adapter. The [archive guide](https://github.com/Z-JangCC/GA-NAR/tree/Full#interpretation) documents the computation paths and two Heat FEM residual comparisons that change direction on replay.

```bash
python reproduce.py > statistics.json
python -m pip install -e '.[test]'
python -m pytest -q
```

The [compact records](evidence/) support offline aggregation across the paper. The report includes both the historical and replayed residuals for Table 3. For raw vectors, model replay and figure generation, retrieve the matching archive on demand. For example, the following checks the physical geometry controls in Table 11.

```bash
git clone --depth 1 --branch Full https://github.com/Z-JangCC/GA-NAR.git archive
cd archive
python -m pip install -e ./ganar_reproducibility matplotlib pypdf pymupdf pillow psutil pytest reportlab
python replay.py controls
```

See the [evidence map](https://github.com/Z-JangCC/GA-NAR/tree/Full#evidence-map) for all studies, hardware requirements and the distinction between recomputed metrics and recorded summaries.
