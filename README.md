# GA-NAR

**Geometry-Adaptive Nonlinearity Allocation and Representation for Complex Physical Systems**

[Paper](https://github.com/Z-JangCC/GA-NAR/blob/Full/paper/GA-NAR.pdf) · [Results](#benchmark-results) · [Quick start](#quick-start) · [Reproducibility](#reproducibility) · [Data and checkpoints](https://github.com/Z-JangCC/GA-NAR/tree/Full#data-retrieval)

GA-NAR is a PyTorch library for predicting the equilibrium state of a physical system from its parameters. It learns how strongly to shift each nonlinear layer for a given input. Physical Jacobian measurements guide training. At inference, the network predicts the shifts from the input alone.

## Overview

A power grid can operate at two points with nearly identical voltage magnitudes yet respond differently to a change in load. GA-NAR uses this variation in sensitivity to guide a neural surrogate.

- **Nonlinear Response Geometry Decomposition (NRGD)** identifies input directions along which sensitivity changes most consistently. It also measures the strength and directional distribution of that change at each operating point.
- **Geometry-Adaptive Nonlinear Representation (GANR)** encodes the dominant and complementary directions separately. A shared controller mixes the two representations and distributes their contribution across the residual blocks.

<p align="center">
  <a href="docs/figures/architecture.png"><img src="docs/figures/architecture.png" width="960" alt="NRGD supplies a projector and training targets to GANR, which shifts the preactivations of the residual backbone."></a>
</p>

**Figure 1. GA-NAR architecture.** Dashed arrows show the physical measurements used during training. Solid arrows trace the prediction path, including the fixed projector and the learned controller.

## Method

### Nonlinear response geometry

Let $q$ denote physical parameters and $z$ the state satisfying $\mathcal F(z,q)=0$. In coordinates standardized using training data, the local solution map is $y=G(x)$. Its Jacobian describes the sensitivity of the state to changes in the input. NRGD measures how this Jacobian varies over a finite step $h$ along a unit direction $n$.

```math
\Delta_G^h(x,n)=\frac{J_G(x+hn)-J_G(x-hn)}{2h},
\qquad r_G^h(x,n)=\|\Delta_G^h(x,n)\|_F^2.
```

[The geometry estimator](src/ga_nar/geometry.py) uses random sign vectors $v_k$ to estimate this response from Jacobian-vector products. It weights each sampled direction $s_{ij}$ by its response at training center $x_i$.

```math
\begin{aligned}
\widehat r_G^h(x,n)&=\frac{1}{K_H}\sum_{k=1}^{K_H}\|\Delta_G^h(x,n)v_k\|_2^2,\\
\widehat S_G&=\frac{1}{N_G K_S}\sum_{i=1}^{N_G}\sum_{j=1}^{K_S}
\widehat r_G^{h_\pi}(x_i,s_{ij})\,s_{ij}s_{ij}^{\top}.
\end{aligned}
```

Here $N_G$ counts training centers, $K_S$ counts directions per center and $K_H$ counts probes per direction. The estimator normalizes the moment by its trace, applies the spherical backprojection and projects the eigenvalues onto the probability simplex. For input dimension $d$, the leading eigenvectors form the **Dominant Nonlinear-Response Subspace**. By default, $R$ is the smallest rank that captures at least 90% of the projected spectral mass.

```math
\widehat M_G=\Pi_{\Delta_+}\left(
\frac{(d+2)\widehat S_G/\mathrm{tr}(\widehat S_G)-I_d}{2}
\right),\qquad P_R=U_{1:R}U_{1:R}^{\top}.
```

The projector is shared across inputs. Two local targets describe what changes with the operating point. **Intensity** compares the total response $\tau_G$ with its training mean $\bar\tau$. **Allocation** gives the shares of the dimension-corrected response totals in the two subspaces.

```math
\rho_G^\star(x)=\frac{\tau_G(x)}{\tau_G(x)+\bar\tau},
\qquad
\pi_G^\star(x)=\frac{(\tau_{G,R}(x),\tau_{G,\perp}(x))}
{\tau_{G,R}(x)+\tau_{G,\perp}(x)}.
```

<p align="center">
  <a href="docs/figures/response-geometry.png"><img src="docs/figures/response-geometry.png" width="720" alt="Six panels show a coupled state surface, directional probes, Jacobian variation, local intensity, subspace allocation and responses at three operating points."></a>
</p>

**Figure 8. Response geometry of a synthetic implicit system.** The fourth state varies even with the fourth input fixed at zero. Compare panels (d) and (e). The bands of high intensity have a different spatial pattern from the regions where the dominant subspace accounts for most of the response.

### Layer-wise modulation

[GANR](src/ga_nar/model.py) encodes both components of the standardized input. The controller reads the input and both codes once per sample. It predicts an intensity $\rho$, two branch weights $\pi$ and a distribution $\beta$ over the four blocks.

```math
e_R=E_R(P_Rx),\qquad e_\perp=E_\perp((I_d-P_R)x),
\qquad \sum_{\ell=1}^{L}\beta_\ell=1.
```

Each branch projection combines a fixed matrix with a trainable low-rank update. The controller mixes the projected codes, then scales the shift relative to the root-mean-square (RMS) magnitude of the block's preactivation $u_\ell$.

```math
\begin{aligned}
\mathcal P_{\ell,b}(e_b)&=(H_{\ell,b}+U_{\ell,b}V_{\ell,b}^{\top})e_b,\\
a_\ell&=\sqrt{\pi_R}\,\mathcal P_{\ell,R}(e_R)
+\sqrt{\pi_\perp}\,\mathcal P_{\ell,\perp}(e_\perp),\\
\delta_\ell&=\alpha_A\rho\sqrt{\beta_\ell}\,
\frac{a_\ell}{\mathrm{RMS}(a_\ell)+\epsilon_A}\,\mathrm{RMS}(u_\ell),\\
\widetilde u_\ell&=u_\ell+\delta_\ell.
\end{aligned}
```

ReLU, GELU, SiLU, Mish and Softplus act directly on the shifted preactivation. For SwiGLU, GANR shifts only the SiLU gate. With the value branch $v_\ell$ held fixed, the change in the gated product is

```math
d_\ell=\left[\mathrm{SiLU}(u_\ell+\delta_\ell)-\mathrm{SiLU}(u_\ell)\right]\odot v_\ell.
```

<p align="center">
  <a href="docs/figures/swiglu.png"><img src="docs/figures/swiglu.png" width="850" alt="Four IEEE-118 residual blocks with signed SwiGLU output changes in blue and RMS magnitudes in red."></a>
</p>

**Figure 19. SwiGLU on IEEE-118.** Each blue hexagon counts validation samples and gate coordinates with similar preactivations and signed changes. The red curve shows the RMS change within each preactivation bin. In block 3, the curve rises sharply near zero, where the blue distribution spreads in both directions. The vertical scales differ across blocks.

### Training objective

[Training](src/ga_nar/training.py) combines standardized prediction MSE with intensity MSE and squared Hellinger distance for the two allocation weights. Only training centers supply descriptor targets. The depth weights learn through prediction loss.

```math
\mathcal L=\mathcal L_{\mathrm{pred}}
+\lambda_\rho\,\mathbb E[(\rho-\rho_G^\star)^2]
+\frac{\lambda_\pi}{2}\,\mathbb E\!\left[\sum_{b\in\{R,\perp\}}
(\sqrt{\pi_b}-\sqrt{\pi_{G,b}^\star})^2\right].
```

## Benchmark results

Table 14 isolates the effect of physical descriptor supervision. Within each system, both models use the same projector, architecture, initialization, state labels and training budget. Adding NRGD supervision lowered mean standardized test MSE in all four comparisons.

| System | Prediction-only GANR | NRGD-supervised GANR | MSE reduction |
| :--- | ---: | ---: | ---: |
| IEEE-118 AC power flow | 4.68250e−6 | **3.77565e−6** | 19.37% |
| Kuramoto-64 | 2.35050e−4 | **2.27533e−4** | 3.20% |
| Nonlinear heat conduction | 2.37818e−6 | **2.36088e−6** | 0.73% |
| Controlled implicit system | 1.81080e−3 | **1.70073e−3** | 6.08% |

Each entry averages [three paired seeds](evidence/supervision.csv). The IEEE-118 comparison uses 256 continuation labels after shared pretraining. The controlled system averages two independent evaluation sets within each seed.

## Quick start

Use Python 3.10 or later. The CPU example builds the geometry of a coupled quadratic map, trains a four-block surrogate and reports held-out RMSE in the original state units. It generates its own data.

```bash
git clone --depth 1 --branch release https://github.com/Z-JangCC/GA-NAR.git
cd GA-NAR
python -m pip install -e .
python example.py
```

### Using your own system

To integrate your own solver, provide training centers and a function returning the solution Jacobian applied to a vector, both in standardized coordinates. [The example](example.py) shows how to account for the input and state scales.

```python
from ga_nar import GeometryAdaptiveSurrogate, build_response_geometry

geometry = build_response_geometry(centers, jvp)
model = GeometryAdaptiveSurrogate(
    centers.shape[1], output_dim, geometry.projector, activation="swiglu"
)
prediction, controls = model(x, return_aux=True)
```

Use a two-dimensional float32 tensor for `x`. Inspect `controls["rho"]`, `controls["pi"]` and `controls["beta"]` to see the predicted intensity, branch weights and depth weights for each sample.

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

Run [reproduce.py](reproduce.py) to aggregate the [published records](evidence/) offline. The report includes seed statistics, paired comparisons and both recorded and recomputed residuals for Table 3.

```bash
python reproduce.py > statistics.json
python -m pip install -e '.[test]'
python -m pytest -q
```

The [Full archive](https://github.com/Z-JangCC/GA-NAR/tree/Full) provides the original checkpoints, physical measurements and figure scripts. To replay the geometry controls in Table 11, run the following commands in a separate environment.

```bash
git clone --depth 1 --branch Full https://github.com/Z-JangCC/GA-NAR.git archive
cd archive
python -m pip install -e ./ganar_reproducibility matplotlib pypdf pymupdf pillow psutil pytest reportlab
python replay.py controls
```

See the [evidence map](https://github.com/Z-JangCC/GA-NAR/tree/Full#evidence-map) for each study and its hardware requirements. The [Table 3 audit](https://github.com/Z-JangCC/GA-NAR/tree/Full#interpretation) explains how the archived anchor correction differs from the layer-wise adapter and documents how two Heat FEM residual comparisons change direction on replay.
