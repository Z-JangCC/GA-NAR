# GA-NAR

**Geometry-Adaptive Nonlinearity Allocation and Representation for Complex Physical Systems**

[Paper](https://github.com/Z-JangCC/GA-NAR/blob/Full/paper/GA-NAR.pdf) · [Results](#benchmark-results) · [Quick start](#quick-start) · [Reproducibility](#reproducibility) · [Data and checkpoints](https://github.com/Z-JangCC/GA-NAR/tree/Full#data-retrieval)

GA-NAR is a PyTorch library for learning equilibrium states of implicit physical systems. It uses physical sensitivities during training to learn input-dependent preactivation shifts. Inference requires only the system parameters.

<p align="center">
  <a href="docs/figures/architecture.png"><img src="docs/figures/architecture.png" width="960" alt="NRGD supplies a projector and training targets to GANR, which shifts the preactivations of the residual backbone."></a>
</p>

**GA-NAR architecture.** Solid arrows denote the forward pass. Dashed arrows denote training-only inputs.

## Method

### Nonlinear Response Geometry Decomposition (NRGD)

For a physical system $\mathcal F(z,q)=0$, let $y=G(x)$ map standardized parameters to standardized states. NRGD measures the change in the solution Jacobian along a unit direction $n$ at scale $h$.

```math
\Delta_G^h(x,n)=\frac{J_G(x+hn)-J_G(x-hn)}{2h},
\qquad r_G^h(x,n)=\|\Delta_G^h(x,n)\|_F^2.
```

[NRGD](src/ga_nar/geometry.py) estimates directional responses using $K_H$ random sign probes $v_k$ per direction. It aggregates $K_S$ directions per center over $N_G$ training centers.

```math
\begin{aligned}
\widehat r_G^h(x,n)&=\frac{1}{K_H}\sum_{k=1}^{K_H}\|\Delta_G^h(x,n)v_k\|_2^2,\\
\widehat S_G&=\frac{1}{N_G K_S}\sum_{i=1}^{N_G}\sum_{j=1}^{K_S}
\widehat r_G^{h_\pi}(x_i,s_{ij})\,s_{ij}s_{ij}^{\top}.
\end{aligned}
```

In $d$ input dimensions, spherical backprojection followed by eigenvalue projection onto the probability simplex yields $\widehat M_G$. The default rank $R$ retains at least 90% of its spectral mass.

```math
\widehat M_G=\Pi_{\Delta_+}\left(
\frac{(d+2)\widehat S_G/\mathrm{tr}(\widehat S_G)-I_d}{2}
\right),\qquad P_R=U_{1:R}U_{1:R}^{\top}.
```

The dominant subspace projector $P_R$ is fixed across inputs. Local intensity compares total response $\tau_G$ with its training mean $\bar\tau$. Local allocation splits the response between the dominant subspace and its complement using dimension-corrected totals.

```math
\rho_G^\star(x)=\frac{\tau_G(x)}{\tau_G(x)+\bar\tau},
\qquad
\pi_G^\star(x)=\frac{(\tau_{G,R}(x),\tau_{G,\perp}(x))}
{\tau_{G,R}(x)+\tau_{G,\perp}(x)}.
```

<p align="center">
  <a href="docs/figures/response-geometry.png"><img src="docs/figures/response-geometry.png" width="720" alt="Six panels show a coupled state surface, directional probes, Jacobian variation, local intensity, subspace allocation and responses at three operating points."></a>
</p>

**Synthetic implicit system.** Parameter coupling changes $z_4$ even at $q_4=0$. The intensity and allocation maps peak in different regions.

### Geometry-Adaptive Nonlinear Representation (GANR)

[GANR](src/ga_nar/model.py) encodes the two subspaces separately. A shared controller predicts intensity $\rho$, branch weights $\pi$ and depth weights $\beta$ from the input and both codes.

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

**SwiGLU on IEEE-118.** Blue hexagons show the density of signed output changes across validation samples and gate coordinates. Red curves show RMS change by preactivation bin. Vertical scales vary by block.

### Training objective

[Training](src/ga_nar/training.py) combines standardized prediction MSE with intensity MSE and squared Hellinger distance for the two allocation weights. Only training centers supply descriptor targets. The depth weights learn through prediction loss.

```math
\mathcal L=\mathcal L_{\mathrm{pred}}
+\lambda_\rho\,\mathbb E[(\rho-\rho_G^\star)^2]
+\frac{\lambda_\pi}{2}\,\mathbb E\!\left[\sum_{b\in\{R,\perp\}}
(\sqrt{\pi_b}-\sqrt{\pi_{G,b}^\star})^2\right].
```

## Benchmark results

### Activation benchmarks

The archived paired models reduced test MSE in all 18 comparisons, with the largest reduction on Kuramoto-64 using ReLU (94.3%). Reported physical residuals decreased in 15 comparisons.

Values are mean ± sample SD over three paired seeds. Residual scales are system-specific.

<table>
  <thead>
    <tr><th rowspan="2">System</th><th rowspan="2">Activation</th><th colspan="3">Test MSE ↓ (×10⁻⁴)</th><th colspan="2">Physical residual ↓ (×10⁻³)</th></tr>
    <tr><th>Baseline</th><th>GA-NAR</th><th>Reduction ↑</th><th>Baseline</th><th>GA-NAR</th></tr>
  </thead>
  <tbody>
    <tr><th rowspan="6" align="left">IEEE-118</th><td>ReLU</td><td align="right">0.0259±0.0021</td><td align="right"><strong>0.0238±0.0018</strong></td><td align="right">8.1%</td><td align="right">8.0308±0.5511</td><td align="right"><strong>6.9492±0.3613</strong></td></tr>
    <tr><td>GELU</td><td align="right">0.0399±0.0007</td><td align="right"><strong>0.0353±0.0007</strong></td><td align="right">11.5%</td><td align="right">10.6149±0.1277</td><td align="right"><strong>9.2665±0.1581</strong></td></tr>
    <tr><td>SiLU</td><td align="right">0.0435±0.0012</td><td align="right"><strong>0.0381±0.0014</strong></td><td align="right">12.4%</td><td align="right">11.3935±0.2659</td><td align="right"><strong>9.7841±0.4621</strong></td></tr>
    <tr><td>Mish</td><td align="right">0.0381±0.0013</td><td align="right"><strong>0.0337±0.0012</strong></td><td align="right">11.5%</td><td align="right">10.5189±0.2380</td><td align="right"><strong>8.9520±0.3089</strong></td></tr>
    <tr><td>Softplus</td><td align="right">0.0471±0.0023</td><td align="right"><strong>0.0449±0.0024</strong></td><td align="right">4.7%</td><td align="right">9.8486±0.0706</td><td align="right"><strong>9.5740±0.1361</strong></td></tr>
    <tr><td>SwiGLU</td><td align="right">0.0182±0.0008</td><td align="right"><strong>0.0144±0.0006</strong></td><td align="right">20.9%</td><td align="right">8.5458±0.0817</td><td align="right"><strong>6.2811±0.2028</strong></td></tr>
    <tr><th rowspan="6" align="left">Kuramoto-64</th><td>ReLU</td><td align="right">186.7747±2.5028</td><td align="right"><strong>10.6688±1.4531</strong></td><td align="right">94.3%</td><td align="right">39.1765±2.2247</td><td align="right"><strong>27.9715±2.8399</strong></td></tr>
    <tr><td>GELU</td><td align="right">3.2497±0.4064</td><td align="right"><strong>3.1903±0.4001</strong></td><td align="right">1.8%</td><td align="right">12.0207±0.0825</td><td align="right"><strong>11.9496±0.0643</strong></td></tr>
    <tr><td>SiLU</td><td align="right">2.2618±0.0834</td><td align="right"><strong>2.2146±0.0736</strong></td><td align="right">2.1%</td><td align="right">11.6913±0.1073</td><td align="right"><strong>11.6352±0.0895</strong></td></tr>
    <tr><td>Mish</td><td align="right">2.4429±0.0922</td><td align="right"><strong>2.3912±0.0883</strong></td><td align="right">2.1%</td><td align="right">11.9841±0.0239</td><td align="right"><strong>11.8982±0.0326</strong></td></tr>
    <tr><td>Softplus</td><td align="right">3.8716±0.0707</td><td align="right"><strong>3.8198±0.0695</strong></td><td align="right">1.3%</td><td align="right">12.4950±0.0709</td><td align="right"><strong>12.4272±0.0590</strong></td></tr>
    <tr><td>SwiGLU</td><td align="right">236.0363±7.0771</td><td align="right"><strong>47.0842±0.8463</strong></td><td align="right">80.1%</td><td align="right">68.2155±5.7656</td><td align="right"><strong>64.4192±5.2922</strong></td></tr>
    <tr><th rowspan="6" align="left">Heat FEM</th><td>ReLU</td><td align="right">0.0239±0.0007</td><td align="right"><strong>0.0234±0.0007</strong></td><td align="right">2.1%</td><td align="right"><strong>0.0401±0.0011</strong></td><td align="right">0.0402±0.0011</td></tr>
    <tr><td>GELU</td><td align="right">0.0448±0.0008</td><td align="right"><strong>0.0436±0.0009</strong></td><td align="right">2.7%</td><td align="right">0.0647±0.0010</td><td align="right"><strong>0.0643±0.0010</strong></td></tr>
    <tr><td>SiLU</td><td align="right">0.0418±0.0014</td><td align="right"><strong>0.0406±0.0014</strong></td><td align="right">2.9%</td><td align="right">0.0624±0.0010</td><td align="right"><strong>0.0620±0.0010</strong></td></tr>
    <tr><td>Mish</td><td align="right">0.0465±0.0019</td><td align="right"><strong>0.0450±0.0018</strong></td><td align="right">3.2%</td><td align="right">0.0653±0.0009</td><td align="right"><strong>0.0648±0.0009</strong></td></tr>
    <tr><td>Softplus</td><td align="right">0.0446±0.0006</td><td align="right"><strong>0.0148±0.0005</strong></td><td align="right">66.8%</td><td align="right"><strong>0.0720±0.0005</strong></td><td align="right">0.1169±0.0033</td></tr>
    <tr><td>SwiGLU</td><td align="right">0.0173±0.0010</td><td align="right"><strong>0.0170±0.0010</strong></td><td align="right">1.7%</td><td align="right"><strong>0.0378±0.0009</strong></td><td align="right">0.0379±0.0009</td></tr>
  </tbody>
</table>

The [archived models](https://github.com/Z-JangCC/GA-NAR/tree/Full#interpretation) used an anchor correction. The Python package implements the layer-wise preactivation adapter.

[Results by seed](evidence/activations.csv) · [Reported and replayed residuals](evidence/residuals.csv)

### Neural operators and physics-informed networks

GA-NAR reduced mean test MSE in all nine comparisons with the original backbone and in eight of nine comparisons with the equal-capacity random-projector control.

Results are averaged over three paired seeds.

<table>
  <thead>
    <tr><th rowspan="2">System</th><th rowspan="2">Backbone</th><th colspan="3">Test MSE ↓</th><th colspan="2">MSE reduction ↑</th></tr>
    <tr><th>Original</th><th>+GA-NAR</th><th>Random</th><th>vs. original</th><th>vs. random</th></tr>
  </thead>
  <tbody>
    <tr><th rowspan="3" align="left">IEEE-118</th><td>DeepONet</td><td align="right">1.162093e-5</td><td align="right"><strong>1.150771e-5</strong></td><td align="right">1.161483e-5</td><td align="right">+0.97%</td><td align="right">+0.92%</td></tr>
    <tr><td>FNO-1D</td><td align="right">1.053946e-5</td><td align="right"><strong>9.005099e-6</strong></td><td align="right">9.023167e-6</td><td align="right">+14.56%</td><td align="right">+0.20%</td></tr>
    <tr><td>PINN</td><td align="right">9.877070e-5</td><td align="right"><strong>9.669337e-5</strong></td><td align="right">9.875704e-5</td><td align="right">+2.10%</td><td align="right">+2.09%</td></tr>
    <tr><th rowspan="3" align="left">Kuramoto-64</th><td>DeepONet</td><td align="right">1.767051e-2</td><td align="right"><strong>1.678558e-2</strong></td><td align="right">1.767168e-2</td><td align="right">+5.01%</td><td align="right">+5.01%</td></tr>
    <tr><td>FNO-1D</td><td align="right">7.215122e-3</td><td align="right">7.161206e-3</td><td align="right"><strong>7.159552e-3</strong></td><td align="right">+0.75%</td><td align="right">-0.02%</td></tr>
    <tr><td>PINN</td><td align="right">1.737157e-3</td><td align="right"><strong>1.088454e-3</strong></td><td align="right">1.089321e-3</td><td align="right">+37.34%</td><td align="right">+0.08%</td></tr>
    <tr><th rowspan="3" align="left">Heat FEM</th><td>DeepONet</td><td align="right">4.300818e-6</td><td align="right"><strong>4.298852e-6</strong></td><td align="right">4.299606e-6</td><td align="right">+0.05%</td><td align="right">+0.02%</td></tr>
    <tr><td>FNO-2D</td><td align="right">3.459924e-6</td><td align="right"><strong>3.273480e-6</strong></td><td align="right">3.321364e-6</td><td align="right">+5.39%</td><td align="right">+1.44%</td></tr>
    <tr><td>PINN</td><td align="right">1.865184e-4</td><td align="right"><strong>1.315994e-4</strong></td><td align="right">1.421128e-4</td><td align="right">+29.44%</td><td align="right">+7.40%</td></tr>
  </tbody>
</table>

[Results by seed](evidence/operators.csv) · [Checkpoints and evaluation data](https://github.com/Z-JangCC/GA-NAR/tree/Full#data-retrieval)

## Quick start

Requires Python 3.10 or later. The [CPU example](example.py) generates a coupled quadratic dataset, trains a four-block surrogate and reports test RMSE in physical units.

```bash
git clone --depth 1 --branch release https://github.com/Z-JangCC/GA-NAR.git
cd GA-NAR
python -m pip install -e .
python example.py
```

### Using your own system

Supply standardized training centers and a Jacobian-vector product function, `jvp(point, vector)`, in standardized coordinates.

```python
from ga_nar import GeometryAdaptiveSurrogate, build_response_geometry

geometry = build_response_geometry(centers, jvp)
model = GeometryAdaptiveSurrogate(
    centers.shape[1], output_dim, geometry.projector, activation="swiglu"
)
prediction, controls = model(x, return_aux=True)
```

`x` is a float32 tensor of shape `(batch_size, input_dim)`. The returned controls are `rho` (intensity), `pi` (subspace weights) and `beta` (depth weights).

## Physical benchmarks

[benchmark.py](benchmark.py) downloads the selected system with curl and verifies SHA-256 checksums.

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

Supported activations include `relu`, `gelu`, `silu`, `mish`, `softplus` and `swiglu`. The checkpoint includes the normalization statistics and projector. Prediction takes an unstandardized NumPy array of shape `(samples, input_dim)`.

```bash
ga-nar predict --checkpoint runs/kuramoto/model.pt --input inputs.npy --output states.npy
```

## Reproducibility

### Offline evaluation

[reproduce.py](reproduce.py) computes benchmark statistics from the [bundled records](evidence/).

```bash
python reproduce.py > statistics.json
python -m pip install -e '.[test]'
python -m pytest -q
```

### Physical geometry controls

Use a separate environment for the [Full archive](https://github.com/Z-JangCC/GA-NAR/tree/Full).

```bash
git clone --depth 1 --branch Full https://github.com/Z-JangCC/GA-NAR.git archive
cd archive
python -m pip install -e ./ganar_reproducibility matplotlib pypdf pymupdf pillow psutil pytest reportlab
python replay.py controls
```

[Experiment index and hardware requirements](https://github.com/Z-JangCC/GA-NAR/tree/Full#evidence-map)
