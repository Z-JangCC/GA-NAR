# GA-NAR | Research archive

**Geometry-Adaptive Nonlinearity Allocation and Representation for Complex Physical Systems**

This branch connects the [57-page paper](paper/GA-NAR.pdf) to the data, model weights, code and statistics behind its 17 tables and 19 figures. The [page index](paper/index.md) identifies figures, tables and pages with blue text. The [release branch](https://github.com/Z-JangCC/GA-NAR/tree/release) provides a small Python package for new applications.

[Getting started](#getting-started) · [Evidence map](#evidence-map) · [Data retrieval](#data-retrieval) · [Replay](#replay) · [Training](#training) · [Interpretation](#interpretation)

## Getting started

Use a Linux shell with Git, curl and Python 3.12. Run the commands from the repository root unless a command explicitly changes directories. The first check needs only Python's standard library.

```bash
git clone --single-branch --branch Full https://github.com/Z-JangCC/GA-NAR.git ga-nar-archive
cd ga-nar-archive
python3 reproduce.py > statistics.json
python3 -c 'import json; print(json.load(open("statistics.json"))["14,15"]["IEEE-118/prediction_only"])'
```

The last command shows the prediction-only mean and sample standard deviation, plus the percentage reduction obtained with physical supervision. Expect an MSE reduction of about 19.37%. This compares the two continuation arms using the same label budget. The initial predictor is shared. A positive reduction means the physical arm has a lower mean.

For experimental replay, create an isolated environment. The [audit environment](Rebuttal/ga_nar_rebuttal/requirements-audit.txt) records the direct dependency versions. The commands below use the standard PyTorch distribution. For the original CUDA build, install the corresponding PyTorch wheel before the editable package.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ./ganar_reproducibility matplotlib pypdf pymupdf pillow psutil pytest reportlab
OMP_NUM_THREADS=1 python -m pytest -q ganar_reproducibility/tests
python replay.py supervision
```

The last command downloads the required data, checks the independent inputs and paired arms, and writes results under `runs/supervision/`. Start with this example before running the whole suite. Use `source .venv/bin/activate` again when opening a new shell.

## Architecture

![GA-NAR architecture](ganar_reproducibility/assets/figures/figure_1_architecture.png)

For a system defined by $F(z,q)=0$, GA-NAR learns the local map from parameters to states in coordinates standardized with training statistics. NRGD estimates how the solution Jacobian changes along a unit direction $n$.

```math
\Delta_G^h(x,n)=\frac{J_G(x+hn)-J_G(x-hn)}{2h},\qquad r_G^h(x,n)=\|\Delta_G^h(x,n)\|_F^2.
```

Response-weighted directional moments determine a global projector. Local intensity measures the response relative to its mean over training centers. Allocation measures the relative response in the dominant and complementary subspaces. GANR encodes both inputs and predicts intensity, branch weights and depth weights. At each block it matches the mixed direction to the RMS scale of the gate and adds the shift before activation. Only the gate changes in SwiGLU. Training uses prediction MSE, intensity MSE and squared Hellinger distance for allocation. The depth weights learn from prediction. Inference uses the stored projector and neural network.

## Evidence map

[reproduce.py](reproduce.py) reads [compact records](evidence/) and recomputes means, sample standard deviations and paired reductions. It checks group sizes, seed identities and finite metrics. Settings, historical residual summaries, resolution diagnostics and Figure 15 aggregates are supplied directly. Table 1 is a subset of the expanded Table 6. The output uses unscaled units. Apply the multipliers in the respective paper headings before comparing rounded values.

| Paper | Source and comparison | Replay group |
| --- | --- | --- |
| Tables 1, 6 | [Descriptor records](evidence/descriptors.csv), five systems, two information settings and five methods. The refit trains 90 seed rows and reuses 60 baseline rows. | `descriptors` |
| Table 2 | [Factorial](evidence/factorial.csv), five systems, seven models, two linearization conditions and seeds 11, 29, 47. Compare within condition. | `factorial` |
| Table 3 | [Activation pairs](evidence/activations.csv) and [residuals](evidence/residuals.csv), three systems, six activations, three seeds per arm. | `paired` |
| Tables 4, 8 | [Dimensions, budgets, captured mass and parameter counts](evidence/settings.csv). The direction-based captured mass comes from baseline_comparison.csv. The full-matrix spectrum is a separate diagnostic. | `geometry`, `descriptors` |
| Table 5 | [Target recovery](evidence/oracle.csv) using measured direction strengths. | `oracle` |
| Table 7 | [Modular models](evidence/modular.csv), 75 geometry-supervised runs with a common residual network. | `modular` |
| Tables 9, 10 | [Ablation](evidence/ablation.csv), seven settings with original, capacity, generic geometry and GA-NAR arms. | `ablation` |
| Table 11 | [Geometry controls](evidence/controls.csv), seven settings from a 12-setting physical vector replay. P uses physical geometry, R a random projector and U equal allocation. | `controls` |
| Tables 12, 13 | [Local guidance](evidence/guidance.csv). Use the replication bank for the original systems and first low-intensity confirmation subset for controlled implicit. | `guidance` |
| Tables 14, 15 | [Matched supervision](evidence/supervision.csv). Each pair holds the predictor, architecture, labels and optimization budget fixed. Controlled results average two banks within each seed. | `supervision` |
| Table 16 | [Resolution](evidence/resolution.csv). The 90% reference ranks are 10, 3, 5. The separate 80% ranks are 4, 1, 3. | `resolution` |
| Table 17 | [Operator records](evidence/operators.csv). The replay checks checkpoint hashes, recalculates standardized errors against held-out labels and averages saved residuals for 81 seed rows for DeepONet, FNO and PINN. | `operators` |

### Figures

* [Figure 1](paper/figures/fig2.pdf) shows the forward and training paths. The source filename follows the LaTeX project.
* Figures 2–7 use `descriptor/results/ga_nrl_five_geometry_updated` for the full-matrix spectra and `descriptor/results/ga_nrl_five/budget_sweeps` for budget comparisons. Use `python replay.py geometry` for these and Figures 8–14.
* Figures 8–14 use the seven computed sections in [the physical examples](Rebuttal/ga_nar_rebuttal/outputs/paper_case_systems_v7_genuine). Each folder contains point coordinates and metadata. The activation archive adds the computed arrays. The renderer checks their hashes. At fixed fourth input the synthetic fourth state still varies through implicit coupling.
* [Figure 15](paper/figures/response_quintiles_verified.pdf) uses [100 quintile means](evidence/quintiles.csv). [The extraction record](Rebuttal/ga_nar_rebuttal/audits/appendix_c_quintile_lineage.csv) links each point to three job IDs. The factorial data include pointwise errors. The operators replay also compares the 100 PDF coordinates with 300 source rows.
* Figures 16–19 use `python replay.py activations`. Install Times New Roman in the location documented by [the renderer](Rebuttal/ga_nar_rebuttal/outputs/latex_packages/ganr_activation_appendix/build_figures.py). Blue hexagons count signed changes at validation gate positions. The red curve is the RMS change within preactivation bins. The SwiGLU difference includes its value factor. Output PDFs are under the renderer's `figures/` directory.

The [paper directory](paper/) contains the typeset original and supporting LaTeX sources. To rebuild a separate copy with a TeX distribution and latexmk, use `(cd paper && latexmk -pdf ganar_iclr2027_submission.tex)`. The supplied PDF remains the reference for pagination and rounding.

## Data retrieval

[archives.json](archives.json) maps every downloadable member to a destination and SHA-256. The [experimental data](https://github.com/Z-JangCC/GA-NAR/releases/tag/response-data) and [model archive](https://github.com/Z-JangCC/GA-NAR/releases/tag/final-submission-reproducibility) are stored separately from Git history. The combined download is 9.44 GB in decimal units. Allow about 25 GB free for archives, extracted files and new results, plus the Python environment.

```bash
python fetch.py --help
python fetch.py supervision activation
python fetch.py all
```

The first download command is sufficient for the supervision example. The last retrieves all groups. Downloads are cached in `.downloads/`. To use copies from another machine, put the original ZIPs in one directory and run `python fetch.py all --cache /path/to/cache`. Extraction checks each member and preserves modified files. If a ZIP checksum fails, move that ZIP or its partial download out of the cache before retrying. If a member differs, keep a backup and restore it in a fresh checkout.

| Download group | Contents |
| --- | --- |
| weights, paired-models | Historical checkpoints and the 54 specifically matched Table 3 adapters. [weights.csv](weights.csv) indexes the original weight bundle. The download manifest selects the matching files. |
| predictions | Standardized outputs and residual vectors for the paired and ablation studies |
| descriptor, spectra | Allocation targets, probe matrices and multi-scale response arrays |
| factorial, diagnostics, modular | Auxiliary benchmark inputs, pointwise diagnostics and modular checkpoints |
| activation | Active gate checkpoints, geometry targets, standardized-data sources and section arrays |
| geometry-controls | Physical, random and uniform arms, test labels and predictions |
| local-response, supervision | Replication inputs, matched models, samplewise comparisons and controlled-system data |
| resolution, reference-banks | Independent response measurements and earlier banks used to check center overlap |
| operators | Selected checkpoints, holdouts and predictions for the operator comparisons |

## Replay

Run any study using the name in the evidence map. The wrapper selects the needed archives and sets import paths. The factorial replay requires CUDA. The original hardware path uses high float32 matmul precision. Select an available device with `--device cuda:0`. The modular check also accepts `--device cpu`. To skip downloads after restoring the full dataset, use the following commands.

```bash
python replay.py controls --offline
python replay.py resolution --offline
python replay.py all --offline --device cuda:0
```

Run `python check_predictions.py` after fetching `weights paired-models predictions` for a faster Table 3 check. It compares predictions and MSE for all 108 checkpoints. For the full residual calculation, `paired` evaluates governing equations sample by sample. Other stages can take minutes to hours. The wrapper stops on errors. Rerun the individual group after resolving missing dependencies or data. Repeated runs use a new results directory when the previous directory contains files. The activation renderer writes PDFs beside its source.

## Training

The [Python implementation](ganar_reproducibility/src/ga_nar/) supports ReLU, GELU, SiLU, Mish, Softplus and SwiGLU. Run a short CPU example from the root.

```bash
python ganar_reproducibility/experiments/run_ga_nar.py train --system ieee118_acpf --activation swiglu --epochs 1 --seed 0 --output runs/example
python ganar_reproducibility/experiments/run_ga_nar.py evaluate --checkpoint runs/example/model.pt
python -c "import numpy as np; d=np.load('data_store/processed/ieee118_acpf/dataset.npz'); np.save('runs/example/q.npy',d['q'][d['test'][:4]])"
python ganar_reproducibility/experiments/run_ga_nar.py predict --checkpoint runs/example/model.pt --input runs/example/q.npy --output runs/example/z.npy
```

Use `kuramoto64` or `nonlinear_heat_fem` to change systems. For longer runs set the epoch budget and device explicitly. The trainer standardizes inputs and states, selects by validation MSE and evaluates on held-out data. Checkpoints include normalization, projector, architecture settings and source hashes. Inputs to predict are physical parameters with one row per example. Outputs are physical state vectors.

For new systems, supply a Jacobian-vector product in standardized coordinates to [build_response_geometry](ganar_reproducibility/src/ga_nar/geometry.py). Keep perturbations on a regular solution branch. Use training centers only. See the [standalone example](https://github.com/Z-JangCC/GA-NAR/blob/release/example.py). The generic builder provides a basic scale check. The full resolution experiments use separate probe banks and thresholds.

## Interpretation

The four-block adapter and the historical paired training protocol have different computation paths. The Table 3 checkpoints use a frozen anchor and a learned output correction. Use the paired replay to inspect those predictions. The active gate studies, including Figures 16–19, use additive shifts inside the nonlinear blocks. A new training run with the public API will produce its own metrics.

The [Table 3 audit](Rebuttal/ga_nar_rebuttal/audits/table3_replayed_all.csv) keeps the original residual values and the independently recomputed values side by side. On Heat FEM, ReLU and Softplus change the sign of the residual comparison. For Softplus, the historical adapter residual is approximately 1.169e-4 and the replay gives 4.154e-5 against a baseline of 7.196e-5. Use the column names to distinguish the two sources. Tables 12–13 use a mean normalized equation norm on the original systems and a pooled RMS on the controlled subset. Compare paired arms within each system.

The archive preserves experiment identifiers for file and hash lookup. Use the entry points above for the indexed studies. Some supporting research modules refer to other development runs. The replay suite combines refits, checkpoint evaluation, vector checks and summary reconstruction. It does not retrain every model from scratch.
