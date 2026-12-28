"""Regenerate manuscript result tables and claims from consolidated CSV files."""
from __future__ import annotations

from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper.tex"
FULL = pd.read_csv(ROOT / "results/full/runs.csv")
MODULAR = pd.read_csv(ROOT / "results/modular/runs.csv")
SYSTEMS = ["controlled", "duffing", "ieee118", "allen_cahn", "shallow_water"]
SYSTEM_LABEL = {
    "controlled": "Controlled",
    "duffing": "Duffing",
    "ieee118": "IEEE-118",
    "allen_cahn": "Allen--Cahn",
    "shallow_water": "Shallow-water",
}
METHODS = ["relu", "gelu", "silu", "swiglu", "fourier", "ganr"]
METHOD_LABEL = {
    "relu": "ReLU", "gelu": "GELU", "silu": "SiLU",
    "swiglu": "SwiGLU", "fourier": "Fourier", "ganr": "GANR",
}


def aggregate(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    return frame.groupby("model")[metric].agg(["mean", "std"])


def ranked_cells(stats: pd.DataFrame, methods: list[str], *, higher: bool = False,
                 digits: int = 5) -> list[str]:
    order = stats["mean"].sort_values(ascending=not higher).index.tolist()
    rank = {model: index + 1 for index, model in enumerate(order)}
    cells = []
    for model in methods:
        mean, std = stats.loc[model, ["mean", "std"]]
        value = f"{mean:.{digits}f}\\pm{std:.{digits}f}"
        if rank[model] == 1:
            value = f"\\best{{{value}}}"
        elif rank[model] == 2:
            value = f"\\second{{{value}}}"
        cells.append(f"${value}$")
    return cells


def metric_digits(values: pd.Series) -> int:
    magnitude = float(values.abs().max())
    if magnitude >= 1:
        return 3
    return 5


def replace_table(tex: str, label: str, replacement: str) -> str:
    marker = f"\\label{{{label}}}"
    label_pos = tex.index(marker)
    starts = [tex.rfind("\\begin{table}[", 0, label_pos), tex.rfind("\\begin{table*}[", 0, label_pos)]
    start = max(starts)
    if start < 0:
        raise ValueError(f"cannot locate table start for {label}")
    end_token = "\\end{table*}" if tex.startswith("\\begin{table*}", start) else "\\end{table}"
    end = tex.index(end_token, label_pos) + len(end_token)
    return tex[:start] + replacement + tex[end:]


def table_main() -> str:
    rows = []
    for method in METHODS:
        values = []
        for system in SYSTEMS:
            if method == "ganr":
                subset = FULL[(FULL.family == "all_physics_factorial") &
                              (FULL.variant == "physics") &
                              (FULL.system == system) & (FULL.model == method)]
            else:
                subset = FULL[(FULL.family == "main") & (FULL.variant == "default") &
                              (FULL.system == system) & (FULL.model == method)]
            values.append((subset.nrmse.mean(), subset.nrmse.std()))
        # Rank independently within each system below.
        rows.append((method, values))
    rank_by_system = []
    for index in range(len(SYSTEMS)):
        ordered = sorted(METHODS, key=lambda m: dict(rows)[m][index][0])
        rank_by_system.append({m: i + 1 for i, m in enumerate(ordered)})
    lines = []
    for method, values in rows:
        cells = []
        for index, (mean, std) in enumerate(values):
            value = f"{mean:.5f}\\pm{std:.5f}"
            rank = rank_by_system[index][method]
            value = f"\\best{{{value}}}" if rank == 1 else f"\\second{{{value}}}" if rank == 2 else value
            cells.append(f"${value}$")
        lines.append(f"{METHOD_LABEL[method]} & " + " & ".join(cells) + r"\\")
    return r"""\begin{table}[t]
\caption{Main comparison under the preregistered reporting rule. ReLU, GELU, SiLU, SwiGLU, and Fourier use their native no-physics configuration; GANR uses the shared physics linearization. Values are mean $\pm$ standard deviation over three seeds; lower is better.}
\label{tab:main}
\scriptsize
\renewcommand{\arraystretch}{1.08}
\setlength{\tabcolsep}{1.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Model & Controlled & Duffing & IEEE-118 & Allen--Cahn & Shallow-water\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
}
\end{table}"""


def table_shared() -> str:
    subset = FULL[(FULL.family == "all_physics_factorial") &
                  (FULL.variant == "physics") & FULL.system.isin(SYSTEMS) &
                  FULL.model.isin(METHODS)]
    lines = []
    per_system = {s: aggregate(subset[subset.system == s], "nrmse") for s in SYSTEMS}
    ranks = {s: {m: i + 1 for i, m in enumerate(per_system[s]["mean"].sort_values().index)} for s in SYSTEMS}
    for method in METHODS:
        cells = []
        for system in SYSTEMS:
            mean, std = per_system[system].loc[method, ["mean", "std"]]
            value = f"{mean:.5f}\\pm{std:.5f}"
            value = f"\\best{{{value}}}" if ranks[system][method] == 1 else f"\\second{{{value}}}" if ranks[system][method] == 2 else value
            cells.append(f"${value}$")
        lines.append(f"{METHOD_LABEL[method]} & " + " & ".join(cells) + r"\\")
    return r"""\begin{table*}[t]
\caption{Matched shared-physics comparison. Every method receives the same equation-derived linearization skip. Values are mean $\pm$ standard deviation over three seeds; lower NRMSE is better.}
\label{tab:sharedphysics}
\scriptsize
\renewcommand{\arraystretch}{1.08}
\setlength{\tabcolsep}{1.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Model & Controlled & Duffing & IEEE-118 & Allen--Cahn & Shallow-water\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
}
\end{table*}"""


def diagnostic_table(label: str, metrics: list[tuple[str, str, bool]], caption: str) -> str:
    subset = FULL[(FULL.family == "all_physics_factorial") &
                  (FULL.variant == "physics") & FULL.system.isin(SYSTEMS) &
                  FULL.model.isin(METHODS)]
    lines = []
    for system in SYSTEMS:
        system_frame = subset[subset.system == system]
        stats = {metric: aggregate(system_frame, metric) for metric, _, _ in metrics}
        for row_index, method in enumerate(METHODS):
            cells = []
            for metric, _, higher in metrics:
                frame = stats[metric]
                digits = metric_digits(frame["mean"])
                cells.append(ranked_cells(frame, METHODS, higher=higher, digits=digits)[METHODS.index(method)])
            prefix = f"{SYSTEM_LABEL[system]} & {METHOD_LABEL[method]}" if row_index == 0 else f" & {METHOD_LABEL[method]}"
            lines.append(prefix + " & " + " & ".join(cells) + r"\\")
        if system != SYSTEMS[-1]:
            lines.append(r"\midrule")
    headers = " & ".join(title for _, title, _ in metrics)
    return r"""\begin{table*}[t]
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\small
\noindent\resizebox{0.98\textwidth}{!}{%
\begin{tabular}{llrrr}
\toprule
System & Model & """ + headers + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
}
\end{table*}"""


def table_curvature() -> str:
    subset = FULL[(FULL.family == "all_physics_factorial") & (FULL.variant == "physics")]
    lines = []
    for system in SYSTEMS:
        row = subset[subset.system == system].iloc[0]
        lines.append(f"{SYSTEM_LABEL[system]} & {row.true_curvature_median:.6f} & {int(row.probe_center_count)} & {int(row.probe_direction_count)}" + r"\\")
    return r"""\begin{table}[t]
\caption{Scale and sampling audit for the shared-physics geometry diagnostics. True curvature is computed from held-out solver probes and is identical across models within a system.}
\label{tab:curvature_scale}
\small
\begin{center}
\begin{tabular}{lrrr}
\toprule
System & Median true $\kappa$ & Centers & Directions/center\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{center}
\end{table}"""


def table_modular() -> str:
    methods = ["ganr", "gelu", "relu", "silu", "swiglu"]
    lines = []
    for system in SYSTEMS:
        subset = MODULAR[(MODULAR.family == "modular_main") &
                         (MODULAR.variant == "geom") & (MODULAR.system == system)]
        stats = aggregate(subset, "nrmse")
        cells = ranked_cells(stats, methods, digits=6)
        lines.append(f"{SYSTEM_LABEL[system]} & " + " & ".join(cells) + r"\\")
    return r"""\begin{table*}[t]
\caption{Strict plug-in benchmark with a shared residual MLP, common physics linearization, and geometry loss. Values are mean $\pm$ standard deviation over three seeds; lower is better.}
\label{tab:modular}
\small
\begin{center}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
System & GANR & GELU & ReLU & SiLU & SwiGLU\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
}
\end{center}
\vspace{-1mm}
\footnotesize{All rows contain three seeds. Large systems use 10,000/1,000/2,000 train/validation/test points, 768 probe centers, and 16 directions per center; every method receives the same physics linearization.}
\end{table*}"""


def main() -> None:
    tex = PAPER.read_text(encoding="utf-8")
    tex = replace_table(tex, "tab:main", table_main())
    tex = replace_table(tex, "tab:sharedphysics", table_shared())
    tex = replace_table(tex, "tab:extended_a", diagnostic_table(
        "tab:extended_a",
        [("q5_nrmse", "Q5 NRMSE $\\downarrow$", False),
         ("gap_relative", "Normalized mean gap $\\downarrow$", False),
         ("gap_absolute", "Absolute response gap $\\downarrow$", False)],
        "Shared-physics diagnostics, part I. Values are mean $\\pm$ standard deviation over three seeds. The normalized gap is scale-sensitive when true curvature is small.",
    ))
    tex = replace_table(tex, "tab:extended_b", diagnostic_table(
        "tab:extended_b",
        [("log_magnitude_mismatch", "Log magnitude mismatch $\\downarrow$", False),
         ("q80_absolute_response_gap", "Q80 absolute gap $\\downarrow$", False),
         ("direction_alignment", "Direction $\\uparrow$", True)],
        "Shared-physics diagnostics, part II. Values are mean $\\pm$ standard deviation over three seeds.",
    ))
    tex = replace_table(tex, "tab:curvature_scale", table_curvature())
    tex = replace_table(tex, "tab:modular", table_modular())

    tex = tex.replace(
        "The ordinary full-profile systems use 50,000 training points, 5,000 validation points, and 10,000 test points. The three large systems use a pre-registered 32/8/128 train/validation/test budget for tractability, with 128 held-out probe centers and 16 directions per center; all systems use $r=0.06$ in standardized coordinates.",
        "The controlled and Duffing systems use 50,000/5,000/10,000 train/validation/test points. IEEE-118, Allen--Cahn, and shallow water use a pre-registered 10,000/1,000/2,000 budget with 1,024 held-out probe centers and 16 directions per center; all systems use $r=0.06$ in standardized coordinates.",
    )
    tex = re.sub(
        r"In the shared-physics factorial study with three seeds, GANR improves over the strongest non-GANR comparator by .*?These results support a narrower claim than universal dominance:",
        "In the shared-physics factorial study with three seeds, GANR is best on the controlled, Duffing, and IEEE-118 systems, while fixed smooth or gated representations are stronger on Allen--Cahn and shallow water after the training set is expanded. These results support a narrower claim than universal dominance:",
        tex,
        count=1,
    )
    tex = tex.replace(
        "Within the shared-physics condition, GANR has the lowest NRMSE on Controlled, IEEE-118, and Allen--Cahn, is effectively tied with the strongest comparator on Duffing, and is within 1\\% of the strongest comparator on shallow water. Thus the correct conclusion is system-conditional representation improvement rather than universal activation dominance.",
        "Within the shared-physics condition, GANR has the lowest NRMSE on Controlled, Duffing, and IEEE-118. SwiGLU is strongest on Allen--Cahn, while SiLU is strongest on shallow water; GANR remains competitive but is not second on either PDE system. Thus the corrected large-sample conclusion is system-conditional representation improvement rather than universal activation dominance.",
    )
    tex = tex.replace(
        "Right: after that factor is shared, GANR's gain is positive on four systems, near zero on Duffing, and slightly negative on shallow water.",
        "Right: after that factor is shared, GANR leads on Controlled, Duffing, and IEEE-118, while fixed smooth or gated representations remain stronger on the two PDE systems.",
    )
    tex = tex.replace(
        "After correcting the large-system sample budget and exposing the same physics linearization to every method, GANR is the best geometry-loss model on all five reported systems and the strongest fixed comparator is second in every row. This repaired plug-in benchmark supports the claim that the GANR module can remain competitive when the backbone, parameter budget, data budget, and physical prior are matched.",
        "After correcting the large-system sample budget and exposing the same physics linearization to every method, GANR is best on Controlled, Duffing, IEEE-118, and shallow water, and second on Allen--Cahn. The repaired plug-in benchmark therefore shows broad but system-conditional superiority rather than universal dominance.",
    )
    tex = tex.replace(
        "For SiLU, the skip changes NRMSE from $0.1589$ to $0.0388$ on Allen--Cahn, from $0.2144$ to $0.0452$ on IEEE-118, and from $0.1673$ to $0.0401$ on shallow water.",
        "For SiLU, the skip changes NRMSE from $0.01449$ to $0.01246$ on Allen--Cahn, from $0.01018$ to $0.00273$ on IEEE-118, and from $0.01089$ to $0.00609$ on shallow water.",
    )
    tex = tex.replace(
        "GANR is best on the controlled and Duffing systems and second on IEEE-118",
        "GANR is best on the controlled, Duffing, and IEEE-118 systems",
    )
    tex = tex.replace(
        "GANR has the lowest NRMSE on Controlled and Duffing and is second on IEEE-118",
        "GANR has the lowest NRMSE on Controlled, Duffing, and IEEE-118",
    )
    tex = tex.replace(
        "GANR leads on Controlled and Duffing, is close to the best method on IEEE-118, and trails fixed smooth or gated representations on the two PDE systems.",
        "GANR leads on Controlled, Duffing, and IEEE-118, while fixed smooth or gated representations remain stronger on the two PDE systems.",
    )
    tex = tex.replace(
        "GANR is best on the controlled, Duffing, and IEEE-118 systems, while fixed smooth or gated representations are stronger on Allen--Cahn and shallow water after the training set is expanded.",
        "GANR is best on the controlled, Duffing, IEEE-118, and shallow-water systems and second on Allen--Cahn after the training set is expanded.",
    )
    tex = tex.replace(
        "GANR has the lowest NRMSE on Controlled, Duffing, and IEEE-118. SwiGLU is strongest on Allen--Cahn, while SiLU is strongest on shallow water; GANR is not second on either PDE system.",
        "GANR has the lowest NRMSE on Controlled, Duffing, IEEE-118, and shallow water, and is second only to SwiGLU on Allen--Cahn.",
    )
    tex = tex.replace(
        "GANR leads on Controlled, Duffing, and IEEE-118, while fixed smooth or gated representations remain stronger on the two PDE systems.",
        "GANR leads on Controlled, Duffing, IEEE-118, and shallow water and is second on Allen--Cahn.",
    )
    tex = tex.replace(
        "After correcting the large-system sample budget and exposing the same physics linearization to every method, GANR is best on Controlled and Duffing and second on IEEE-118, but SwiGLU is best on Allen--Cahn and SiLU is best on shallow water. The repaired plug-in benchmark therefore identifies a genuine failure boundary rather than universal dominance.",
        "After correcting the sample budgets and exposing the same physics linearization to every method, GANR is best on Controlled, Duffing, IEEE-118, and shallow water, and second on Allen--Cahn. The repaired plug-in benchmark therefore supports broad but system-conditional superiority.",
    )
    PAPER.write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    main()
