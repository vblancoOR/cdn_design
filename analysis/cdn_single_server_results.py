import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cdn_paths import MERGED_DIR, TABLES_DIR

# ============================================================
# CDN single-edge experiments: computational + managerial analysis
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ============================================================
# Matplotlib LaTeX configuration
# ============================================================

import matplotlib as mpl

mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.labelsize": 14,
    "font.size": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.titlesize": 15,
    "figure.titlesize": 15,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{amssymb}
        \usepackage{bm}
    """,
})

# ============================================================
# User parameters
# ============================================================

INPUT_XLSX = MERGED_DIR / "cdn_results_single.xlsx"
OUTDIR = TABLES_DIR / "cdn_analysis_outputs"

FIGDIR = os.path.join(OUTDIR, "figures")
TABDIR = os.path.join(OUTDIR, "tables")

os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(TABDIR, exist_ok=True)

# ============================================================
# Helpers
# ============================================================

def first_existing_nonempty_numeric(df, candidates):
    for c in candidates:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() > 0:
                return c
    return None


def safe_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def export_latex_table(table, filename, caption=None, label=None, float_format="%.3f"):
    path_tex = os.path.join(TABDIR, filename)

    if table is None or table.empty:
        print(f"Skipping LaTeX table {filename}: empty table.")
        return None

    latex = table.to_latex(
        index=True,
        escape=False,
        float_format=lambda x: float_format % x if pd.notnull(x) else "",
    )

    # Remove table environment, caption and label
    latex = "\n".join(
        line for line in latex.splitlines()
        if not (
            line.startswith(r"\begin{table}")
            or line.startswith(r"\end{table}")
            or line.startswith(r"\caption")
            or line.startswith(r"\label")
        )
    )
    # Rename objective labels
    latex = latex.replace("exp_sum", "EXP")
    latex = latex.replace("sum", "SUM")
    latex = latex.replace("cvar", "CVaR")
    # Replace underscores by spaces
    latex = latex.replace("_", " ")

    with open(path_tex, "w", encoding="utf-8") as f:
        f.write(latex)

    return path_tex


def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def lineplot_grouped(data, x, y, group, filename, title=None, ylabel=None, xlabel=None):
    if data is None or data.empty:
        print(f"Skipping {filename}: empty data.")
        return None

    if x not in data.columns or y not in data.columns or group not in data.columns:
        print(f"Skipping {filename}: missing columns.")
        return None

    plt.figure(figsize=(8, 5))
    plotted = False

    for g, sub in data.groupby(group):
        sub = sub.dropna(subset=[x, y]).sort_values(x)

        if sub.empty:
            continue

        label = OBJ_LABELS.get(g, g) if group == "objf" else str(g)

        plt.plot(
            sub[x],
            sub[y],
            marker="o",
            label=label,
        )

        plotted = True

    if not plotted:
        plt.close()
        print(f"Skipping {filename}: no valid lines.")
        return None

    plt.xlabel(xlabel or x)
    plt.ylabel(ylabel or y)

    if title:
        plt.title(title)

    plt.legend()

    return savefig(filename)


def safe_boxplot(data, category_col, value_col, order, filename, title, ylabel, log=False):
    if data.empty or category_col not in data.columns or value_col not in data.columns:
        print(f"Skipping {filename}: empty data or missing columns.")
        return None

    data_box = []
    labels_box = []

    for cat in order:
        vals = data.loc[data[category_col] == cat, value_col].dropna()
        vals = vals[np.isfinite(vals)]
        if log:
            vals = vals[vals > 0]

        if len(vals) > 0:
            data_box.append(vals.values)
            if category_col == "objf":
                labels_box.append(OBJ_LABELS.get(cat, str(cat)))
            else:
                labels_box.append(str(cat))

    if not data_box:
        print(f"Skipping {filename}: no valid values.")
        return None

    plt.figure(figsize=(7, 5))
    plt.boxplot(data_box, tick_labels=labels_box, showfliers=False)

    if log:
        plt.yscale("log")

    plt.ylabel(ylabel)
    plt.title(title)
    return savefig(filename)


def performance_profile(
    data,
    instance_cols,
    solver_col,
    measure_col,
    filename,
    title,
):
    if data.empty:
        print(f"Skipping {filename}: empty data.")
        return None

    cols_needed = instance_cols + [solver_col, measure_col]
    cols_needed = [c for c in cols_needed if c in data.columns]

    if solver_col not in cols_needed or measure_col not in cols_needed:
        print(f"Skipping {filename}: missing solver or measure column.")
        return None

    instance_cols = [c for c in instance_cols if c in data.columns and c != solver_col]

    tmp = data.dropna(subset=[measure_col]).copy()
    tmp = tmp[np.isfinite(tmp[measure_col])]
    tmp = tmp[tmp[measure_col] > 0]

    if tmp.empty or len(tmp[solver_col].dropna().unique()) < 2:
        print(f"Skipping {filename}: insufficient valid data or only one solver.")
        return None

    agg = (
        tmp.groupby(instance_cols + [solver_col], dropna=False)[measure_col]
        .median()
        .reset_index()
    )

    if agg.empty:
        print(f"Skipping {filename}: empty aggregated data.")
        return None

    best = (
        agg.groupby(instance_cols, dropna=False)[measure_col]
        .min()
        .rename("best")
        .reset_index()
    )

    prof = agg.merge(best, on=instance_cols, how="inner")
    prof = prof[prof["best"] > 0].copy()

    if prof.empty:
        print(f"Skipping {filename}: no positive best values.")
        return None

    prof["ratio"] = prof[measure_col] / prof["best"]
    prof = prof[np.isfinite(prof["ratio"])]

    if prof.empty:
        print(f"Skipping {filename}: invalid ratios.")
        return None

    tau_max = prof["ratio"].quantile(0.95)
    if not np.isfinite(tau_max) or tau_max < 1:
        tau_max = 1.0

    tau_max = min(20.0, max(1.01, tau_max))
    taus = np.linspace(1, tau_max, 200)

    plt.figure(figsize=(8, 5))
    plotted = False

    for s, sub in prof.groupby(solver_col):
        y = [(sub["ratio"] <= tau).mean() for tau in taus]
        plt.plot(taus, y, label=str(s))
        plotted = True

    if not plotted:
        plt.close()
        print(f"Skipping {filename}: no profile lines.")
        return None

    plt.xlabel(r"Performance ratio $\tau$")
    plt.ylabel(r"Fraction of instances solved within $\tau$")
    plt.title(title)
    plt.legend()
    savefig(filename)

    prof.to_csv(os.path.join(TABDIR, filename.replace(".png", ".csv")), index=False)
    return prof


def heatmap_table(data, row, col, value, filename, title=None):
    if data.empty or row not in data.columns or col not in data.columns or value not in data.columns:
        print(f"Skipping {filename}: missing columns or empty data.")
        return None

    tab = data.pivot_table(index=row, columns=col, values=value, aggfunc="mean")

    if tab.empty:
        print(f"Skipping {filename}: empty heatmap.")
        return None

    plt.figure(figsize=(7, 5))
    plt.imshow(tab.values, aspect="auto")
    plt.xticks(range(tab.shape[1]), tab.columns)
    plt.yticks(range(tab.shape[0]), tab.index)
    plt.colorbar(label=value)
    plt.ylabel(r"$|I|$")
    plt.xlabel(r"$\kappa_2$")

    if title:
        plt.title(title)

    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            val = tab.values[i, j]
            if pd.notnull(val) and np.isfinite(val):
                plt.text(j, i, f"{val:.2f}", ha="center", va="center")

    savefig(filename)
    return tab


# ============================================================
# Load and clean data
# ============================================================

df = pd.read_excel(INPUT_XLSX, sheet_name="Sheet1")
print(df.columns)
# Strip column names
df.columns = [str(c).strip() for c in df.columns]
df["objf"] = df["objf"].replace({
    "sum": "SUM",
    "exp_sum": "EXP",
    "cvar": "CVaR"
})

# Normalize strings
for c in ["regime", "objf", "status_text", "problem_status",
          "primal_solution_status", "dual_solution_status"]:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip()

# Numeric conversion
num_cols = [
    "I", "J", "K", "m", "R", "Gamma", "beta", "kappa1", "kappa2",
    "Delta", "eps", "eps_tau", "T",
    "objective", "objective_from_r", "objective_from_solution_r",
    "objective_reported", "dual_obj_value", "dual_obj_value_reported",
    "wallclock", "wallclock_python", "solve_time", "optimizer_time",
    "optimizerTime", "presolve_time", "presolveTime",
    "intpntTime", "intpntIter", "simTime", "mioTime",
    "max_r", "mean_r", "min_r", "std_r", "p90_r", "p95_r",
    "cost", "solution_cost",
    "rep", "seed", "beta_budget",
    "cH", "cM", "T_bigM",
    "mean_demand", "std_demand", "sum_demand",
    "mean_hit_prob", "std_hit_prob",
    "mean_muH", "mean_muM",
    "mean_LambdaH", "mean_LambdaM", "mean_Lambda",
    "max_rho", "mean_rho",
    "mio_nodes", "mioNumBranches", "mio_num_relax", "mioNumRelax",
    "mio_solutions", "mioNumIntSolutions",
    "simplex_iter", "simPrimalIter", "simDualIter",
    "intpntIter",
]
df = safe_numeric(df, num_cols)
print("Columns:")
print(df.columns.tolist())

for c in ["regime", "objf"]:
    if c in df.columns:
        print(f"\nColumn {c}:")
        print(df[c].head(20))
        print("unique:", df[c].dropna().unique()[:20])
        print("non-null:", df[c].notna().sum())


# Harmonize duplicate names from MOSEK/Python logs
if "mio_nodes" not in df.columns and "mioNumBranches" in df.columns:
    df["mio_nodes"] = df["mioNumBranches"]

if "mio_num_relax" not in df.columns and "mioNumRelax" in df.columns:
    df["mio_num_relax"] = df["mioNumRelax"]

if "mio_solutions" not in df.columns and "mioNumIntSolutions" in df.columns:
    df["mio_solutions"] = df["mioNumIntSolutions"]

if "simplex_iter" not in df.columns and "simPrimalIter" in df.columns:
    df["simplex_iter"] = df["simPrimalIter"]

# ============================================================
# Robust objective/time columns and success flag
# ============================================================

candidate_obj_cols = [
    "objective_from_solution_r",
    "objective_from_r",
    "objective_reported",
    "objective",
]

candidate_time_cols = [
    "solve_time",
    "wallclock_python",
    "wallclock",
    "optimizer_time",
    "optimizerTime",
]

OBJ_COL = first_existing_nonempty_numeric(df, candidate_obj_cols)
TIME_COL = first_existing_nonempty_numeric(df, candidate_time_cols)

if OBJ_COL is None:
    raise ValueError(
        "No usable objective column found. Check columns: "
        + ", ".join(candidate_obj_cols)
    )

if TIME_COL is None:
    raise ValueError(
        "No usable time column found. Check columns: "
        + ", ".join(candidate_time_cols)
    )

df[OBJ_COL] = pd.to_numeric(df[OBJ_COL], errors="coerce")
df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")

# A row is usable if it has a valid objective and valid time.
df["success"] = (
    df[OBJ_COL].notna()
    & np.isfinite(df[OBJ_COL])
    & df[TIME_COL].notna()
    & np.isfinite(df[TIME_COL])
)

dff = df[df["success"]].copy()

# If all times are zero, still keep them for tables, but profiles/log plots will skip invalid ratios.
if dff.empty:
    print("WARNING: No usable rows based on objective/time. Using all rows with valid objective.")
    df["success"] = df[OBJ_COL].notna() & np.isfinite(df[OBJ_COL])
    dff = df[df["success"]].copy()

REGIME_ORDER = sorted(dff["regime"].dropna().unique()) if "regime" in dff.columns else []
OBJ_ORDER = sorted(dff["objf"].dropna().unique()) if "objf" in dff.columns else []
# ============================================================
# Pretty names for objective functions
# ============================================================

OBJ_LABELS = {
    "sum": "SUM",
    "cvar": "CVaR",
    "exp_sum": "EXP",
    "exponential": "EXP",
}

print("Using OBJ_COL =", OBJ_COL)
print("Using TIME_COL =", TIME_COL)
print("Rows:", len(df))
print("Usable rows:", len(dff))
print("Available regimes:", REGIME_ORDER)
print("Available objectives:", OBJ_ORDER)

# ============================================================
# Instance key
# ============================================================

instance_cols = [
    "I", "J", "K", "m", "R", "Gamma", "beta", "kappa2",
    "objf", "obj_params_str", "rep", "seed", "beta_budget",
]
instance_cols = [c for c in instance_cols if c in df.columns]

# ============================================================
# 1. Summary tables for LaTeX
# ============================================================

overview_dict = {
    "Number of rows": [len(df)],
    "Usable rows": [len(dff)],
    "Unusable rows": [len(df) - len(dff)],
    "Objective column": [OBJ_COL],
    "Time column": [TIME_COL],
}

if "I" in df.columns:
    overview_dict["Demand sizes"] = [
        ", ".join(map(str, sorted(df["I"].dropna().astype(int).unique())))
    ]

if "K" in df.columns:
    overview_dict["Origin sizes"] = [
        ", ".join(map(str, sorted(df["K"].dropna().astype(int).unique())))
    ]

if "regime" in df.columns:
    overview_dict["Regimes"] = [", ".join(sorted(df["regime"].dropna().unique()))]

if "objf" in df.columns:
    overview_dict["Objectives"] = [", ".join(sorted(df["objf"].dropna().unique()))]

overview = pd.DataFrame(overview_dict)
overview.to_csv(os.path.join(TABDIR, "overview.csv"), index=False)

if {"regime", "objf", "success"}.issubset(df.columns):
    success_table = (
        df.groupby(["regime", "objf"], dropna=False)["success"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "runs", "sum": "usable", "mean": "usable_rate"})
    )
    success_table["usable_rate"] *= 100
    success_table.to_csv(os.path.join(TABDIR, "success_by_regime_objective.csv"))

    export_latex_table(
        success_table,
        "success_by_regime_objective.tex",
        caption="Usable runs by service regime and objective function.",
        label="tab:success_regime_objective",
    )

comp_cols = [TIME_COL, "intpntIter"]
comp_cols = [c for c in comp_cols if c in dff.columns]

group_cols_comp = [c for c in ["I", "K", "regime", "objf"] if c in dff.columns]

if comp_cols and group_cols_comp:
    comp_table = (
        dff.groupby(group_cols_comp, dropna=False)[comp_cols]
        .agg(["mean", "median", "std", "max"])
    )

    comp_table.to_csv(os.path.join(TABDIR, "computational_summary.csv"))
    export_latex_table(
        comp_table.round(3),
        "computational_summary.tex",
        caption="Computational summary by instance size, number of origins, regime, and objective.",
        label="tab:computational_summary",
    )

managerial_cols = [
    "p90_r", "p95_r",
    "solution_cost", "mean_muH", "mean_muM",
    "mean_LambdaH", "mean_LambdaM", "max_rho", "mean_rho",
]
managerial_cols = [c for c in managerial_cols if c in dff.columns]

group_cols_man = [c for c in ["I", "K", "kappa2", "beta_budget", "regime", "objf"] if c in dff.columns]

if managerial_cols and group_cols_man:
    managerial_table = (
        dff.groupby(group_cols_man, dropna=False)[managerial_cols]
        .mean()
        .round(4)
    )
    managerial_table.to_csv(os.path.join(TABDIR, "managerial_summary.csv"))
    export_latex_table(
        managerial_table,
        "managerial_summary.tex",
        caption="Managerial indicators by parameter configuration.",
        label="tab:managerial_summary",
    )

# ============================================================
# 2. Computational performance plots
# ============================================================

if {"I", "regime", TIME_COL}.issubset(dff.columns):
    time_by_I = (
        dff.groupby(["I", "regime"], dropna=False)[TIME_COL]
        .median()
        .reset_index()
    )
    lineplot_grouped(
        time_by_I,
        x="I",
        y=TIME_COL,
        group="regime",
        filename="cpu_time_vs_I_by_regime.png",
        title="Median CPU time by regime",
        ylabel="Median solve time (seconds)",
    )

if {"I", "objf", TIME_COL}.issubset(dff.columns):
    time_by_I_obj = (
        dff.groupby(["I", "objf"], dropna=False)[TIME_COL]
        .median()
        .reset_index()
    )
    lineplot_grouped(
        time_by_I_obj,
        x="I",
        y=TIME_COL,
        group="objf",
        filename="cpu_time_vs_I_by_objective.png",
        title="Median CPU time by objective",
        ylabel="Median solve time (seconds)",
    )

safe_boxplot(
    dff,
    category_col="regime",
    value_col=TIME_COL,
    order=REGIME_ORDER,
    filename="cpu_time_boxplot_by_regime.png",
    title="CPU time distribution by regime",
    ylabel="Solve time (seconds)",
    log=False,
)

safe_boxplot(
    dff,
    category_col="objf",
    value_col=TIME_COL,
    order=OBJ_ORDER,
    filename="cpu_time_boxplot_by_objective_log.png",
    title="CPU time distribution by objective",
    ylabel="Solve time (seconds, log scale)",
    log=True,
)

if {"I", "regime", "intpntIter"}.issubset(dff.columns):
    nodes_by_I = (
        dff.groupby(["I", "regime"], dropna=False)["intpntIter"]
        .median()
        .reset_index()
    )
    lineplot_grouped(
        nodes_by_I,
        x="I",
        y="intpntIter",
        group="regime",
        filename="intpoint_nodes_vs_I_by_regime.png",
        title="Median Interior Point Iterations by regime",
        ylabel="Median Interior Point Iterations",
    )

# ============================================================
# 3. Performance profiles
# ============================================================

if "regime" in dff.columns:
    pp_cols_regime = [c for c in instance_cols if c != "regime"]
    performance_profile(
        dff,
        instance_cols=pp_cols_regime,
        solver_col="regime",
        measure_col=TIME_COL,
        filename="performance_profile_by_regime.png",
        title="Performance profile by regime",
    )

if "objf" in dff.columns:
    pp_cols_obj = [c for c in instance_cols if c != "objf"]
    performance_profile(
        dff,
        instance_cols=pp_cols_obj,
        solver_col="objf",
        measure_col=TIME_COL,
        filename="performance_profile_by_objective.png",
        title="Performance profile by objective function",
    )

# ============================================================
# 4. Managerial insights
# ============================================================

for metric in ["p90_r", "p95_r", "solution_cost", "max_rho", "mean_rho"]:
    if {"I", "regime", metric}.issubset(dff.columns):
        tmp = dff.groupby(["I", "regime"], dropna=False)[metric].mean().reset_index()
        lineplot_grouped(
            tmp,
            x="I",
            y=metric,
            group="regime",
            filename=f"{metric}_vs_I_by_regime.png",
            title=f"{metric} by regime",
            ylabel=metric,
        )

for metric in ["p90_r", "p95_r", "solution_cost", "max_rho", "mean_rho"]:
    if {"kappa2", "regime", metric}.issubset(dff.columns):
        tmp = dff.groupby(["kappa2", "regime"], dropna=False)[metric].mean().reset_index()
        lineplot_grouped(
            tmp,
            x="kappa2",
            y=metric,
            group="regime",
            filename=f"{metric}_vs_kappa2_by_regime.png",
            title=f"Sensitivity of {metric} to kappa2",
            ylabel=metric,
        )

for metric in ["p90_r", "p95_r", "solution_cost", "max_rho", "mean_rho", "solution_cost", "mean_muH", "mean_muM", "mean_LambdaM", "mean_LambdaH"]:
    if {"beta_budget", "regime", metric}.issubset(dff.columns):
        tmp = dff.groupby(["beta_budget", "regime"], dropna=False)[metric].mean().reset_index()
        lineplot_grouped(
            tmp,
            x="beta_budget",
            y=metric,
            group="regime",
            filename=f"{metric}_vs_beta_budget_by_regime.png",
            title=f"Sensitivity of {metric} to beta_budget",
            ylabel=metric,
        )

for metric in  ["p90_r", "p95_r", "solution_cost", "max_rho", "mean_rho", "solution_cost", "mean_muH", "mean_muM", "mean_LambdaM", "mean_LambdaH"]:
    if {"objf", "regime", metric}.issubset(dff.columns):
        tmp = dff.groupby(["objf", "regime"], dropna=False)[metric].mean().reset_index()
        #pivot = tmp.pivot(index="objf", columns="regime", values=metric)
        tmp["objf_label"] = tmp["objf"].map(lambda x: OBJ_LABELS.get(x, x))

        pivot = tmp.pivot(
            index="objf_label",
            columns="regime",
            values=metric
        )
        pivot.to_csv(os.path.join(TABDIR, f"{metric}_by_objective_regime.csv"))
        export_latex_table(
            pivot.round(4),
            f"{metric}_by_objective_regime.tex",
            caption=f"Average {metric} by objective and service regime.",
            label=f"tab:{metric}_objective_regime",
        )
# ============================================================
# p95_r sensitivity plots
# ============================================================

P90_METRIC = "p90_r"

# p90_r vs kappa2 by regime
if {"kappa2", "regime", P90_METRIC}.issubset(dff.columns):
    tmp = (
        dff.groupby(["kappa2", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )
    lineplot_grouped(
        tmp,
        x="kappa2",
        y=P90_METRIC,
        group="regime",
        filename="p90_r_vs_kappa2_by_regime.png",
        title=r"Percentile 90 vs $\kappa_2$",
        ylabel=r"Average Percentile 90",
        xlabel=r"$\kappa_2$",
    )

# p90_r vs beta_budget by regime
if {"beta_budget", "regime", P90_METRIC}.issubset(dff.columns):
    tmp = (
        dff.groupby(["beta_budget", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )
    lineplot_grouped(
        tmp,
        x="beta_budget",
        y=P90_METRIC,
        group="regime",
        filename="p90_r_vs_beta_budget_by_regime.png",
        title=r"Percentile 90 vs $\beta$",
        ylabel=r"Average Percentile 90",
        xlabel=r"$\beta$",
    )

# p90_r by objective and regime: bar plot
if {"objf", "regime", P90_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["objf", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )
# ============================================================
# p90_r vs K by regime
# ============================================================

P90_METRIC = "p90_r"

if {"K", "regime", P90_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["K", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )

    lineplot_grouped(
        tmp,
        x="K",
        y=P90_METRIC,
        group="regime",
        filename="p90_r_vs_K_by_regime.png",
        title=r"Percentile 90 vs number of origin servers $K$",
        ylabel=r"Average Percentile 90",
        xlabel=r"Number of origin servers $K$",
    )
# ============================================================
# p90_r by objective and regime
# ============================================================

if {"objf", "regime", P90_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["objf", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )

    tmp["objf_label"] = tmp["objf"].map(
        lambda x: OBJ_LABELS.get(x, str(x))
    )

    pivot = tmp.pivot(
        index="objf_label",
        columns="regime",
        values=P90_METRIC
    )

    pivot.to_csv(os.path.join(TABDIR, "p90_r_by_objf_regime.csv"))

    ax = pivot.plot(kind="bar", figsize=(8, 5))

    ax.set_xlabel("Objective function")
    ax.set_ylabel(r"Average Percentile 90")
    ax.set_title(r"Percentile 90 by objective function and regime")
    ax.legend(title="Regime")

    plt.xticks(rotation=0)

    savefig("p90_r_by_objf_regime.png")
# ============================================================
# p95_r sensitivity plots
# ============================================================

P95_METRIC = "p95_r"

# p95_r vs kappa2 by regime
if {"kappa2", "regime", P95_METRIC}.issubset(dff.columns):
    tmp = (
        dff.groupby(["kappa2", "regime"], dropna=False)[P95_METRIC]
        .mean()
        .reset_index()
    )
    lineplot_grouped(
        tmp,
        x="kappa2",
        y=P95_METRIC,
        group="regime",
        filename="p95_r_vs_kappa2_by_regime.png",
        title=r"Percentile 95 vs $\kappa_2$",
        ylabel=r"Percentile 95",
        xlabel=r"$\kappa_2$",
    )

# p95_r vs beta_budget by regime
if {"beta_budget", "regime", P95_METRIC}.issubset(dff.columns):
    tmp = (
        dff.groupby(["beta_budget", "regime"], dropna=False)[P95_METRIC]
        .mean()
        .reset_index()
    )
    lineplot_grouped(
        tmp,
        x="beta_budget",
        y=P95_METRIC,
        group="regime",
        filename="p95_r_vs_beta_budget_by_regime.png",
        title=r"Percentile 95 vs $\beta$",
        ylabel=r"Average Percentile 95",
        xlabel=r"$\beta$"
    )

# ============================================================
# p90_r vs K by regime
# ============================================================

P90_METRIC = "p90_r"

if {"K", "regime", P90_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["K", "regime"], dropna=False)[P90_METRIC]
        .mean()
        .reset_index()
    )

    lineplot_grouped(
        tmp,
        x="K",
        y=P90_METRIC,
        group="regime",
        filename="p90_r_vs_K_by_regime.png",
        title=r"Percentile 90 vs number of origin servers $K$",
        ylabel=r"Average Percentile 90",
        xlabel=r"Number of origin servers $K$",
    )
# ============================================================
# p95_r by objective and regime
# ============================================================

if {"objf", "regime", P95_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["objf", "regime"], dropna=False)[P95_METRIC]
        .mean()
        .reset_index()
    )

    tmp["objf_label"] = tmp["objf"].map(
        lambda x: OBJ_LABELS.get(x, str(x))
    )

    pivot = tmp.pivot(
        index="objf_label",
        columns="regime",
        values=P95_METRIC
    )

    pivot.to_csv(os.path.join(TABDIR, "p95_r_by_objf_regime.csv"))

    ax = pivot.plot(kind="bar", figsize=(8, 5))

    ax.set_xlabel("Objective function")
    ax.set_ylabel(r"Average Percentile 95")
    ax.set_title(r"Percentile 95 by objective function and regime")
    ax.legend(title="Regime")

    plt.xticks(rotation=0)

    savefig("p95_r_by_objf_regime.png")
# ============================================================
# p95_r vs K by regime
# ============================================================

P95_METRIC = "p95_r"

if {"K", "regime", P95_METRIC}.issubset(dff.columns):

    tmp = (
        dff.groupby(["K", "regime"], dropna=False)[P95_METRIC]
        .mean()
        .reset_index()
    )

    lineplot_grouped(
        tmp,
        x="K",
        y=P95_METRIC,
        group="regime",
        filename="p95_r_vs_K_by_regime.png",
        title=r"Percentile 95 vs number of origin servers $K$",
        ylabel=r"Average Percentile 95",
    )
# ============================================================
# 5. Relative improvements against UNC
# ============================================================

def compute_relative_improvements(data, metric, baseline="UNC"):
    if "regime" not in data.columns or metric not in data.columns:
        return None

    key_cols = [c for c in instance_cols if c != "regime" and c in data.columns]

    aux = (
        data.groupby(key_cols + ["regime"], dropna=False)[metric]
        .mean()
        .reset_index()
    )

    if aux.empty:
        return None

    wide = aux.pivot_table(index=key_cols, columns="regime", values=metric)

    if baseline not in wide.columns:
        return None

    out = wide.copy()

    for r in wide.columns:
        if r != baseline:
            out[f"impr_{r}_vs_{baseline}_pct"] = 100 * (wide[baseline] - wide[r]) / wide[baseline]

    return out.reset_index()


for metric in ["p90_r", "p95_r", "solution_cost", "max_rho", "mean_rho", "solution_cost", "mean_muH", "mean_muM", "mean_LambdaM", "mean_LambdaH"]:
    if metric in dff.columns:
        impr = compute_relative_improvements(dff, metric, baseline="UNC")

        if impr is not None and not impr.empty:
            impr.to_csv(os.path.join(TABDIR, f"relative_improvement_{metric}.csv"), index=False)

            impr_cols = [c for c in impr.columns if c.startswith("impr_")]
            if impr_cols:
                avg_impr = impr[impr_cols].mean().to_frame("Average improvement (%)")
                export_latex_table(
                    avg_impr.round(2),
                    f"relative_improvement_{metric}.tex",
                    caption=f"Average relative improvement in {metric} with respect to UNC.",
                    label=f"tab:relative_improvement_{metric}",
                )
        else:
            print(f"Skipping relative improvement for {metric}: baseline UNC not found or empty data.")

# ============================================================
# 6. Heatmaps
# ============================================================

if "regime" in dff.columns:
    for regime in dff["regime"].dropna().unique():
        if regime != "UNC":
            sub = dff[dff["regime"] == regime]
            if {"I", "kappa2", "mean_r_eval"}.issubset(sub.columns):
                tab = heatmap_table(
                    sub,
                    row="I",
                    col="kappa2",
                    value="mean_r_eval",
                    filename=f"heatmap_mean_r_I_kappa2_{regime}.png",
                    title=f"Mean response time: {regime}",
                )
                if tab is not None:
                    tab.to_csv(os.path.join(TABDIR, f"heatmap_mean_r_I_kappa2_{regime}.csv"))

# ============================================================
# 7. Automatic textual summary
# ============================================================

summary_lines = []

summary_lines.append("Computational performance")
summary_lines.append("-------------------------")
summary_lines.append(f"Total runs: {len(df)}.")
summary_lines.append(f"Usable runs: {len(dff)} ({100 * len(dff) / max(len(df), 1):.1f}%).")
summary_lines.append(f"Objective column used: {OBJ_COL}.")
summary_lines.append(f"Time column used: {TIME_COL}.")

if "regime" in dff.columns and TIME_COL in dff.columns and not dff.empty:
    by_reg = dff.groupby("regime")[TIME_COL].median().sort_values()
    summary_lines.append("\nMedian solve time by regime:")
    summary_lines.append(by_reg.to_string())



if "regime" in dff.columns and "solution_cost" in dff.columns and not dff.empty:
    by_reg = dff.groupby("regime")["solution_cost"].mean().sort_values()
    summary_lines.append("\nAverage capacity cost by regime:")
    summary_lines.append(by_reg.to_string())

summary_path = os.path.join(OUTDIR, "automatic_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("\n".join(summary_lines))
print("\nAnalysis completed.")
print(f"Figures saved in: {FIGDIR}")
print(f"Tables saved in:  {TABDIR}")
print(f"Summary saved in: {summary_path}")