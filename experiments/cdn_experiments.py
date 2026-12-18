import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cdn_paths import RAW_RESULTS_DIR, SOLUTIONS_DIR

import os
import json
import pickle
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

outdir = SOLUTIONS_DIR
os.makedirs(outdir, exist_ok=True)

results_file = RAW_RESULTS_DIR / "cdn_results.csv"

prefix = "caida_cdn_small"

I_list = [10,20,30,40,50,60,70,80,90,100,150,200]

# choose only reasonable J for each I
J_dict = {
    10: [1,2,3],
    20: [1, 2, 3],
    30: [3],#[1, 2, 3],
    40: [3],#[1,2,3],
    50: [3],#[1, 2, 3],
    60: [1],
    70: [1],
    80: [1],
    90: [1],
    100: [1],
    150: [1],
    200: [1]
}

K_list = [1, 3, 5]

kappa2_list = [0.05, 0.5, 1.5]

beta_budget_list = [1.01, 1.10]

rep_list = list(range(5))

# ============================================================
# HELPERS
# ============================================================

def make_objective_list(I):
    return [
        ("sum", None),
    #    ("max", None),
    #    ("top_q", {"q": max(1, int(round(0.25 * I)))}),
       ("cvar", {"alpha": 0.90}),
    #    ("threshold_penalty", {"tau": 80.0, "weights": 1.0}),
       ("exp_sum", {"beta": 0.005}),
    ]


def params_to_str(params):
    """Compact deterministic string for filenames / csv."""
    if params is None:
        return ""
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def params_to_tag(params):
    """Compact filesystem-friendly tag."""
    if params is None:
        return ""
    pieces = []
    for k, v in sorted(params.items()):
        if isinstance(v, float):
            pieces.append(f"{k}{v:.3f}".replace(".", "p"))
        else:
            pieces.append(f"{k}{v}")
    return "_".join(pieces)


def make_run_tag(regime, I, J, K, k2, beta_budget, obj, params, rep):
    objtag = obj
    ptag = params_to_tag(params)
    return (
        f"{regime}_I{I}_J{J}_K{K}"
        f"_{k2:.2f}"
        f"_{beta_budget:.2f}"
        f"_{objtag}"
        f"_{ptag}"
        f"_rep_{rep+1}"
    )


def safe_get(dic, key, default=np.nan):
    try:
        return dic[key]
    except Exception:
        return default


def extract_existing_done_set(results_file):
    """
    Read CSV if it exists and create a set of completed run identifiers.
    """
    if not os.path.exists(results_file):
        return set()

    try:
        df = pd.read_csv(results_file)
    except Exception:
        return set()

    required_cols = {"I", "J", "K", "kappa2", "beta_budget", "objf", "obj_params_str", "rep"}
    if not required_cols.issubset(df.columns):
        return set()

    done = set(
        zip(
            df["I"].astype(int),
            df["J"].astype(int),
            df["K"].astype(int),
            df["kappa2"].astype(float),
            df["beta_budget"].astype(float),
            df["objf"].astype(str),
            df["obj_params_str"].astype(str),
            df["rep"].astype(int),
        )
    )
    return done


import json
import numpy as np
import pandas as pd


def params_to_str(params):
    if params is None:
        return "none"
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def safe_get(dic, key, default=np.nan):
    try:
        return dic.get(key, default)
    except Exception:
        return default


def build_extra_row(
    *,
    data,
    regime,
    result,
    obj,
    params,
    rep,
    I,
    J,
    K,
    k2,
    Gamma,
    beta_budget,
    rr_eval,
    max_dev,
    mean_dev,
    status_text="ok",
):
    """
    Build a rich CSV row by augmenting result.build_experiment_row().
    """
    
    base = result.build_experiment_row() if result is not None else {}
    if base is None:
        base = {}
  
    perf = getattr(result, "performance", None)
    sol = getattr(result, "solution", None)
    
    double_info = getattr(perf, "double_info", {}) if perf is not None else {}
    int_info = getattr(perf, "int_info", {}) if perf is not None else {}
    lint_info = getattr(perf, "lint_info", {}) if perf is not None else {}

    r_sol = getattr(sol, "r", None)
    if r_sol is not None:
        r_sol = np.asarray(r_sol, dtype=float)

    rr_eval_arr = None
    if rr_eval is not None:
        rr_eval_arr = np.asarray(rr_eval, dtype=float)

    row = dict(base)
    row.update({
        # --------------------------------------------------------
        # Experiment identifiers
        # --------------------------------------------------------
        "regime": regime,
        "I": I,
        "J": J,
        "K": K,
        "rep": rep + 1,
        "seed": rep,

        # --------------------------------------------------------
        # Instance parameters
        # --------------------------------------------------------
        "kappa1": float(data.kappa1),
        "kappa2": float(k2),
        "Gamma": float(Gamma),
        "beta_budget": float(beta_budget),
        "cH": float(data.cH),
        "cM": float(data.cM),
        "Delta": float(data.Delta),
        "eps": float(data.eps),
        "eps_tau": float(data.eps_tau),
        "T_bigM": float(data.T),

        # --------------------------------------------------------
        # Objective information
        # --------------------------------------------------------
        "objf": obj,
        "obj_params_str": params_to_str(params),

        # --------------------------------------------------------
        # Basic demand stats
        # --------------------------------------------------------
        "mean_demand": float(np.mean(np.asarray(data.xi, dtype=float))),
        "std_demand": float(np.std(np.asarray(data.xi, dtype=float))),
        "sum_demand": float(np.sum(np.asarray(data.xi, dtype=float))),
        "mean_hit_prob": float(np.mean(np.asarray(data.p_i, dtype=float))),
        "std_hit_prob": float(np.std(np.asarray(data.p_i, dtype=float))),

        # --------------------------------------------------------
        # Solver / run status
        # --------------------------------------------------------
        "status_text": status_text,
        "problem_status": getattr(perf, "problem_status", None) if perf else None,
        "primal_solution_status": getattr(perf, "primal_solution_status", None) if perf else None,
        "dual_solution_status": getattr(perf, "dual_solution_status", None) if perf else None,
        "objective_reported": getattr(perf, "primal_obj_value", np.nan) if perf else np.nan,
        "dual_obj_value_reported": getattr(perf, "dual_obj_value", np.nan) if perf else np.nan,
        "wallclock_python": getattr(perf, "wallclock_python", np.nan) if perf else np.nan,

        # --------------------------------------------------------
        # Extra solver counters if available
        # --------------------------------------------------------
        "solve_time": safe_get(double_info, "mioTime"),
        "optimizer_time": safe_get(double_info, "optimizerTime"),
        "presolve_time": safe_get(double_info, "presolveTime"),

        "mio_num_relax": safe_get(int_info, "mioNumRelax"),
        "mio_nodes": safe_get(int_info, "mioNumBranches"),
        "mio_solutions": safe_get(int_info, "mioNumIntSolutions"),

        "simplex_iter": safe_get(lint_info, "simPrimalIter"),
        "intpnt_iter": safe_get(lint_info, "intpntIter"),

        # --------------------------------------------------------
        # Solution summaries if available
        # --------------------------------------------------------
        "objective_from_solution_r": float(np.sum(r_sol)) if r_sol is not None else np.nan,
        "solution_cost": getattr(sol, "cost", np.nan) if sol is not None else np.nan,

        "mean_r": float(np.mean(r_sol)) if r_sol is not None else np.nan,
        "max_r": float(np.max(r_sol)) if r_sol is not None else np.nan,
        "min_r": float(np.min(r_sol)) if r_sol is not None else np.nan,
        "std_r": float(np.std(r_sol)) if r_sol is not None else np.nan,
        "p90_r": float(np.percentile(r_sol, 90)) if r_sol is not None else np.nan,
        "p95_r": float(np.percentile(r_sol, 95)) if r_sol is not None else np.nan,

        # --------------------------------------------------------
        # Re-evaluated response-time summaries
        # --------------------------------------------------------
        "mean_r_eval": float(np.mean(rr_eval_arr)) if rr_eval_arr is not None else np.nan,
        "max_r_eval": float(np.max(rr_eval_arr)) if rr_eval_arr is not None else np.nan,
        "min_r_eval": float(np.min(rr_eval_arr)) if rr_eval_arr is not None else np.nan,
        "std_r_eval": float(np.std(rr_eval_arr)) if rr_eval_arr is not None else np.nan,

        "max_dev_r_eval": float(max_dev) if max_dev is not None else np.nan,
        "mean_dev_r_eval": float(mean_dev) if mean_dev is not None else np.nan,
    })
    # ------------------------------------------------------------
    # Derived solution summaries, if solution exists
    # ------------------------------------------------------------
    if sol is not None:
        try:
            row.update({
                "mean_muH": float(np.mean(sol.muH)),
                "mean_muM": float(np.mean(sol.muM)),
                "mean_LambdaH": float(np.mean(sol.LambdaH)),
                "mean_LambdaM": float(np.mean(sol.LambdaM)),
                "mean_Lambda": float(np.mean(sol.Lambda)),
                "max_rho": float(np.max(sol.rho)),
                "mean_rho": float(np.mean(sol.rho)),
            })
        except Exception:
            pass

    return row

