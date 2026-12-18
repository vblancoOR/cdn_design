import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cdn_paths import RAW_RESULTS_DIR

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cdn_class import *
from cdn_data import *
from cdn_model2 import *
from cdn_plot import *
from cdn_experiments import *


# ============================================================
# CONFIGURATION
# ============================================================

nn = 50
RESULTS_CSV = RAW_RESULTS_DIR / f"cdn_results{nn}_3.csv"
results_file = RESULTS_CSV
failed_file = RAW_RESULTS_DIR / f"F_cdn_results{nn}_3.csv"

I_list = [nn]


# ============================================================
# ROBUST KEY FUNCTIONS
# ============================================================

def clean_str(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except TypeError:
        pass

    s = str(x).strip()
    if s.lower() in {"none", "nan", "null", "{}"}:
        return ""
    return s


def safe_float(x, ndigits=8):
    return round(float(x), ndigits)


def safe_int(x):
    return int(float(x))


def get_beta_budget_from_row(row):
    if "beta_budget" in row.index:
        return row["beta_budget"]
    if "beta" in row.index:
        return row["beta"]
    raise KeyError("Neither 'beta_budget' nor 'beta' found in CSV.")


def get_obj_params_from_row(row):
    if "obj_params_str" in row.index:
        return row["obj_params_str"]
    if "obj_params" in row.index:
        return row["obj_params"]
    return ""


def params_to_key(params):
    if params is None:
        return ""
    try:
        return clean_str(params_to_str(params))
    except Exception:
        return clean_str(params)


def make_done_key(I, J, K, kappa2, beta_budget, objf, regime, seed, obj_params=""):
    return (
        safe_int(I),
        safe_int(J),
        safe_int(K),
        safe_float(kappa2),
        safe_float(beta_budget),
        clean_str(objf).lower(),
        clean_str(regime).upper(),
        safe_int(seed),
        clean_str(obj_params),
    )


def make_done_key_from_current(I, J, K, k2, beta_budget, obj, regime, seed, run_params):
    return make_done_key(
        I=I,
        J=J,
        K=K,
        kappa2=k2,
        beta_budget=beta_budget,
        objf=obj,
        regime=regime,
        seed=seed,
        obj_params=params_to_key(run_params),
    )


# ============================================================
# LOAD PREVIOUSLY SOLVED INSTANCES
# ============================================================

solved_keys = set()

if os.path.exists(RESULTS_CSV):
    df_prev = pd.read_csv(RESULTS_CSV)

    print(f"Loaded CSV rows: {len(df_prev)}")

    if "status_text" in df_prev.columns:
        df_prev = df_prev[
            df_prev["status_text"]
            .astype(str)
            .str.lower()
            .str.strip()
            .eq("ok")
        ]

    print(f"Successful rows in CSV: {len(df_prev)}")

    required_cols = {"I", "J", "K", "kappa2", "objf", "regime", "seed"}
    missing = required_cols.difference(df_prev.columns)

    if missing:
        raise KeyError(f"Missing required columns in {RESULTS_CSV}: {missing}")

    for _, row in df_prev.iterrows():
        try:
            key = make_done_key(
                I=row["I"],
                J=row["J"],
                K=row["K"],
                kappa2=row["kappa2"],
                beta_budget=get_beta_budget_from_row(row),
                objf=row["objf"],
                regime=row["regime"],
                seed=row["seed"],
                obj_params=get_obj_params_from_row(row),
            )
            solved_keys.add(key)
        except Exception as e:
            print(f"Warning: could not read previous row as solved key: {e}")

print(f"Loaded {len(solved_keys)} previously solved unique instances.")


# ============================================================
# MAIN LOOP
# ============================================================

it = 0

for I in I_list:

    for J in J_dict[I]:
        if J >= I:
            continue

        for K in K_list:
            for k2 in kappa2_list:
                for rep in rep_list:

                    seed = rep
                    rep_run = rep + 1

                    data, df_demand, df_origins = build_case_study_data_from_csv(
                        prefix=prefix,
                        I=I,
                        K=K,
                        J=J,
                        kappa1=1.0,
                        kappa2=1.0,
                        eps=1e-4,
                        cH_edge=1.0,
                        cM_edge=2.0,
                        seed=seed,
                    )

                    data.kappa2 = k2
                    GammaMIN = compute_gamma_min(data)

                    for beta_budget in beta_budget_list:
                        data.Gamma = beta_budget * GammaMIN["Gamma_min"]
                        data.beta = beta_budget

                        # Rebuild objective list for each beta/seed combination
                        # to avoid carrying modified threshold_penalty parameters
                        # across unrelated instances.
                        L = make_objective_list(I)

                        for obj, params in L:

                            run_params = params
                            if obj == "threshold_penalty" and params is not None:
                                run_params = dict(params)

                            for regime in ["DSR", "ISR", "UNC"]:

                                done_key = make_done_key_from_current(
                                    I=I,
                                    J=J,
                                    K=K,
                                    k2=k2,
                                    beta_budget=beta_budget,
                                    obj=obj,
                                    regime=regime,
                                    seed=seed,
                                    run_params=run_params,
                                )

                                if done_key in solved_keys:
                                    print(f"Skipping already solved: {done_key}")
                                    continue

                                run_tag = make_run_tag(
                                    regime, I, J, K, k2, beta_budget, obj, params, rep
                                )

                                print(
                                    f"{it + 1}) Solving: "
                                    f"{(I, J, K, beta_budget, data.kappa1, k2, obj, regime)} {params}"
                                )
                                it += 1

                                try:
                                    result = build_and_solve(
                                        data,
                                        solve=True,
                                        log=False,
                                        extract_sol=True,
                                        objf=obj,
                                        objective_params=run_params,
                                        service_regime=regime,
                                    )

                                    print(
                                        f"{regime} Edge Servers:",
                                        result.solution.x,
                                        "mu_H:",
                                        result.solution.muH,
                                        "mu_M:",
                                        result.solution.muM,
                                    )

                                    if obj == "sum":
                                        tau = np.percentile(result.solution.r, 75)

                                        for t, (obj2, params2) in enumerate(L):
                                            if obj2 == "threshold_penalty":
                                                new_params = dict(params2) if params2 is not None else {}
                                                new_params["tau"] = tau
                                                L[t] = (obj2, new_params)

                                    rr_eval = None
                                    max_dev = None
                                    mean_dev = None

                                    if (
                                        regime != "UNC"
                                        and getattr(result, "solution", None) is not None
                                        and getattr(result.solution, "r", None) is not None
                                    ):
                                        try:
                                            rr_eval, info = evaluate_response_times_from_solution(
                                                regime,
                                                data,
                                                result.solution,
                                            )

                                            rr_eval = np.asarray(rr_eval, dtype=float)

                                            dev = np.abs(
                                                rr_eval - np.asarray(result.solution.r, dtype=float)
                                            )

                                            max_dev = float(np.max(dev))
                                            mean_dev = float(np.mean(dev))

                                            print(
                                                f"  Evaluated response times: "
                                                f"rr_eval={rr_eval}, "
                                                f"max_dev={max_dev:.4f}, "
                                                f"mean_dev={mean_dev:.4f}"
                                            )

                                        except Exception as e_eval:
                                            print(f"Warning: evaluator failed for {run_tag}: {e_eval}")

                                    payload = {
                                        "run_tag": run_tag,
                                        "I": I,
                                        "J": J,
                                        "K": K,
                                        "regime": regime,
                                        "rep": rep_run,
                                        "seed": seed,
                                        "kappa1": float(data.kappa1),
                                        "kappa2": float(k2),
                                        "Gamma": float(data.Gamma),
                                        "beta_budget": float(beta_budget),
                                        "objf": obj,
                                        "obj_params": run_params,
                                        "obj_params_str": params_to_key(run_params),
                                        "data": data,
                                        "solution": result.solution,
                                        "performance": result.performance,
                                        "progress_log": result.progress_log,
                                        "rr_eval": rr_eval,
                                        "max_dev_r_eval": max_dev,
                                        "mean_dev_r_eval": mean_dev,
                                        "df_demand": df_demand,
                                        "df_origins": df_origins,
                                    }

                                    pkname = f"{run_tag}.pkl"
                                    fname = os.path.join(outdir, pkname)

                                    with open(fname, "wb") as f:
                                        pickle.dump(payload, f)

                                    row = build_extra_row(
                                        data=data,
                                        regime=regime,
                                        result=result,
                                        obj=obj,
                                        params=run_params,
                                        rep=rep_run,
                                        I=I,
                                        J=J,
                                        K=K,
                                        k2=k2,
                                        Gamma=data.Gamma,
                                        beta_budget=beta_budget,
                                        rr_eval=rr_eval,
                                        max_dev=max_dev,
                                        mean_dev=mean_dev,
                                        status_text="ok",
                                    )

                                    # Force consistent identifiers in the CSV
                                    row["rep"] = rep_run
                                    row["seed"] = seed
                                    row["kappa2"] = float(k2)
                                    row["beta_budget"] = float(beta_budget)
                                    row["objf"] = obj
                                    row["regime"] = regime
                                    row["obj_params_str"] = params_to_key(run_params)
                                    row["status_text"] = "ok"

                                    pd.DataFrame([row]).to_csv(
                                        results_file,
                                        mode="a",
                                        index=False,
                                        header=not os.path.exists(results_file),
                                    )

                                    solved_keys.add(done_key)

                                    perf = getattr(result, "performance", None)
                                    double_info = (
                                        getattr(perf, "double_info", {})
                                        if perf is not None
                                        else {}
                                    )

                                    if (
                                        getattr(result, "solution", None) is not None
                                        and getattr(result.solution, "r", None) is not None
                                    ):
                                        print(
                                            f"  done | obj={obj:18s} "
                                            f"beta_budget={beta_budget:.2f} "
                                            f"time={safe_get(double_info, 'mioTime'):.4f} "
                                            f"mean_r={np.mean(result.solution.r):.4f} "
                                            f"max_r={np.max(result.solution.r):.4f} "
                                            f"max_dev={max_dev if max_dev is not None else np.nan:.4f}"
                                        )
                                    else:
                                        print(
                                            f"  done | obj={obj:18s} "
                                            f"beta_budget={beta_budget:.2f} "
                                            f"time={safe_get(double_info, 'mioTime'):.4f} "
                                            f"no solution.r available"
                                        )

                                except Exception as e:
                                    print(f"  FAILED: {run_tag}")
                                    print(f"  Error: {e}")

                                    fail_row = {
                                        "I": I,
                                        "J": J,
                                        "K": K,
                                        "regime": regime,
                                        "rep": rep_run,
                                        "seed": seed,
                                        "kappa1": 1.0,
                                        "kappa2": float(k2),
                                        "Gamma": float(data.Gamma),
                                        "beta_budget": float(beta_budget),
                                        "objf": obj,
                                        "obj_params_str": params_to_key(run_params),
                                        "status_text": f"failed: {str(e)}",
                                    }

                                    pd.DataFrame([fail_row]).to_csv(
                                        failed_file,
                                        mode="a",
                                        index=False,
                                        header=not os.path.exists(failed_file),
                                    )