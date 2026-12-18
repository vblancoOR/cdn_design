import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cdn_paths import RAW_RESULTS_DIR

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cdn_class import *
from cdn_data import *
from cdn_model2 import *
from cdn_plot import *
from cdn_experiments import *
import pickle


nn="large"
RESULTS_CSV = RAW_RESULTS_DIR / f"cdn_results{nn}.csv"
results_file = RESULTS_CSV
failed_file = RAW_RESULTS_DIR / f"F_cdn_results{nn}.csv"

I_list = [150, 200, 500, 1000]
def params_to_str_safe(params):
    return params_to_str(params)

def make_done_key(I, J, K, k2, beta_budget, obj, params, rep, regime):
    return (
        int(I),
        int(J),
        int(K),
        round(float(k2), 10),
        round(float(beta_budget), 10),
        str(obj),
        params_to_str(params),
        int(rep),
        str(regime).upper(),
    )


solved_keys = set()

if os.path.exists(RESULTS_CSV):
    df_prev = pd.read_csv(RESULTS_CSV)

    for _, row in df_prev.iterrows():
        status = str(row.get("status_text", "ok")).lower()

        # Only skip runs that finished correctly
        if status != "ok":
            continue

        solved_keys.add(
            make_done_key(
                I=row["I"],
                J=row["J"],
                K=row["K"],
                k2=row["kappa2"],
                beta_budget=row["beta_budget"],
                obj=row["objf"],
                params=row.get("obj_params_str", row.get("obj_params", None)),
                rep=row["rep"],
                regime=row["regime"],
            )
        )

print(f"Loaded {len(solved_keys)} previously solved runs.")

# ============================================================
# MAIN LOOP
# ============================================================

it = 0

for I in I_list:
    L = make_objective_list(I)

    for J in J_dict[I]:
        if J >= I:
            continue

        for K in K_list:
            for k2 in kappa2_list:
                for rep in rep_list:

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
                        seed=rep,
                    )

                    data.kappa2 = k2
                    GammaMIN = compute_gamma_min(data)

                    for beta_budget in beta_budget_list:
                        data.Gamma = beta_budget * GammaMIN["Gamma_min"]
                        data.beta = beta_budget

                        for obj, params in L:

                            run_params = params
                            if obj == "threshold_penalty" and params is not None:
                                run_params = dict(params)

                            for regime in ["DSR", "ISR", "UNC"]:

                                done_key = make_done_key(
                                    I=I,
                                    J=J,
                                    K=K,
                                    k2=k2,
                                    beta_budget=beta_budget,
                                    obj=obj,
                                    params=run_params,
                                    rep=rep + 1,
                                    regime=regime,
                                )

                                if done_key in solved_keys:
                                    print(f"Skipping already solved: {done_key}")
                                    continue

                                run_tag = make_run_tag(
                                    regime, I, J, K, k2, beta_budget, obj, params, rep
                                )

                                print(
                                    f"{it+1}) Solving: "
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
                                                regime, data, result.solution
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
                                        "rep": rep + 1,
                                        "seed": rep,
                                        "kappa1": float(data.kappa1),
                                        "kappa2": float(k2),
                                        "Gamma": float(data.Gamma),
                                        "beta_budget": float(beta_budget),
                                        "objf": obj,
                                        "obj_params": run_params,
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
                                        rep=rep,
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

                                    pd.DataFrame([row]).to_csv(
                                        results_file,
                                        mode="a",
                                        index=False,
                                        header=not os.path.exists(results_file),
                                    )

                                    solved_keys.add(done_key)

                                    perf = getattr(result, "performance", None)
                                    double_info = getattr(perf, "double_info", {}) if perf is not None else {}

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
                                        "rep": rep + 1,
                                        "seed": rep,
                                        "kappa1": 1.0,
                                        "kappa2": k2,
                                        "Gamma": data.Gamma,
                                        "beta_budget": beta_budget,
                                        "objf": obj,
                                        "obj_params_str": params_to_str(run_params),
                                        "status_text": f"failed: {str(e)}",
                                    }

                                    pd.DataFrame([fail_row]).to_csv(
                                        failed_file,
                                        mode="a",
                                        index=False,
                                        header=not os.path.exists(failed_file),
                                    )
                            