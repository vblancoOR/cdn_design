"""
Tables of the resubmission, from results/new/*.jsonl.   python analysis/cdn_tables_new.py
Writes results/new/tables/<table>.tex (body of the tabular) and .csv. Incomplete cells are
marked with the number of finished runs, so the tables can be generated at any moment.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from cdn_paths import ROOT
from cdn_model_new import Options, caida_instance, objective_value, response_times, sequential

RES = ROOT / "results" / "new"; OUT = RES / "tables"
FULL = "strengthened"
REG, OBJ = ["UNC", "DSR", "ISR"], ["wsum", "sum", "cvar", "exp"]
NAME = dict(wsum="WSUM", sum="SUM", cvar="CVaR", exp="EXP")
INST = ["I", "J", "K", "kappa2", "beta", "seed", "hit"]


def load(limits, configs):
    """Runs with these time limits and configurations, from all the stages."""
    R = []
    for f in RES.glob("*.jsonl"):
        for l in open(f) if f.stem != "test" else ():
            try:
                R.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    R = [r for r in R if r["ok"] and r["limit"] in limits and r["config"] in configs]
    df = pd.DataFrame(R)
    if len(df):
        df = df.drop_duplicates(INST + ["regime", "obj", "config"], keep="last")
        df["regime"] = pd.Categorical(df.regime, REG, ordered=True); df["obj"] = pd.Categorical(df.obj, OBJ, ordered=True)
    return df


def write(name, T, fmt="{:.2f}"):
    OUT.mkdir(parents=True, exist_ok=True); T.to_csv(OUT / f"{name}.csv")
    rows = T.reset_index(); last = None; L = []
    for _, r in rows.iterrows():
        c = [("" if pd.isna(v) else str(int(v)) if isinstance(v, (int, np.integer)) else fmt.format(v) if isinstance(v, (float, np.floating)) else NAME.get(v, str(v))) for v in r]
        L.append(" & ".join(c) + r" \\")
    (OUT / f"{name}.tex").write_text("\n".join(L) + "\n"); print(f"\n== {name}\n{T.round(3).to_string()}")


def inst(r):
    return caida_instance(int(r.I), int(r.J), int(r.K), r.kappa2, r.beta, int(r.seed), hit=r.hit)


def single():
    df = load([None], ["enum"])
    if df.empty: return
    df = df[df.hit == "degree"]
    write("single_scalability", df.groupby(["I", "regime"], observed=True).agg(time=("time", "median"), ipm=("ipm", "mean"), n=("I", "size")).unstack("regime"), "{:.3f}")
    write("single_regime", df.groupby(["regime", "obj"], observed=True).agg(mean=("time", "mean"), median=("time", "median"), max=("time", "max"), ipm=("ipm", "mean"), n=("I", "size")), "{:.3f}")


def multi():
    df = load([1800], [FULL])
    if df.empty: return
    df = df[(df.K == 3) & (df.hit == "degree")]                                          # the same 30 instances in all the cells
    df["unsolved"] = 100.0 * (df.gap > 1.01e-4); df["gapp"] = 100 * df.gap
    write("multi_cpu", df.pivot_table(index=["regime", "I", "J"], columns="obj", values=["time", "unsolved", "gapp"], observed=True)[["time", "unsolved", "gapp"]])
    write("multi_n", df.pivot_table(index=["regime", "I", "J"], columns="obj", values="gap", aggfunc="size", observed=True))
    write("model_size", df.groupby(["regime", "I", "J"], observed=True)[["n_var", "n_int", "n_con", "n_cones", "ncuts"]].mean(), "{:.0f}")


def ablation():
    df = load([1800], ["plain", FULL])                          # plain against strengthened
    if len(df) and (df.config == "plain").any():
        df = df[(df.K == 3) & (df.hit == "degree")]
        df["unsolved"] = 100.0 * ~(df.gap <= 1.01e-4); df["gapp"] = 100 * df.gap.fillna(1.0)
        both = df.groupby(INST + ["regime", "obj"], observed=True).config.transform("nunique") == 2
        write("compare", df[both].pivot_table(index=["regime", "I", "J"], columns="config", values=["time", "unsolved", "gapp"], observed=True)[["time", "unsolved", "gapp"]])
        write("compare_objective", df[both].groupby(["regime", "obj", "config"], observed=True).agg(time=("time", "mean"), unsolved=("unsolved", "mean"), gap=("gapp", "mean"), nodes=("nodes", "mean"), n=("I", "size")))
    df = load([600], list(Options.configs()))
    if df.empty: return
    df["config"] = pd.Categorical(df.config, list(Options.configs()), ordered=True); df["gap"] = df.gap.fillna(1.0)
    df["unsolved"] = 100.0 * (df.gap > 1.01e-4); df["gapp"] = 100 * df.gap
    write("ablation", df.pivot_table(index=["regime", "config"], columns=["I", "J"], values=["time", "gapp"], observed=True))
    write("ablation_summary", df.groupby(["regime", "config"], observed=True).agg(time=("time", "mean"), unsolved=("unsolved", "mean"), gap=("gapp", "mean"), nodes=("nodes", "mean"), n=("I", "size")))
    df = load([3600], [FULL])
    if len(df):
        df["gapp"] = 100 * df.gap; df["heur"] = 100 * (df.heur_obj / df.obj_value - 1)
        write("large", df.groupby(["regime", "I", "J"], observed=True).agg(gap=("gapp", "mean"), time=("time", "mean"), heur=("heur", "mean"), n_var=("n_var", "mean"), n_cones=("n_cones", "mean"), n=("I", "size")))


def quality():
    """Managerial tables. Cost of ignoring congestion: design of UNC, with the best speeds
    for it, against the solution of the congestion-aware model."""
    df = load([None, 1800], ["enum", FULL])
    if df.empty: return
    df["open"] = [len(set(a)) for a in df["assign"]]
    W = df.set_index(INST + ["obj", "regime"])
    U = W.xs("UNC", level="regime"); rows = []
    for ix, r in W.iterrows():
        *q, obj, reg = ix
        if reg == "UNC" or (*q, obj) not in U.index: continue
        r = pd.Series({**r.to_dict(), **dict(zip(INST, q))}); u = U.loc[(*q, obj)]; d = inst(r)
        uo = dict(assign=np.array(u["assign"]), origin=np.array(u["origin"]), x=np.array(u["x"]))
        s = sequential(d, reg, obj, uo); a, o = np.array(r["assign"]), np.array(r["origin"])
        rr = np.array(r["r"]); cong = rr - response_times(d, "UNC", a, o, np.array(r["x"]), None)
        rows.append({**dict(zip(INST, q)), "obj": obj, "regime": reg, "value": r["obj_value"], "unc_value": u["obj_value"],
                     "seq": s["obj"], "heur": r.get("heur_obj"), "open": r["open"], "gap": r.get("gap"),
                     "share": 100 * float(d.xi @ cong / (d.xi @ rr)), "mean_r": float(d.xi @ rr / d.xi.sum())})
    Q = pd.DataFrame(rows); Q["obj"] = pd.Categorical(Q.obj, OBJ, ordered=True); Q["regime"] = pd.Categorical(Q.regime, REG[1:], ordered=True)
    Q["ignoring"] = 100 * (Q.seq / Q.value - 1); Q["under"] = 100 * (1 - Q.unc_value / Q.value); Q["heur_dev"] = 100 * (Q.heur / Q.value - 1)
    OUT.mkdir(parents=True, exist_ok=True); Q.to_csv(OUT / "quality_by_instance.csv", index=False)
    M = Q[(Q.hit == "degree") & (Q.J > 1)]
    agg = dict(under=("under", "mean"), ignoring=("ignoring", "mean"), ignoring_max=("ignoring", "max"), share=("share", "mean"), open=("open", "mean"), heur=("heur_dev", "mean"), heur_max=("heur_dev", "max"), n=("I", "size"))
    if len(M):
        write("quality", M.groupby(["obj", "regime"], observed=True).agg(**agg))
        write("quality_beta", M.groupby(["beta", "J", "regime"], observed=True).agg(**agg))
        write("quality_size", M.groupby(["I", "J", "regime"], observed=True).agg(**agg))
    H = Q[(Q.I == 20) & (Q.K == 3) & Q.kappa2.isin([0.5, 1.5])]
    if (H.hit == "uniform").any(): write("hetero", H.groupby(["hit", "J", "regime"], observed=True).agg(**agg))
    # split (DSR) against pooled (ISR) capacity, with the same budget
    P = Q.pivot_table(index=INST + ["obj"], columns="regime", values="value", observed=True).dropna().reset_index()
    P["pool"] = 100 * (1 - P.ISR / P.DSR); P = P[P.hit == "degree"]
    write("pooling", P.pivot_table(index=["beta", "J"], columns="obj", values="pool", observed=True))
    # improvement with respect to |J|=1 (the same instance)
    V = df[df.hit == "degree"][INST + ["obj", "regime", "obj_value", "r"]].copy(); V["m"] = [np.mean(r) for r in V.r]
    V = V.pivot_table(index=[c for c in INST if c != "J"] + ["obj", "regime"], columns="J", values="obj_value", observed=True).dropna().reset_index()
    if {1, 2, 3} <= set(V.columns):
        for j in (2, 3): V[f"J{j}"] = 100 * (1 - V[j] / V[1])
        write("more_servers", V.groupby(["obj", "regime"], observed=True)[["J2", "J3"]].mean())
    # cross deviations between objectives
    C = []
    for q, g in df[(df.hit == "degree") & (df.J > 1)].groupby(INST + ["regime"], observed=True):
        if len(g) < 4: continue
        d = inst(pd.Series(dict(zip(INST, q)))); v = {o: np.array(r) for o, r in zip(g["obj"], g.r)}
        C += [(a, b, 100 * (objective_value(d, b, v[a]) / objective_value(d, b, v[b]) - 1)) for a in OBJ for b in OBJ]
    if C:
        C = pd.DataFrame(C, columns=["solution", "criterion", "dev"]).pivot_table(index="solution", columns="criterion", values="dev")
        write("cross", C.loc[OBJ, OBJ])


if __name__ == "__main__":
    for f in (single, multi, ablation, quality):
        f()
