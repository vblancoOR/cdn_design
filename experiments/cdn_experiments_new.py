"""
Experiments of the resubmission (model in src/cdn_model_new.py).

    python experiments/cdn_experiments_new.py --list              number of runs by stage
    python experiments/cdn_experiments_new.py single small ...    run these stages (in order)
    python experiments/cdn_experiments_new.py --workers 8 all
    ./run_experiments_new.sh                                      installation, checks and all the stages

The results are appended to results/new/<stage>.jsonl (one line by run, including the
solution). It can be stopped at any moment: the finished runs are skipped the next time.
"""
import argparse, itertools, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from cdn_paths import ROOT
from cdn_model_new import (OBJECTIVES, REGIMES, TAU, KAPPA1, Options, caida_instance, heuristic,
                           solve_mip, solve_single_edge)

OUT = ROOT / "results" / "new"
KEYS = ("I", "J", "K", "kappa2", "beta", "seed", "hit", "regime", "obj", "config")
KAPPA2, BETA, SEEDS = (0.05, 0.5, 1.5), (1.01, 1.10), range(5)     # kappa2 relative to kappa1 (ms/km)


def grid(I, J, K, kappa2=KAPPA2, beta=BETA, seeds=SEEDS, hit=("degree",), obj=OBJECTIVES, config=("strengthened",)):
    # WSUM (the main measure) and the first configurations are run first
    for o, i, j, k, k2, b, s, h, reg, c in itertools.product(obj, I, J, K, kappa2, beta, seeds, hit, REGIMES, config):
        if (j == 1) == (c == "enum"):                           # enumeration of the origins only for |J|=1
            yield dict(zip(KEYS, (i, j, k, k2, b, s, h, reg, o, c)))


FULL = "strengthened"
STRATEGIES = tuple(Options.configs())                           # "bigM", "plain", ..., "strengthened+copies"

# stage: (time limit in seconds, runs)
STAGES = {
    # small instances, to check the installation (results in results/new/test.jsonl)
    "test": (60, lambda: grid((10,), (1, 2), (3,), (0.5,), (1.10,), seeds=(0,), config=("enum", "plain", FULL))),
    # |J|=1: |K| conic programs (M8, M9)
    "single": (None, lambda: grid((10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200), (1,), (1, 3, 5), config=("enum",))),
    # plain formulation (as in the paper) against the strengthened one, with the same time limit (M6)
    "compare": (1800, lambda: grid((10, 20, 30), (2, 3), (3,), (0.5,), config=("plain", FULL))),
    # contribution of each strategy
    "ablation": (600, lambda: grid((20, 30), (2, 3), (3,), (0.5,), (1.10,), obj=("wsum",), config=STRATEGIES)),
    # multi-edge, complete design
    "small": (1800, lambda: grid((10, 20), (2, 3), (1, 3, 5))),
    # heterogeneous hit probabilities, p_i ~ U(0.55,0.95)
    "hetero": (1800, lambda: grid((20,), (1, 2, 3), (3,), (0.5, 1.5), hit=("uniform",), config=("enum", FULL))),
    # larger instances (M6)
    "large": (3600, lambda: grid((75, 100), (3, 5), (3,), (0.5,), (1.10,), obj=("wsum",))),
    # multi-edge, |K|=3: 30 instances by cell, all the cells complete (M7)
    "medium": (1800, lambda: grid((30, 40, 50), (2, 3), (3,))),
}


def key(r):
    return tuple(r[k] for k in KEYS)


def run(job, limit):
    t0 = time.time()
    try:
        d = caida_instance(*(job[k] for k in ("I", "J", "K", "kappa2", "beta", "seed")), hit=job["hit"])
        if d.J == 1:
            res = solve_single_edge(d, job["regime"], job["obj"])
        else:
            h = heuristic(d, job["regime"], job["obj"])
            res = solve_mip(d, job["regime"], job["obj"], Options.configs()[job["config"]], heur=h, time_limit=limit)
            res.update(heur_obj=h["obj"], heur_time=h["heur_time"])
            if Options.configs()[job["config"]].tight_bounds:   # the strengthened models use the heuristic
                res["time"] += h["heur_time"]
        res = {k: (np.round(v, 8).tolist() if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v) for k, v in res.items()}
        res["obj_value"] = res.pop("obj")
        return {**job, "ok": True, "limit": limit, "elapsed": time.time() - t0, "tau": TAU, "kappa1": KAPPA1, **res}
    except Exception:
        return {**job, "ok": False, "error": traceback.format_exc()[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*"); ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--list", action="store_true"); ap.add_argument("--limit", type=float, help="other time limit (tests)")
    ap.add_argument("--check", action="store_true", help="MOSEK and data, and exit")
    ap.add_argument("--max", type=int, help="only the first runs (tests)"); ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.check:
        import platform, mosek
        d = caida_instance(10, 2, 3, 0.5, 1.10, 0); h = heuristic(d, "DSR", "wsum")
        r = solve_mip(d, "DSR", "wsum", heur=h, time_limit=60)
        print("Python", platform.python_version(), "| MOSEK", mosek.Env.getversion(), "| cores", os.cpu_count(), "| optimal value", round(r["obj"], 4), "gap", r["gap"])
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for st in ([q for q in STAGES if a.list or q != "test"] if a.list or a.stages == ["all"] else a.stages):
        limit, gen = STAGES[st]; jobs = list(gen()); f = a.out / f"{st}.jsonl"; done = set()
        # runs finished in any stage with the same time limit (some stages share instances)
        for g in ([f] * f.exists() if st == "test" else [g for g in a.out.glob("*.jsonl") if g.stem != "test"]):
            for l in open(g):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:                    # line cut by an interruption
                    continue
                if r["ok"] and r["limit"] == (a.limit or limit):
                    done.add(key(r))
        todo = [j for j in jobs if key(j) not in done][:a.max]
        worst = len([j for j in jobs if key(j) not in done]) * (limit or 1) / a.workers / 3600
        print(f"{st}: {len(jobs)} runs, at most {worst:.0f} h with {a.workers} workers, {len(jobs) - len([j for j in jobs if key(j) not in done])} finished, time limit {a.limit or limit}", flush=True)
        if a.list or not todo:
            continue
        t0, n, bad = time.time(), 0, 0
        with ProcessPoolExecutor(a.workers) as ex, open(f, "a") as out:
            out.write("\n" if f.stat().st_size else "")         # after an interruption
            for fu in as_completed([ex.submit(run, j, a.limit or limit) for j in todo]):
                r = fu.result(); n += 1; bad += not r["ok"]
                out.write(json.dumps(r) + "\n"); out.flush()
                if n % 20 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {st} {n}/{len(todo)}  failed {bad}  {el/3600:.2f} h, remaining (linear) {el/n*(len(todo)-n)/3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
