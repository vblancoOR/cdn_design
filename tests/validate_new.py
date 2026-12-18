"""Validation of src/cdn_model_new.py: every configuration of the model against the
enumeration of all the assignments. Run: python tests/validate_new.py [instances]"""
import sys, itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from cdn_model_new import *


def instance(q):
    rng = np.random.default_rng(q); J = 2 + q % 2; I = 6 if J == 2 else 5
    return Instance(rng.uniform(0, 10, (I, 2)), rng.uniform(0, 10, (2, 2)), rng.uniform(.3, 2, I), rng.uniform(.3, .95, I), J,
                    kappa2=[.1, .5, 1.5][q % 3], beta=[1.05, 1.3][q // 2 % 2], alpha=.7, zeta=.05)


def check(a):
    q, reg, obj = a; d = instance(q); out = []
    ref = brute_force(d, reg, obj)["obj"]; tol = 3e-4 * abs(ref)
    h = heuristic(d, reg, obj)
    if h["obj"] < ref - 1e-5 * abs(ref):
        out.append((a, "heuristic", h["obj"], ref))
    for name, o in Options.configs().items():
        s = solve_mip(d, reg, obj, o, heur=h)
        # value of the design, value of the model, and bound
        if abs(s["obj"] - ref) > tol or abs(s["mip_obj"] - ref) > tol or s["bound"] > ref * (1 + 1e-5):
            out.append((a, name, s["obj"], s["mip_obj"], s["bound"], ref))
    return out, (h["obj"] - ref) / abs(ref)


if __name__ == "__main__":
    # example of the Associate Editor (AE.4): DSR 0.83, ISR 0.42
    d = Instance(np.zeros((1, 2)), np.zeros((1, 2)), np.array([2.0]), np.array([0.5]), 1, omega=(1.0, 1.0), beta=2.2)
    for reg, val in (("DSR", 1 / 1.2), ("ISR", 1 / 2.4)):
        v = solve_single_edge(d, reg, "sum")["obj"]; assert abs(v - val) < 1e-5; print("AE.4 example", reg, round(v, 4))
    L = list(itertools.product(range(int(sys.argv[1]) if len(sys.argv) > 1 else 12), REGIMES, OBJECTIVES))
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(check, L))
    bad = [b for r, _ in R for b in r]
    print(len(L), "problems,", len(L) * len(Options.configs()), "MIP solves,", len(bad), "differences; max. error of the heuristic", max(g for _, g in R))
    for b in bad: print("  ", *b)
