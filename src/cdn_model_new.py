"""
CDN design with congestion: corrected model (IJOC resubmission).

Differences with cdn_model2.py (previous version of the paper):
  * [AE.1, R2.7, R2.8] The response time is the one of each demand point i:
        E[R_i] = kappa1 D(a_i,x_j) + E[T_ij] + kappa2 (1-p_i) D(x_j,b_k).
  * [AE.1] Demand-weighted objective ("wsum").
  * [AE.4] Both regimes buy the same resource, processing speed, with unit cost c.
    A request of type t needs an average work omega[t].
        DSR: speeds s_jt, mu_jt = s_jt/omega_t,  sum_j sum_t c s_jt <= Gamma
        ISR: one speed s_j, mu_jt = s_j/omega_t, sum_j c s_j       <= Gamma
  * [AE.2] Empty edge servers are allowed; |J|=1 is solved as |K| conic programs.
  * [AE.5] Optional enhancements (see Options), each of them can be switched off.

Types of request: 0 = hit, 1 = miss. Distances are Euclidean.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import numpy as np
import mosek.fusion as mf

E, D_ = mf.Expr, mf.Domain
REGIMES = ("UNC", "DSR", "ISR")
OBJECTIVES = ("wsum", "sum", "cvar", "exp")


# ============================================================
# DATA
# ============================================================
@dataclass
class Instance:
    a: np.ndarray               # demand points (I, m)
    b: np.ndarray               # origin servers (K, m)
    xi: np.ndarray              # request rates (I,)
    p: np.ndarray               # hit probabilities (I,)
    J: int
    kappa1: float = 1.0
    kappa2: float = 0.5
    omega: tuple = (1.0, 2.0)   # average work of a hit and of a miss
    c: float = 1.0              # cost of a unit of speed
    beta: float = 1.10          # Gamma = beta * Gamma_min
    eps: float = 1e-4           # stability margin
    alpha: float = 0.90         # CVaR level
    zeta: float = 0.005         # EXP parameter

    def __post_init__(self):
        self.I, self.m = self.a.shape
        self.K = len(self.b)
        self.P = np.column_stack([self.p, 1 - self.p])          # p_i^t
        self.om = np.asarray(self.omega, float)
        self.lam = self.xi[:, None] * self.P                    # xi_i p_i^t
        self.load = self.lam @ self.om                          # work per unit of time of i
        self.load2 = self.lam @ self.om**2
        self.Gamma_min = self.c * self.load.sum()               # the same for DSR and ISR
        self.Gamma = self.beta * self.Gamma_min
        self.dab = np.linalg.norm(self.a[:, None] - self.b[None], axis=2)
        self.daa = np.linalg.norm(self.a[:, None] - self.a[None], axis=2)
        self.dbb = np.linalg.norm(self.b[:, None] - self.b[None], axis=2)
        self.Delta = max(self.daa.max(), self.dab.max(), self.dbb.max())


@dataclass
class Options:
    """Formulation and strengthening strategies. The default values are the strengthened model."""
    # congestion: "persp" (one cone by demand point and server, with z_ij, as in the paper), "bigM"
    # (one cone by server and big-M constants), or "auto" (persp for DSR and bigM for ISR)
    congestion: str = "auto"
    tight_bounds: bool = True   # big-M by demand point/origin instead of Delta; locations in a box
    symmetry: str = "assign"    # "assign" (servers in order of appearance), "x" (first coordinate), "none"
    valid_ineq: bool = True     # geometric and pooling inequalities
    warm_start: bool = True     # start from the solution of the heuristic
    distance_copies: bool = False   # perspective of the distances, with copies of x_j for each i
    cut_rounds: int = 15
    cluster_size: int = 4       # sets of up to |J|+cluster_size points in the geometric inequalities

    @staticmethod
    def configs():
        """"plain" is (CDN-MICP) as it is in the paper. Each of the next ones adds a strategy."""
        return {
            "bigM": Options("bigM", False, "none", False, False),
            "plain": Options("persp", False, "none", False, False),
            "S1-bounds": Options("persp", True, "none", False, False),
            "S2-symmetry": Options("persp", True, "assign", False, False),
            "S3-ineq": Options("persp", True, "assign", True, False),
            "S4-cones": Options("auto", True, "assign", True, False),
            "strengthened": Options(),
            "strengthened+copies": Options(distance_copies=True),
        }


# ============================================================
# EVALUATION (closed-form expressions, independent of the models)
# ============================================================
def response_times(d: Instance, regime, assign, origin, x, s):
    """E[R_i] for a given design. s: (J,2) under DSR, (J,) under ISR, ignored under UNC."""
    i = np.arange(d.I)
    r = (d.kappa1 * np.linalg.norm(d.a - x[assign], axis=1)
         + d.kappa2 * d.P[:, 1] * np.linalg.norm(x[assign] - d.b[origin[assign]], axis=1))
    if regime == "UNC":
        return r
    Z = np.zeros((d.I, d.J)); Z[i, assign] = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        if regime == "DSR":
            soj = 1 / (s / d.om - Z.T @ d.lam)                  # 1/(mu-Lambda)
            return r + (d.P * soj[assign]).sum(1)
        al, be = Z.T @ d.load, Z.T @ d.load2
        W = be / (s * (s - al))
        return r + d.P @ d.om / s[assign] + W[assign]


def objective_value(d: Instance, obj, r):
    if obj == "wsum":
        return float(d.xi @ r / d.xi.sum())
    if obj == "sum":
        return float(r.sum())
    if obj == "exp":
        return float(np.exp(d.zeta * r).sum())
    if obj == "cvar":                                           # minimum over the breakpoints
        return float(min(t + np.maximum(r - t, 0).sum() / ((1 - d.alpha) * d.I) for t in r))
    raise ValueError(obj)


def _add_objective(M, d, obj, r):
    if obj == "wsum":
        ex = E.dot((d.xi / d.xi.sum()).tolist(), r)
    elif obj == "sum":
        ex = E.sum(r)
    elif obj == "cvar":
        t, u = M.variable(1, D_.unbounded()), M.variable(d.I, D_.greaterThan(0.0))
        M.constraint(E.sub(E.add(u, E.repeat(t, d.I, 0)), r), D_.greaterThan(0.0))
        ex = E.add(t, E.mul(1 / ((1 - d.alpha) * d.I), E.sum(u)))
    elif obj == "exp":
        u = M.variable(d.I, D_.greaterThan(0.0))
        M.constraint(E.hstack(u, E.constTerm([1.0] * d.I), E.mul(d.zeta, r)), D_.inPExpCone())
        ex = E.sum(u)
    else:
        raise ValueError(obj)
    M.objective(mf.ObjectiveSense.Minimize, ex)


# ============================================================
# FIXED ASSIGNMENT: continuous conic program in (x, s)
# ============================================================
def solve_fixed(d: Instance, regime, obj, assign, origin):
    """Optimal locations and speeds for a fixed assignment z (assign) and y (origin)."""
    for tol in (None, 1e-7, 1e-6):                              # looser tolerances if MOSEK stalls
        try:
            return _solve_fixed(d, regime, obj, assign, origin, tol)
        except mf.SolutionError as e:
            err = e
    raise err


def _solve_fixed(d: Instance, regime, obj, assign, origin, tol=None):
    """Optimal locations and speeds for a fixed assignment z (assign) and y (origin)."""
    assign, origin = np.asarray(assign), np.asarray(origin)
    used = np.unique(assign); n = len(used)
    pos = np.full(d.J, -1); pos[used] = np.arange(n); g = pos[assign]
    bj = d.b[origin[used]]
    with mf.Model() as M:
        M.setSolverParam("numThreads", 1)
        if tol:
            for q in ("RelGap", "Pfeas", "Dfeas"):
                M.setSolverParam("intpntCoTol" + q, tol)
        x = M.variable([n, d.m], D_.unbounded())
        Da, Db = M.variable(d.I, D_.greaterThan(0.0)), M.variable(n, D_.greaterThan(0.0))
        r = M.variable(d.I, D_.unbounded())
        M.constraint(E.hstack(Da, E.sub(x.pick([[int(q), k] for q in g for k in range(d.m)]).reshape(d.I, d.m), d.a)), D_.inQCone())
        M.constraint(E.hstack(Db, E.sub(x, bj)), D_.inQCone())
        G = np.zeros((d.I, n)); G[np.arange(d.I), g] = 1
        ex = [E.mul(d.kappa1, Da), E.mul(mf.Matrix.dense(d.kappa2 * d.P[:, [1]] * G), Db)]
        if regime == "DSR":
            Lam = G.T @ d.lam
            u = M.variable([n, 2], D_.greaterThan(d.eps)); th = M.variable([n, 2], D_.greaterThan(0.0))
            M.constraint(E.hstack(E.mul(0.5, E.flatten(u)), E.flatten(th), E.constTerm([1.0] * (2 * n))), D_.inRotatedQCone())
            # s = omega (u + Lambda)
            M.constraint(E.mul(d.c, E.dot(np.tile(d.om, (n, 1)), u)), D_.lessThan(d.Gamma - d.c * float((Lam @ d.om).sum())))
            ex.append(E.mul(mf.Matrix.dense(np.hstack([d.P[:, [0]] * G, d.P[:, [1]] * G])), E.flatten(th.transpose())))
        elif regime == "ISR":
            al, be = G.T @ d.load, G.T @ d.load2
            v = M.variable(n, D_.greaterThan(d.eps)); ph = M.variable(n, D_.greaterThan(0.0)); W = M.variable(n, D_.greaterThan(0.0))
            s = E.add(v, al)
            M.constraint(E.hstack(E.mul(0.5, s), ph, E.constTerm([1.0] * n)), D_.inRotatedQCone())
            M.constraint(E.hstack([W, s, v, E.constTerm(np.cbrt(be))]), D_.inPGeoMeanCone())   # W s v >= beta
            M.constraint(E.mul(d.c, E.sum(v)), D_.lessThan(d.Gamma - d.c * float(al.sum())))
            ex += [E.mul(mf.Matrix.dense((d.P @ d.om)[:, None] * G), ph), E.mul(mf.Matrix.dense(G), W)]
        M.constraint(E.sub(r, E.add(ex)), D_.greaterThan(0.0))
        _add_objective(M, d, obj, r)
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
        M.solve()
        X = np.zeros((d.J, d.m)); X[:] = d.a.mean(0); X[used] = np.array(x.level()).reshape(n, d.m)
        if regime == "DSR":
            S = np.zeros((d.J, 2)); S[used] = d.om * (np.array(u.level()).reshape(n, 2) + Lam)
        elif regime == "ISR":
            S = np.zeros(d.J); S[used] = np.array(v.level()) + al
        else:
            S = None
        iters = M.getSolverIntInfo("intpntIter")
        t = M.getSolverDoubleInfo("optimizerTime")
    rr = response_times(d, regime, assign, origin, X, S)
    return dict(obj=objective_value(d, obj, rr), assign=assign, origin=origin, x=X, s=S, r=rr, ipm=iters, time=t)


def solve_single_edge(d: Instance, regime, obj):
    """|J|=1: exact solution through |K| continuous conic programs (Proposition 5)."""
    assert d.J == 1
    sols = [solve_fixed(d, regime, obj, np.zeros(d.I, int), np.array([k])) for k in range(d.K)]
    best = dict(min(sols, key=lambda q: q["obj"]))
    best.update(time=sum(q["time"] for q in sols), ipm=sum(q["ipm"] for q in sols), n_programs=d.K)
    return best


# ============================================================
# HEURISTIC: multistart location-allocation + capacity + local search
# ============================================================
def _nearest_origin(d, x):
    return np.linalg.norm(x[:, None] - d.b[None], axis=2).argmin(1)


def _cooper(d, n, rng, w, iters=60):
    """Alternating location-allocation for the uncongested problem with n servers."""
    x = d.a[rng.choice(d.I, n, replace=False)].copy(); old = None
    for _ in range(iters):
        o = _nearest_origin(d, x)
        cost = (d.kappa1 * np.linalg.norm(d.a[:, None] - x[None], axis=2)
                + d.kappa2 * d.P[:, [1]] * np.linalg.norm(x - d.b[o], axis=1)[None])
        g = cost.argmin(1)
        if old is not None and (g == old).all():
            break
        old = g
        for j in range(n):                                      # Weiszfeld steps
            q = g == j
            if not q.any():
                continue
            pts = np.vstack([d.a[q], d.b[o[j]]])
            ww = np.append(w[q] * d.kappa1, (w[q] * d.kappa2 * d.P[q, 1]).sum())
            for _ in range(15):
                h = ww / np.maximum(np.linalg.norm(pts - x[j], axis=1), 1e-7)
                x[j] = h @ pts / h.sum()
    return g, o, float((w * cost.min(1)).sum())


def heuristic(d: Instance, regime, obj, starts=30, pool=4, max_time=60.0, seed=0):
    """Feasible solution. Considers also designs with fewer open servers than |J|."""
    t0 = time.perf_counter(); rng = np.random.default_rng(seed)
    w = d.xi / d.xi.mean() if obj == "wsum" else np.ones(d.I)
    cand, seen = [], set()
    for n in range(1, min(d.J, d.I) + 1):
        loc = {}
        for _ in range(starts if n > 1 else 1):
            g, o, v = _cooper(d, n, rng, w)
            _, g0 = np.unique(g, return_index=True)             # canonical labels
            order = {g[k]: q for q, k in enumerate(sorted(g0))}
            key = tuple(order[q] for q in g)
            loc[key] = (v, np.array(key), np.array([o[j] for j in order] + [0] * (d.J - len(order))))
        cand += sorted(loc.values(), key=lambda q: q[0])[:pool]

    def evaluate(g, o):
        sol = solve_fixed(d, regime, obj, g, o)
        for _ in range(5):                                      # update the origins
            o2 = _nearest_origin(d, sol["x"]); used = np.unique(g)
            if (o2[used] == sol["origin"][used]).all():
                break
            new = solve_fixed(d, regime, obj, g, o2)
            if new["obj"] >= sol["obj"] - 1e-9:
                break
            sol = new
        return sol

    best = None
    for v, g, o in cand:
        if tuple(g) in seen:
            continue
        seen.add(tuple(g)); sol = evaluate(g, o)
        if best is None or sol["obj"] < best["obj"]:
            best = sol
    improved = d.J > 1
    while improved and time.perf_counter() - t0 < max_time:     # move one demand point
        improved = False
        g = best["assign"]
        dist = np.linalg.norm(d.a[:, None] - best["x"][None], axis=2)
        moves = sorted(((dist[i, j] - dist[i, g[i]], i, j) for i in range(d.I) for j in np.unique(g) if j != g[i]))
        for _, i, j in moves[:2 * d.I]:
            g2 = best["assign"].copy(); g2[i] = j
            if tuple(g2) in seen:
                continue
            seen.add(tuple(g2)); sol = solve_fixed(d, regime, obj, g2, best["origin"])
            if sol["obj"] < best["obj"] - 1e-7 * abs(best["obj"]):
                best, improved = sol, True
                break
            if time.perf_counter() - t0 > max_time:
                break
    best = dict(best); best["heur_time"] = time.perf_counter() - t0
    return best


def sequential(d: Instance, regime, obj, unc_solution):
    """Baseline: assignment and locations of UNC, and then only the speeds are optimized."""
    g, o, x = unc_solution["assign"], unc_solution["origin"], unc_solution["x"]
    Z = np.eye(d.J)[g]
    base = response_times(d, "UNC", g, o, x, None)
    used = np.unique(g); n = len(used); G = Z[:, used]
    with mf.Model() as M:
        M.setSolverParam("numThreads", 1)
        r = M.variable(d.I, D_.unbounded())
        if regime == "DSR":
            Lam = G.T @ d.lam
            u = M.variable([n, 2], D_.greaterThan(d.eps)); th = M.variable([n, 2], D_.greaterThan(0.0))
            M.constraint(E.hstack(E.mul(0.5, E.flatten(u)), E.flatten(th), E.constTerm([1.0] * (2 * n))), D_.inRotatedQCone())
            M.constraint(E.mul(d.c, E.dot(np.tile(d.om, (n, 1)), u)), D_.lessThan(d.Gamma - d.c * float((Lam @ d.om).sum())))
            cong = E.mul(mf.Matrix.dense(np.hstack([d.P[:, [0]] * G, d.P[:, [1]] * G])), E.flatten(th.transpose()))
        else:
            al, be = G.T @ d.load, G.T @ d.load2
            v = M.variable(n, D_.greaterThan(d.eps)); ph = M.variable(n, D_.greaterThan(0.0)); W = M.variable(n, D_.greaterThan(0.0))
            s = E.add(v, al)
            M.constraint(E.hstack(E.mul(0.5, s), ph, E.constTerm([1.0] * n)), D_.inRotatedQCone())
            M.constraint(E.hstack([W, s, v, E.constTerm(np.cbrt(be))]), D_.inPGeoMeanCone())
            M.constraint(E.mul(d.c, E.sum(v)), D_.lessThan(d.Gamma - d.c * float(al.sum())))
            cong = E.add(E.mul(mf.Matrix.dense((d.P @ d.om)[:, None] * G), ph), E.mul(mf.Matrix.dense(G), W))
        M.constraint(E.sub(r, cong), D_.greaterThan(base))
        _add_objective(M, d, obj, r)
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
        M.solve()
        if regime == "DSR":
            S = np.zeros((d.J, 2)); S[used] = d.om * (np.array(u.level()).reshape(n, 2) + Lam)
        else:
            S = np.zeros(d.J); S[used] = np.array(v.level()) + al
    rr = response_times(d, regime, g, o, x, S)
    return dict(obj=objective_value(d, obj, rr), assign=g, origin=o, x=x, s=S, r=rr)


# ============================================================
# BOUNDS
# ============================================================
def lower_bounds_r(d):
    """r_i >= min(kappa1, kappa2(1-p_i)) min_k D(a_i,b_k), by the triangle inequality."""
    return np.minimum(d.kappa1, d.kappa2 * d.P[:, 1]) * d.dab.min(1)


def upper_bounds_r(d, obj, ub):
    """Upper bound on each r_i in any solution with objective value not greater than ub."""
    lb = lower_bounds_r(d)
    if obj == "wsum":
        return (ub * d.xi.sum() - d.xi @ lb + d.xi * lb) / d.xi
    if obj == "sum":
        return ub - lb.sum() + lb
    if obj == "exp":
        e = np.exp(d.zeta * lb)
        return np.log(ub - e.sum() + e) / d.zeta
    # the CVaR is at least the average of the max(1,(1-alpha)I) largest values
    return np.full(d.I, ub * max(1.0, (1 - d.alpha) * d.I))


def farthest_first(d):
    """Order of the demand points used to break symmetries."""
    o = [int(d.daa.sum(1).argmax())]; dm = d.daa[o[0]].copy()
    while len(o) < d.I:
        dm[o] = -1; i = int(dm.argmax()); o.append(i); dm = np.minimum(dm, d.daa[i])
    return o


def separate_tuples(d, Dval, beam=3000, max_cuts=200):
    """Among |J|+1 demand points, two of them share a server, so that, by the triangle
    inequality,  sum_{i in S} D_i >= min_{i,i' in S} D(a_i,a_i')  for all |S| = |J|+1.
    Beam search of violated inequalities."""
    iu = np.triu_indices(d.I, 1)
    S = np.column_stack(iu); mn = d.daa[iu]; su = Dval[iu[0]] + Dval[iu[1]]
    for size in range(2, d.J + 1):
        if len(S) > beam:
            q = np.argpartition(su - mn, beam)[:beam]; S, mn, su = S[q], mn[q], su[q]
        m2 = np.minimum(mn[:, None], np.min([d.daa[S[:, c]] for c in range(size)], axis=0))
        val = m2 - su[:, None] - Dval[None]
        for c in range(size):
            val[np.arange(len(S)), S[:, c]] = -np.inf
        nb = min(beam, val.size - 1)
        q = np.argpartition(-val.ravel(), nb)[:nb]; q = q[np.isfinite(val.ravel()[q])]
        row, i = np.unravel_index(q, val.shape)
        S = np.sort(np.column_stack([S[row], i]), axis=1); mn, su = m2[row, i], su[row] + Dval[i]
        S, f = np.unique(S, axis=0, return_index=True); mn, su = mn[f], su[f]
    viol = mn - su; out, cnt = [], np.zeros(d.I, int)
    for q in np.argsort(-viol):
        if viol[q] < 1e-3 * d.Delta or len(out) >= max_cuts:
            break
        if cnt[S[q]].min() >= 4:                                # diversity
            continue
        cnt[S[q]] += 1; out.append((S[q], mn[q]))
    return out


def cluster_bound(d, S):
    """Lower bound of the total distance from the points of each row of S to |J| servers.
    A cluster C satisfies sum_{i in C} D(a_i,x) >= sum of its pairwise distances/(|C|-1)
    (triangle inequality), and the bound is the best partition of the row in |J| clusters."""
    N, q = S.shape; full = (1 << q) - 1
    P = d.daa[S[:, :, None], S[:, None, :]]
    L = np.zeros((full + 1, N))
    for mask in range(1, full + 1):
        e = [k for k in range(q) if mask >> k & 1]
        if len(e) > 1:
            L[mask] = sum(P[:, u, v] for u, v in itertools.combinations(e, 2)) / (len(e) - 1)
    f = L.copy()
    for _ in range(d.J - 1):
        g = f.copy()
        for mask in range(1, full + 1):
            low = mask & -mask; sub = mask
            while sub:
                if sub & low and sub != mask:
                    g[mask] = np.minimum(g[mask], L[sub] + f[mask ^ sub])
                sub = (sub - 1) & mask
        f = g
    return f[full]


def separate_clusters(d, Dval, tuples, size, width=40):
    """Extends the sets of `tuples` up to `size` points, keeping the most violated ones."""
    out = []; pool = [q[0] for q in tuples[:width]]
    while pool and len(pool[0]) < min(size, d.I):
        C = np.unique([np.sort(np.append(S, i)) for S in pool for i in range(d.I) if i not in S], axis=0)
        v = cluster_bound(d, C); viol = v - Dval[C].sum(1)
        q = np.argsort(-viol)[:width]
        pool = [C[k] for k in q]
        out += [(C[k], v[k]) for k in q if viol[k] > 1e-3 * d.Delta]
    return out


# ============================================================
# MIXED-INTEGER CONIC MODEL
# ============================================================
def solve_mip(d: Instance, regime, obj, opt: Options | None = None, heur=None,
              time_limit=3600.0, threads=1, log=False, relax_only=False):
    """Solves (CDN-MICP). heur: solution of `heuristic` (its value gives the bound on r;
    it is the starting solution only if opt.warm_start)."""
    opt = opt or Options()
    persp = opt.congestion == "persp" or (opt.congestion == "auto" and regime == "DSR")
    I, J, K, m = d.I, d.J, d.K, d.m
    t0 = time.perf_counter()
    if heur is None:
        heur = heuristic(d, regime, obj)
    Rub = upper_bounds_r(d, obj, heur["obj"] * (1 + 1e-6) + 1e-6)
    Wub = float(Rub.max())
    if opt.tight_bounds:          # the farthest point of the convex hull is one of the points
        Ma = np.maximum(d.daa.max(1), d.dab.max(1))
        Mb = np.maximum(d.dab.max(0), d.dbb.max(0))
        Dbub = float(Mb.min())
    else:
        Ma, Mb, Dbub = np.full(I, d.Delta), np.full(K, d.Delta), d.Delta

    M = mf.Model("CDN_new")
    try:
        M.setSolverParam("numThreads", threads)
        if log:
            import sys
            M.setLogHandler(sys.stdout)
        z = M.variable("z", [I, J], D_.inRange(0.0, 1.0))
        y = M.variable("y", [J, K], D_.inRange(0.0, 1.0))
        x = M.variable("x", [J, m], D_.unbounded())
        Da = M.variable("Da", I, D_.greaterThan(0.0))
        Db = M.variable("Db", J, D_.greaterThan(0.0))
        V = M.variable("V", I, D_.greaterThan(0.0))             # V_i = D^b of the server of i
        r = M.variable("r", I, D_.greaterThan(0.0))
        M.constraint(E.sum(z, 1), D_.equalsTo(1.0))
        M.constraint(E.sum(y, 1), D_.equalsTo(1.0))

        ii, jj = np.repeat(np.arange(I), J), np.tile(np.arange(J), I)
        zf = E.flatten(z)
        def sel(rows, n):                                       # selection matrix
            return mf.Matrix.sparse(len(rows), n, list(range(len(rows))), [int(q) for q in rows], [1.0] * len(rows))
        Ri, Rj = sel(ii, I), sel(jj, J)
        # distances
        M.constraint(E.hstack(E.add(E.mul(Ri, Da), E.mulElm(Ma[ii].tolist(), E.sub(1.0, zf))),
                              E.sub(d.a[ii], E.mul(Rj, x))), D_.inQCone())
        lo, hi = np.vstack([d.a, d.b]).min(0), np.vstack([d.a, d.b]).max(0)
        if opt.tight_bounds:
            M.constraint(x, D_.inRange(np.tile(lo, (J, 1)), np.tile(hi, (J, 1))))
        if opt.distance_copies:                                 # xh_ij = z_ij x_j,  D_i >= sum_j |z_ij a_i - xh_ij|
            xh, dt = M.variable([I * J, m], D_.unbounded()), M.variable(I * J, D_.greaterThan(0.0))
            Zm = E.repeat(E.reshape(zf, I * J, 1), m, 1); Lo, Hi = np.tile(lo, (I * J, 1)), np.tile(hi, (I * J, 1))
            xr = E.sub(E.mul(Rj, x), xh); zc = E.sub(1.0, Zm)
            M.constraint(E.sub(xh, E.mulElm(Lo, Zm)), D_.greaterThan(0.0)); M.constraint(E.sub(xh, E.mulElm(Hi, Zm)), D_.lessThan(0.0))
            M.constraint(E.sub(xr, E.mulElm(Lo, zc)), D_.greaterThan(0.0)); M.constraint(E.sub(xr, E.mulElm(Hi, zc)), D_.lessThan(0.0))
            M.constraint(E.hstack(dt, E.sub(E.mulElm(d.a[ii], Zm), xh)), D_.inQCone())
            M.constraint(E.sub(Da, E.sum(dt.reshape(I, J), 1)), D_.greaterThan(0.0))
        j2, k2 = np.repeat(np.arange(J), K), np.tile(np.arange(K), J)
        M.constraint(E.hstack(E.add(E.mul(sel(j2, J), Db), E.mulElm(Mb[k2].tolist(), E.sub(1.0, E.flatten(y)))),
                              E.sub(d.b[k2], E.mul(sel(j2, J), x))), D_.inQCone())
        M.constraint(E.add(E.sub(E.mul(Ri, V), E.mul(Rj, Db)), E.mul(Dbub, E.sub(1.0, zf))), D_.greaterThan(0.0))

        resp = [E.mul(d.kappa1, Da), E.mulElm((d.kappa2 * d.P[:, 1]).tolist(), V)]
        # ---------------------------------------------------- congestion
        if not persp and regime != "UNC":             # w_j = 1 if j is open (empty servers are free)
            wo = M.variable("open", J, D_.inRange(0.0, 1.0))
            M.constraint(E.sub(E.mul(Rj, wo), zf), D_.greaterThan(0.0))
        if regime == "DSR":
            s = M.variable("s", [J, 2], D_.greaterThan(0.0))
            M.constraint(E.mul(d.c, E.sum(s)), D_.lessThan(d.Gamma))
            for t in range(2):
                u = E.sub(E.mul(1 / d.om[t], s.slice([0, t], [J, t + 1]).reshape(J)), E.reshape(E.mul(mf.Matrix.dense(d.lam[:, [t]].T), z), J))
                if persp:
                    th = M.variable(f"theta{t}", I * J, D_.greaterThan(0.0))
                    ur = E.mul(Rj, u)
                    M.constraint(E.sub(ur, E.mul(d.eps, zf)), D_.greaterThan(0.0))
                    M.constraint(E.hstack(E.mul(0.5, ur), th, zf), D_.inRotatedQCone())
                    resp.append(E.mulElm(d.P[:, t].tolist(), E.sum(th.reshape(I, J), 1)))
                else:
                    th = M.variable(f"theta{t}", J, D_.greaterThan(0.0)); C = M.variable(f"C{t}", I, D_.greaterThan(0.0))
                    M.constraint(E.sub(u, E.mul(d.eps, wo)), D_.greaterThan(0.0))
                    M.constraint(E.hstack(E.mul(0.5, u), th, wo), D_.inRotatedQCone())
                    big = float((Rub / d.P[:, t]).max())
                    M.constraint(E.add(E.sub(E.mul(Ri, C), E.mul(Rj, th)), E.mul(big, E.sub(1.0, zf))), D_.greaterThan(0.0))
                    resp.append(E.mulElm(d.P[:, t].tolist(), C))
                    if opt.valid_ineq:                          # pooling: sum_i w_i p_i C_i >= sum_j n_j^2/(N u_j)
                        for ww in (d.xi, np.ones(I)):
                            n_ = ww * d.P[:, t]; ta = M.variable(J, D_.greaterThan(0.0))
                            M.constraint(E.hstack(E.mul(0.5, u), ta, E.reshape(E.mul(mf.Matrix.dense(n_[None]), z), J)), D_.inRotatedQCone())
                            M.constraint(E.sub(E.dot(n_.tolist(), C), E.mul(1 / n_.sum(), E.sum(ta))), D_.greaterThan(0.0))
        elif regime == "ISR":
            s = M.variable("s", J, D_.greaterThan(0.0))
            M.constraint(E.mul(d.c, E.sum(s)), D_.lessThan(d.Gamma))
            v = E.sub(s, E.reshape(E.mul(mf.Matrix.dense(d.load[None]), z), J))
            vr, sr = E.mul(Rj, v), E.mul(Rj, s)
            M.constraint(E.sub(vr, E.mul(d.eps, zf)), D_.greaterThan(0.0))
            w = d.P @ d.om
            if persp:
                ph = M.variable("phi", I * J, D_.greaterThan(0.0))
                M.constraint(E.hstack(E.mul(0.5, sr), ph, zf), D_.inRotatedQCone())
                resp.append(E.mulElm(w.tolist(), E.sum(ph.reshape(I, J), 1)))
            else:
                ph = M.variable("phi", J, D_.greaterThan(0.0)); C = M.variable("C", I, D_.greaterThan(0.0))
                M.constraint(E.hstack(E.mul(0.5, s), ph, wo), D_.inRotatedQCone())
                big = float((Rub / w).max())
                M.constraint(E.add(E.sub(E.mul(Ri, C), E.mul(Rj, ph)), E.mul(big, E.sub(1.0, zf))), D_.greaterThan(0.0))
                resp.append(E.mulElm(w.tolist(), C))
                if opt.valid_ineq:
                    for ww in (d.xi, np.ones(I)):
                        n_ = ww * w; ta = M.variable(J, D_.greaterThan(0.0))
                        M.constraint(E.hstack(E.mul(0.5, s), ta, E.reshape(E.mul(mf.Matrix.dense(n_[None]), z), J)), D_.inRotatedQCone())
                        M.constraint(E.sub(E.dot(n_.tolist(), C), E.mul(1 / n_.sum(), E.sum(ta))), D_.greaterThan(0.0))
            # waiting time: W_j >= sum_i load2_i t_ij,  t_ij s_j (s_j-alpha_j) >= z_ij^3
            tt = M.variable("t", I * J, D_.greaterThan(0.0)); W = M.variable("W", J, D_.greaterThan(0.0))
            Wz = M.variable("Wz", I, D_.greaterThan(0.0))       # waiting time of i
            if persp:
                M.constraint(E.hstack([tt, sr, vr, zf]), D_.inPGeoMeanCone())
            else:                                               # one cone by server: ta_j s_j (s_j-alpha_j) >= 1
                t1 = M.variable(J, D_.greaterThan(0.0))
                M.constraint(E.hstack([t1, s, v, wo]), D_.inPGeoMeanCone())
                M.constraint(E.add(E.sub(tt, E.mul(Rj, t1)), E.mul(Wub / float(d.load2.min()), E.sub(1.0, zf))), D_.greaterThan(0.0))
            M.constraint(E.sub(W, E.reshape(E.mul(mf.Matrix.dense(d.load2[None]), tt.reshape(I, J)), J)), D_.greaterThan(0.0))
            M.constraint(E.add(E.sub(E.mul(Ri, Wz), E.mul(Rj, W)), E.mul(Wub, E.sub(1.0, zf))), D_.greaterThan(0.0))
            resp.append(Wz)
            if opt.valid_ineq:
                # own contribution of i to its waiting time
                M.constraint(E.sub(Wz, E.mulElm(d.load2.tolist(), E.sum(tt.reshape(I, J), 1))), D_.greaterThan(0.0))
                # pooling: sum_i w_i W_{j(i)} >= sum_j q_j^3/(Q s_j(s_j-alpha_j)), q_j = sum_i sqrt(w_i load2_i) z_ij
                for ww in (d.xi, np.ones(I)):
                    q = np.sqrt(ww * d.load2); ta = M.variable(J, D_.greaterThan(0.0))
                    M.constraint(E.hstack([ta, s, v, E.reshape(E.mul(mf.Matrix.dense(q[None]), z), J)]), D_.inPGeoMeanCone())
                    M.constraint(E.sub(E.dot(ww.tolist(), Wz), E.mul(1 / q.sum(), E.sum(ta))), D_.greaterThan(0.0))
        elif regime != "UNC":
            raise ValueError(regime)
        M.constraint(E.sub(r, E.add(resp)), D_.greaterThan(0.0))

        # ---------------------------------------------------- symmetry
        order = farthest_first(d)
        if opt.symmetry == "x":
            for j in range(J - 1):
                M.constraint(E.sub(x.index(j + 1, 0), x.index(j, 0)), D_.greaterThan(0.0))
        elif opt.symmetry == "assign":                          # servers in order of appearance
            for l, i in enumerate(order):
                for j in range(1, J):
                    if j > l:
                        M.constraint(z.index(i, j), D_.equalsTo(0.0))
                    else:
                        M.constraint(E.sub(E.sum(z.pick([[o, j - 1] for o in order[:l]])), z.index(i, j)), D_.greaterThan(0.0))
        # ---------------------------------------------------- valid inequalities
        if opt.valid_ineq:
            # D(a_i,x_j) + D(x_j,b_k) >= D(a_i,b_k)
            M.constraint(E.add(Da, V), D_.greaterThan(d.dab.min(1)))
            # two demand points sharing a server
            pairs = [(i, q) for n_, i in enumerate(order) for q in order[n_ + 1:]]
            if len(pairs) * J > 4000:                           # those with a point in the first positions
                pairs = pairs[:4000 // J]
            P1, P2 = np.array(pairs).T; dist = d.daa[P1, P2]
            for j in range(J):
                zj = z.slice([0, j], [I, j + 1]).reshape(I)
                ex = E.add(E.mul(sel(P1, I), Da), E.mul(sel(P2, I), Da))
                zz = E.sub(E.add(E.mul(sel(P1, I), zj), E.mul(sel(P2, I), zj)), 1.0)
                M.constraint(E.sub(ex, E.mulElm(dist.tolist(), zz)), D_.greaterThan(0.0))
        _add_objective(M, d, obj, r)
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)

        ncuts, root = 0, math.nan
        if opt.valid_ineq or relax_only:
            for rd in range(opt.cut_rounds if opt.valid_ineq and I > J else 1):
                M.setSolverParam("optimizerMaxTime", max(1.0, min(120.0, time_limit)))
                M.solve()
                try:
                    val, Dval = M.primalObjValue(), np.array(Da.level())
                except mf.SolutionError:                        # numerical problems: keep the cuts found so far
                    break
                if rd and val - root < 1e-3 * abs(root):
                    root = val; break
                root = val
                if not opt.valid_ineq or time.perf_counter() - t0 > 0.1 * time_limit:
                    break
                cuts = separate_tuples(d, Dval)
                if opt.cluster_size > 1:
                    cuts += separate_clusters(d, Dval, cuts, J + opt.cluster_size)
                if not cuts:
                    break
                rows = [q for q, (S_, _) in enumerate(cuts) for _ in S_]; cols = [int(i) for S_, _ in cuts for i in S_]
                M.constraint(E.mul(mf.Matrix.sparse(len(cuts), I, rows, cols, [1.0] * len(rows)), Da), D_.greaterThan(np.array([c for _, c in cuts])))
                ncuts += len(cuts)
        if relax_only:
            return dict(root=root, ncuts=ncuts, heur_obj=heur["obj"])

        z.makeInteger(); y.makeInteger()
        if opt.warm_start:
            g = heur["assign"]; lab = {}
            for i in order:                                     # labels consistent with the symmetry
                lab.setdefault(int(g[i]), len(lab))
            if opt.symmetry == "x":
                used = sorted(lab, key=lambda q: heur["x"][q, 0]); lab = {q: n_ for n_, q in enumerate(used)}
            Z = np.zeros((I, J)); Z[np.arange(I), [lab[int(q)] for q in g]] = 1
            Y = np.zeros((J, K)); Y[:, 0] = 1
            for q, j in lab.items():
                Y[j] = 0; Y[j, heur["origin"][q]] = 1
            z.setLevel(Z.ravel().tolist()); y.setLevel(Y.ravel().tolist())
            M.setSolverParam("mioConstructSol", "on")           # needed for MOSEK to use it
        pre = time.perf_counter() - t0
        M.setSolverParam("optimizerMaxTime", max(1.0, time_limit - pre))
        M.setSolverParam("mioTolRelGap", 1e-4)
        t1 = time.perf_counter(); M.solve(); tmip = time.perf_counter() - t1
        task = M.getTask()
        info = dict(status=str(M.getProblemStatus()), bound=M.getSolverDoubleInfo("mioObjBound"),
                    nodes=M.getSolverIntInfo("mioNumSolvedNodes"), mip_time=tmip, pre_time=pre, root=root, ncuts=ncuts,
                    n_var=task.getnumvar(), n_int=task.getnumintvar(), n_con=task.getnumcon(), n_cones=task.getnumacc())
        try:
            Zv = np.array(z.level()).reshape(I, J); Yv = np.array(y.level()).reshape(J, K)
            mip_obj = M.primalObjValue()
            sol = solve_fixed(d, regime, obj, Zv.argmax(1), Yv.argmax(1))   # polished solution
            info["mip_obj"] = mip_obj
        except mf.SolutionError:
            sol, info["mip_obj"] = None, math.nan
    finally:
        M.dispose()
    if opt.warm_start and (sol is None or heur["obj"] < sol["obj"]):
        sol = {k: heur[k] for k in ("obj", "assign", "origin", "x", "s", "r")}
    out = dict(sol or dict(obj=math.nan)); out.pop("ipm", None); out.update(info)
    out["time"] = pre + tmip
    out["gap"] = max(0.0, (out["obj"] - out["bound"]) / abs(out["obj"])) if sol else math.nan
    return out


# ============================================================
# ENUMERATION (only for validation)
# ============================================================
def brute_force(d: Instance, regime, obj):
    best = None
    for g in itertools.product(range(d.J), repeat=d.I):
        if any(q > max(g[:n], default=-1) + 1 for n, q in enumerate(g)):
            continue                                            # symmetric assignment
        for o in itertools.product(range(d.K), repeat=max(g) + 1):
            s = solve_fixed(d, regime, obj, np.array(g), np.array(list(o) + [0] * (d.J - len(o))))
            if best is None or s["obj"] < best["obj"]:
                best = s
    return best


# ============================================================
# INSTANCES (the same samples as in the previous version)
# ============================================================
EARTH_RADIUS = 6371.0          # km
KAPPA1 = 0.01                  # ms per km: round trip at 2/3 of the speed of light, with a routing stretch of 1.5


def earth_coordinates(lat, lon):
    """Earth-centered coordinates (km) of points given in degrees: the Euclidean distance between them
    is the length of the chord, which is smaller than the great-circle distance by less than 1% up to
    1500 km, and does not distort longitudes or depend on the meridian +-180."""
    f, l = np.radians(lat), np.radians(lon)
    return EARTH_RADIUS * np.column_stack([np.cos(f) * np.cos(l), np.cos(f) * np.sin(l), np.sin(f)])


TAU = 0.1                      # ms, load level of the experiments (see caida_instance)


def caida_instance(I, J, K, kappa2, beta, seed, tau=TAU, prefix="caida_cdn_small", hit="degree", **kw):
    """Instance with distances in km and times in ms.
    kappa2: delay per km between edge and origin servers, relative to kappa1 = KAPPA1 ms/km.
    tau: load level, the mean service time (ms) of a hit if all the demand were served by a single edge
         server with the minimum budget; the request rates are scaled so that the work arriving per ms is
         omega^H / tau (the relative rates of the demand points are those of the data). The waiting times
         scale with tau / (beta - 1), so the two values of beta give two levels of congestion.
    hit="degree": hit probabilities of the CAIDA instances; "uniform": p_i ~ U(0.55,0.95)."""
    import pandas as pd
    from cdn_paths import INSTANCES_DIR
    dem = pd.read_csv(INSTANCES_DIR / f"{prefix}_demand.csv")
    dem = dem[dem.lat.abs() <= 90].sample(n=I, random_state=seed)          # one point of the data has lat = 93
    ori = pd.read_csv(INSTANCES_DIR / f"{prefix}_origins.csv").sample(n=K, random_state=seed)
    p = dem["p_hit"].to_numpy(float)
    if hit == "uniform":
        p = np.random.default_rng(1000 + seed).uniform(0.55, 0.95, I)
    om = np.asarray(kw.get("omega", Instance.omega), float)
    xi = dem["xi"].to_numpy(float)
    xi = xi * (om[0] / tau) / (xi * (p * om[0] + (1 - p) * om[1])).sum()
    return Instance(earth_coordinates(dem.lat, dem.lon), earth_coordinates(ori.lat, ori.lon), xi, p, J,
                    kappa1=KAPPA1, kappa2=kappa2 * KAPPA1, beta=beta, **kw)
