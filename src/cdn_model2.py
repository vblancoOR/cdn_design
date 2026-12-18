from cdn_class import *
import matplotlib.pyplot as plt
import numpy as np

def _sum_list(exprs):
    if not exprs:
        return mf.Expr.constTerm(0.0)
    if len(exprs) == 1:
        return exprs[0]
    return mf.Expr.add(exprs)


def _safe_double(M, name):
    try:
        return float(M.getSolverDoubleInfo(name))
    except Exception:
        return None


def _safe_int(M, name):
    try:
        return int(M.getSolverIntInfo(name))
    except Exception:
        return None


def _safe_lint(M, name):
    try:
        return int(M.getSolverLIntInfo(name))
    except Exception:
        return None


def extract_mosek_performance(M: mf.Model) -> SolverPerformance:
    perf = SolverPerformance()

    try:
        perf.problem_status = str(M.getProblemStatus())
    except Exception:
        pass

    try:
        perf.primal_solution_status = str(M.getPrimalSolutionStatus())
    except Exception:
        pass

    try:
        perf.dual_solution_status = str(M.getDualSolutionStatus())
    except Exception:
        pass

    try:
        perf.primal_obj_value = float(M.primalObjValue())
    except Exception:
        pass

    try:
        perf.dual_obj_value = float(M.dualObjValue())
    except Exception:
        pass

    double_items = [
        "optimizerTime",
        "presolveTime",
        "intpntTime",
        "simTime",
        "mioTime",
        "mioRootTime",
        "mioRootOptimizerTime",
        "mioRootPresolveTime",
        "mioObjBound",
        "mioObjInt",
        "mioObjRelGap",
        "mioObjAbsGap",
    ]
    int_items = [
        "optimizeResponse",
        "intpntIter",
        "simPrimalIter",
        "simDualIter",
        "mioNumBranches",
        "mioNumRelax",
        "mioNumIntSolutions",
    ]

    perf.double_info = {name: _safe_double(M, name) for name in double_items}
    perf.int_info = {name: _safe_int(M, name) for name in int_items}
    perf.lint_info = {}

    return perf


def extract_solution(data: CDNInputData, V: dict[str, Any]) -> CDNSolution:
    z = np.array(V["z"].level(), dtype=float).reshape(data.I, data.J)
    y = np.array(V["y"].level(), dtype=float).reshape(data.J, data.K)
    x = np.array(V["x"].level(), dtype=float).reshape(data.J, data.m)
    d_a = np.array(V["d_a"].level(), dtype=float).reshape(data.I, data.J)
    d_b = np.array(V["d_b"].level(), dtype=float).reshape(data.J, data.K)
    mu = np.array(V["mu"].level(), dtype=float).reshape(data.J, 2)
    rho = np.array(V["rho"].level(), dtype=float).reshape(data.J)
    r = np.array(V["r"].level(), dtype=float).reshape(data.I)

    tau = np.array(V["tau"].level(), dtype=float).reshape(data.J, 2) if "tau" in V else None
    theta = np.array(V["theta"].level(), dtype=float).reshape(data.J, 2) if "theta" in V else None
    chi = np.array(V["chi"].level(), dtype=float).reshape(data.I, data.J, 2) if "chi" in V else None

    muH = mu[:, 0].copy()
    muM = mu[:, 1].copy()

    LambdaH = (data.xi * data.p_i) @ z
    LambdaM = (data.xi * (1.0 - data.p_i)) @ z
    Lambda = data.xi @ z

    z_assign = np.argmax(z, axis=1)
    y_assign = np.argmax(y, axis=1)

    cost = float(np.sum(data.cH * muH + data.cM * muM))

    return CDNSolution(
        z=z,
        y=y,
        x=x,
        d_a=d_a,
        d_b=d_b,
        mu=mu,
        rho=rho,
        tau=tau,
        theta=theta,
        chi=chi,
        r=r,
        muH=muH,
        muM=muM,
        LambdaH=LambdaH,
        LambdaM=LambdaM,
        Lambda=Lambda,
        z_assign=z_assign,
        y_assign=y_assign,
        cost=cost,
    )


# ============================================================
# SOLVER
# ============================================================

def build_and_solve(
    data: CDNInputData,
    *,
    solve: bool = True,
    log: bool = True,
    write_task: str | None = None,
    extract_sol: bool = True,
    objf: str = "sum",
    objective_params: dict | None = None,
    service_regime: str = "DSR",
) -> CDNSolveResult:

    service_regime = service_regime.upper().strip()

    I, J, K, m = data.I, data.J, data.K, data.m
    a, b, xi, p_i = data.a, data.b, data.xi, data.p_i
    eps, eps_tau = data.eps, data.eps_tau
    Delta, Gamma = data.Delta, data.Gamma
    kappa1, kappa2, T = data.kappa1, data.kappa2, data.T
    cH, cM = data.cH, data.cM
    
    p_mode = {
        0: np.asarray(p_i, dtype=float),          # H
        1: 1.0 - np.asarray(p_i, dtype=float),    # M
    }
    c_mode = {0: float(cH), 1: float(cM)}
    print("Model built", Gamma, cH, cM)
    MU_UB = float(Gamma / min(cH, cM))
    print("MU_UB: ", MU_UB)
    
    THETA_UB = float(T)
    DB_LB = float(max(eps_tau, 1e-6))
    print("DB_LB: ", DB_LB)
    M = mf.Model("CDN_design")
    M.setLogHandler(sys.stdout if log else None)

    one = mf.Expr.constTerm(1.0)
    
    # ============================================================
    # Variables
    # ============================================================
    z = M.variable("z", [I, J], mf.Domain.binary())
    y = M.variable("y", [J, K], mf.Domain.binary())

    x = M.variable("x", [J, m], mf.Domain.unbounded())

    d_a = M.variable("d_a", [I, J], mf.Domain.greaterThan(0.0))
    d_b = M.variable("d_b", [J, K], mf.Domain.greaterThan(0.0))
    D_b_sel = M.variable("D_b_sel", [J], mf.Domain.greaterThan(0.0))

    mu = M.variable("mu", [J, 2], mf.Domain.greaterThan(0.0))
    r = M.variable("r", [I], mf.Domain.greaterThan(0.0))

    # Common lifted variables
    w = M.variable("w", [I, J, 2], mf.Domain.greaterThan(0.0))

    theta = M.variable("theta", [J, 2], mf.Domain.inRange(0.0, THETA_UB))
    varphi = M.variable("varphi", [J, 2], mf.Domain.greaterThan(eps_tau))
    chi = M.variable("chi", [I, J, 2], mf.Domain.greaterThan(0.0))

    theta_b = M.variable("theta_b", [J], mf.Domain.inRange(0.0, THETA_UB))
    eta_b = M.variable("eta_b", [I, J], mf.Domain.greaterThan(0.0))
    rho = M.variable("rho", [J], mf.Domain.greaterThan(0.0))
    
    if service_regime == "DSR":
        h = M.variable("h", [I, I, J], mf.Domain.binary())
    else:  # ISR
        phi = M.variable("phi", [J, 2], mf.Domain.inRange(0.0, THETA_UB))
        psi = M.variable("psi", [I, J, 2], mf.Domain.greaterThan(0.0))
        varrho = M.variable("varrho", [J, 2], mf.Domain.greaterThan(0.0))
        tau2 = M.variable("tau2", [I, J, 2], mf.Domain.greaterThan(0.0))

    params = objective_params or {}
    
    # ============================================================
    # Assignment constraints
    # ============================================================
    M.constraint("assign_demand", mf.Expr.sum(z, 1), mf.Domain.equalsTo(1.0))
    M.constraint("assign_origin", mf.Expr.sum(y, 1), mf.Domain.equalsTo(1.0))

    # ============================================================
    # Distance constraints
    # ============================================================
    for i in range(I):
        for j in range(J):
            Z = d_a.index(i, j)
            X = mf.Expr.vstack(*[
                mf.Expr.sub(float(a[i, k]), x.index(j, k)) for k in range(m)
            ])
            M.constraint(
                f"dist_a_{i}_{j}",
                mf.Expr.vstack(Z, X),
                mf.Domain.inQCone()
            )
    
        # ============================================================
    # Edge-origin distances (exact activated Euclidean distances)
    # ============================================================

    for j in range(J):
        for k in range(K):
            # (d_b[j,k] + Delta*(1-y[j,k]), b_k - x_j) in QCone
            Z = mf.Expr.add(
                d_b.index(j, k),
                mf.Expr.mul(float(Delta), mf.Expr.sub(one, y.index(j, k)))
            )
            X = mf.Expr.vstack(*[
                mf.Expr.sub(float(b[k, kk]), x.index(j, kk)) for kk in range(m)
            ])
            M.constraint(
                f"dist_b_{j}_{k}",
                mf.Expr.vstack(Z, X),
                mf.Domain.inQCone()
            )

            # d_b[j,k] <= Delta * y[j,k]
            M.constraint(
                f"dist_b_act_{j}_{k}",
                mf.Expr.sub(d_b.index(j, k), mf.Expr.mul(float(Delta), y.index(j, k))),
                mf.Domain.lessThan(0.0),
            )

        # D_b_sel[j] = sum_k d_b[j,k]
        M.constraint(
            f"Db_sel_eq_{j}",
            mf.Expr.sub(
                D_b_sel.index(j),
                mf.Expr.sum(d_b.slice([j, 0], [j + 1, K]))
            ),
            mf.Domain.equalsTo(0.0),
        )
    
    # ============================================================
    # Budget
    # ============================================================
    budget_expr = mf.Expr.add([
        mf.Expr.add(
            mf.Expr.mul(float(cH), mu.index(j, 0)),
            mf.Expr.mul(float(cM), mu.index(j, 1)),
        )
        for j in range(J)
    ])
    M.constraint("budget", budget_expr, mf.Domain.lessThan(float(Gamma)))
    
    # ============================================================
    # Common McCormick for w[i,j,mode] = mu[j,mode] * z[i,j]
    # ============================================================
    for i in range(I):
        for j in range(J):
            for mode in range(2):
                M.constraint(
                    f"w1_{i}_{j}_{mode}",
                    mf.Expr.sub(w.index(i, j, mode), mu.index(j, mode)),
                    mf.Domain.lessThan(0.0),
                )
                M.constraint(
                    f"w2_{i}_{j}_{mode}",
                    mf.Expr.sub(w.index(i, j, mode), mf.Expr.mul(MU_UB, z.index(i, j))),
                    mf.Domain.lessThan(0.0),
                )
                M.constraint(
                    f"w3_{i}_{j}_{mode}",
                    mf.Expr.sub(
                        w.index(i, j, mode),
                        mf.Expr.sub(mu.index(j, mode), mf.Expr.mul(MU_UB, mf.Expr.sub(one, z.index(i, j))))
                    ),
                    mf.Domain.greaterThan(0.0),
                )
    
    # ============================================================
    # Common edge-origin Theta(A1(z)/D_b, z)
    # rho[j] >= Theta_{pM}( A1(z_.j)/D_b_sel[j], z_.j )
    # ============================================================
    for j in range(J):
        M.constraint(
            f"rho_epi_{j}",
            mf.Expr.sub(
                rho.index(j),
                _sum_list([mf.Expr.mul(float(xi[i] * p_mode[1][i]), eta_b.index(i, j)) for i in range(I)])
            ),
            mf.Domain.greaterThan(0.0),
        )

        M.constraint(
            f"rho_den_{j}",
            mf.Expr.sub(
                _sum_list([mf.Expr.mul(float(xi[i]), eta_b.index(i, j)) for i in range(I)]),
                D_b_sel.index(j)
            ),
            mf.Domain.greaterThan(0.0),
        )

        for i in range(I):
            M.constraint(
                f"eta_b1_{i}_{j}",
                mf.Expr.sub(eta_b.index(i, j), mf.Expr.mul(THETA_UB, z.index(i, j))),
                mf.Domain.lessThan(0.0),
            )
            M.constraint(
                f"eta_b2_{i}_{j}",
                mf.Expr.sub(eta_b.index(i, j), theta_b.index(j)),
                mf.Domain.lessThan(0.0),
            )
            M.constraint(
                f"eta_b3_{i}_{j}",
                mf.Expr.sub(
                    eta_b.index(i, j),
                    mf.Expr.sub(theta_b.index(j), mf.Expr.mul(THETA_UB, mf.Expr.sub(one, z.index(i, j))))
                ),
                mf.Domain.greaterThan(0.0),
            )
    
    # ============================================================
    # Ordering constraints on x-coordinate: x[j,0] <= x[j+1,0]
    # ============================================================
    for j in range(J - 1):
        M.constraint(
            f"x_order_{j}",
            mf.Expr.sub(x.index(j, 0), x.index(j + 1, 0)),
            mf.Domain.lessThan(0.0),
        )
    
    # ============================================================
    # DSR
    # ============================================================
    if service_regime == "DSR":

        # Stability
        for j in range(J):
            for mode in range(2):
                arr = _sum_list([
                    mf.Expr.mul(float(xi[i] * p_mode[mode][i]), z.index(i, j))
                    for i in range(I)
                ])
                M.constraint(
                    f"stab_{j}_{mode}",
                    mf.Expr.sub(mu.index(j, mode), arr),
                    mf.Domain.greaterThan(float(eps))
                )

        # h = z*z
        for i in range(I):
            for ii in range(I):
                for j in range(J):
                    M.constraint(
                        f"h1_{i}_{ii}_{j}",
                        mf.Expr.sub(mf.Expr.sub(h.index(i, ii, j), z.index(i, j)), z.index(ii, j)),
                        mf.Domain.greaterThan(-1.0),
                    )
                    M.constraint(
                        f"h2_{i}_{ii}_{j}",
                        mf.Expr.sub(h.index(i, ii, j), z.index(i, j)),
                        mf.Domain.lessThan(0.0),
                    )
                    M.constraint(
                        f"h3_{i}_{ii}_{j}",
                        mf.Expr.sub(h.index(i, ii, j), z.index(ii, j)),
                        mf.Domain.lessThan(0.0),
                    )

        # varphi and theta
        for j in range(J):
            for mode in range(2):
                term1 = _sum_list([
                    mf.Expr.mul(float(xi[i]), w.index(i, j, mode)) for i in range(I)
                ])
                term2 = _sum_list([
                    mf.Expr.mul(float(p_mode[mode][i] * xi[i] * xi[ii]), h.index(i, ii, j))
                    for i in range(I) for ii in range(I)
                ])
                M.constraint(
                    f"varphi_{j}_{mode}",
                    mf.Expr.sub(varphi.index(j, mode), mf.Expr.sub(term1, term2)),
                    mf.Domain.lessThan(0.0),
                )
                M.constraint(
                    f"theta_cone_{j}_{mode}",
                    mf.Expr.vstack(theta.index(j, mode), varphi.index(j, mode), np.sqrt(2.0)),
                    mf.Domain.inRotatedQCone()
                )
        

        # chi lower envelope
        for i in range(I):
            for j in range(J):
                for mode in range(2):
                    M.constraint(
                        f"chi_lb_{i}_{j}_{mode}",
                        mf.Expr.sub(
                            chi.index(i, j, mode),
                            mf.Expr.sub(theta.index(j, mode), mf.Expr.mul(THETA_UB, mf.Expr.sub(one, z.index(i, j))))
                        ),
                        mf.Domain.greaterThan(0.0),
                    )

        # response constraints
        theta_sum = {}
        for j in range(J):
            theta_sum[j] = _sum_list([
                _sum_list([
                    mf.Expr.mul(float(xi[i] * p_mode[mode][i]), chi.index(i, j, mode))
                    for i in range(I)
                ])
                for mode in range(2)
            ])

        for i in range(I):
            for j in range(J):
                rhs = mf.Expr.add([
                    mf.Expr.mul(float(kappa1), d_a.index(i, j)),
                    theta_sum[j],
                    mf.Expr.mul(float(kappa2), rho.index(j)),
                    mf.Expr.mul(float(-T), mf.Expr.sub(one, z.index(i, j))),
                ])
                M.constraint(
                    f"resp_DSR_{i}_{j}",
                    mf.Expr.sub(r.index(i), rhs),
                    mf.Domain.greaterThan(0.0),
                )
        

    # ============================================================
    # ISR
    # ============================================================
    elif service_regime == "ISR":
        # varphi <= sum xi w
        for j in range(J):
            for mode in range(2):
                term = _sum_list([
                    mf.Expr.mul(float(xi[i]), w.index(i, j, mode))
                    for i in range(I)
                ])
                M.constraint(
                    f"varphiISR_{j}_{mode}",
                    mf.Expr.sub(varphi.index(j, mode), term),
                    mf.Domain.lessThan(0.0),
                )
                M.constraint(
                    f"thetaISR_cone_{j}_{mode}",
                    mf.Expr.vstack(theta.index(j, mode), varphi.index(j, mode), np.sqrt(2.0)),
                    mf.Domain.inRotatedQCone()
                )

        # chi lower envelope
        for i in range(I):
            for j in range(J):
                for mode in range(2):
                    M.constraint(
                        f"chiISR_lb_{i}_{j}_{mode}",
                        mf.Expr.sub(
                            chi.index(i, j, mode),
                            mf.Expr.sub(theta.index(j, mode), mf.Expr.mul(THETA_UB, mf.Expr.sub(one, z.index(i, j))))
                        ),
                        mf.Domain.greaterThan(0.0),
                    )

        # phi cone: phi * mu >= 1
        for j in range(J):
            for mode in range(2):
                M.constraint(
                    f"phi_cone_{j}_{mode}",
                    mf.Expr.vstack(phi.index(j, mode), mu.index(j, mode), np.sqrt(2.0)),
                    mf.Domain.inRotatedQCone()
                )

        # psi lower envelope
        for i in range(I):
            for j in range(J):
                for mode in range(2):
                    M.constraint(
                        f"psi_lb_{i}_{j}_{mode}",
                        mf.Expr.sub(
                            psi.index(i, j, mode),
                            mf.Expr.sub(phi.index(j, mode), mf.Expr.mul(THETA_UB, mf.Expr.sub(one, z.index(i, j))))
                        ),
                        mf.Domain.greaterThan(0.0),
                    )

        # shared load <= 1-eps
        load_expr = {}
        for j in range(J):
            load_expr[j] = _sum_list([
                _sum_list([
                    mf.Expr.mul(float(xi[i] * p_mode[mode][i]), psi.index(i, j, mode))
                    for i in range(I)
                ])
                for mode in range(2)
            ])
            M.constraint(
                f"loadISR_{j}",
                load_expr[j],
                mf.Domain.lessThan(1.0 - float(eps))
            )

        # varrho >= phi^2 / (1 - sum xi p psi)
        for j in range(J):
            slack_expr = mf.Expr.sub(one, load_expr[j])
            for mode in range(2):
                M.constraint(
                    f"varrho_cone_{j}_{mode}",
                    mf.Expr.vstack(
                        varrho.index(j, mode),
                        slack_expr,
                        mf.Expr.mul(np.sqrt(2.0), phi.index(j, mode))
                    ),
                    mf.Domain.inRotatedQCone()
                )

        # tau lower envelope
        for i in range(I):
            for j in range(J):
                for mode in range(2):
                    M.constraint(
                        f"tau_lb_{i}_{j}_{mode}",
                        mf.Expr.sub(
                            tau2.index(i, j, mode),
                            mf.Expr.sub(varrho.index(j, mode), mf.Expr.mul(THETA_UB, mf.Expr.sub(one, z.index(i, j))))
                        ),
                        mf.Domain.greaterThan(0.0),
                    )

        # response constraints
        theta_tau_sum = {}
        for j in range(J):
            theta_tau_sum[j] = _sum_list([
                _sum_list([
                    mf.Expr.mul(
                        float(xi[i] * p_mode[mode][i]),
                        mf.Expr.add(chi.index(i, j, mode), tau2.index(i, j, mode))
                    )
                    for i in range(I)
                ])
                for mode in range(2)
            ])

        for i in range(I):
            for j in range(J):
                rhs = mf.Expr.add([
                    mf.Expr.mul(float(kappa1), d_a.index(i, j)),
                    theta_tau_sum[j],
                    mf.Expr.mul(float(kappa2), rho.index(j)),
                    mf.Expr.mul(float(-T), mf.Expr.sub(one, z.index(i, j))),
                ])
                M.constraint(
                    f"resp_ISR_{i}_{j}",
                    mf.Expr.sub(r.index(i), rhs),
                    mf.Domain.greaterThan(0.0),
                )
    elif service_regime == "UNC":

        for i in range(I):
            for j in range(J):
                rhs = mf.Expr.add([
                    mf.Expr.mul(float(kappa1), d_a.index(i, j)),
                    mf.Expr.mul(float(kappa2), rho.index(j)),
                    mf.Expr.mul(float(-T), mf.Expr.sub(one, z.index(i, j))),
                ])
                M.constraint(
                    f"resp_ISR_{i}_{j}",
                    mf.Expr.sub(r.index(i), rhs),
                    mf.Domain.greaterThan(0.0),
                )
    else:
        raise ValueError(f"Unknown service_regime={service_regime}")


    
    # ============================================================
    # Objectives
    # ============================================================
    if objf == "sum":
        M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.sum(r))
    elif objf == "max":
        R = M.variable("R", 1, mf.Domain.unbounded())
        for i in range(I):
            M.constraint(f"max_resp[{i}]", mf.Expr.sub(R, r.index(i)), mf.Domain.greaterThan(0.0))
        M.objective("obj", mf.ObjectiveSense.Minimize, R)
    elif objf == "weighted_sum":
        ww = np.asarray(params["weights"], dtype=float)
        assert len(ww) == I
        M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.dot(ww, r))
    elif objf == "threshold_penalty":
        omega = params.get("weights", 1) * np.ones(I)
        thr = params["tau"] * np.ones(I)
        s = M.variable("thr_slack", I, mf.Domain.greaterThan(0.0))
        M.constraint("thr_pen1", mf.Expr.sub(s, r), mf.Domain.greaterThan(-thr))
        M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.dot(omega, s))
    elif objf == "cvar":
        alpha = float(params["alpha"])
        eeta = M.variable("eta_obj", 1, mf.Domain.unbounded())
        tt = M.variable("t_obj", I, mf.Domain.greaterThan(0.0))
        for i in range(I):
            M.constraint(
                f"cvar_epi_{i}",
                mf.Expr.sub(tt.index(i), mf.Expr.sub(r.index(i), eeta.index(0))),
                mf.Domain.greaterThan(0.0)
            )
        coef = 1.0 / ((1.0 - alpha) * I)
        M.objective(
            "obj",
            mf.ObjectiveSense.Minimize,
            mf.Expr.add(eeta.index(0), mf.Expr.mul(coef, mf.Expr.sum(tt)))
        )
    elif objf == "top_q":
        q = int(params["q"])
        eeta = M.variable("topq_eta", 1, mf.Domain.unbounded())
        uu = M.variable("topq_u", I, mf.Domain.greaterThan(0.0))
        for i in range(I):
            M.constraint(
                f"topq_epi_{i}",
                mf.Expr.sub(uu.index(i), mf.Expr.sub(r.index(i), eeta.index(0))),
                mf.Domain.greaterThan(0.0)
            )
        M.objective(
            "obj",
            mf.ObjectiveSense.Minimize,
            mf.Expr.add(mf.Expr.mul(float(q), eeta.index(0)), mf.Expr.sum(uu))
        )
    elif objf == "squared_sum":
        uu = M.variable("u_sq", I, mf.Domain.greaterThan(0.0))
        for i in range(I):
            M.constraint(
                f"sq_epi_{i}",
                mf.Expr.vstack(uu.index(i), 0.5, r.index(i)),
                mf.Domain.inRotatedQCone()
            )
        M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.sum(uu))
    elif objf == "lp":
        p = float(params["p"])
        if abs(p - 1.0) <= 1e-9:
            M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.sum(r))
        elif np.isinf(p):
            R = M.variable("R_lpinf", 1, mf.Domain.unbounded())
            M.constraint("max_resp_lpinf", mf.Expr.sub(R, r), mf.Domain.greaterThan(0.0))
            M.objective("obj", mf.ObjectiveSense.Minimize, R)
        else:
            raise NotImplementedError("Only p=1 and p=inf are currently implemented.")
    elif objf == "exp_sum":
        beta = float(params["beta"])
        uu = M.variable("u_exp", I, mf.Domain.greaterThan(0.0))
        for i in range(I):
            M.constraint(
                f"exp_epi_{i}",
                mf.Expr.vstack(uu.index(i), 1.0, mf.Expr.mul(beta, r.index(i))),
                mf.Domain.inPExpCone()
            )
        M.objective("obj", mf.ObjectiveSense.Minimize, mf.Expr.sum(uu))
    else:
        raise ValueError(f"Unknown objf={objf}")
    
    progress_log: list[dict[str, Any]] = []

    def user_callback(caller, douinf, intinf, lintinf):
        snap = {
            "caller": str(caller),
            "optimizer_time": None,
            "intpnt_iter": None,
            "mio_num_relax": None,
            "mio_num_branches": None,
            "mio_obj_bound": None,
            "mio_obj_int": None,
        }
        try:
            snap["optimizer_time"] = douinf[mosek.dinfitem.optimizer_time]
        except Exception:
            pass
        try:
            snap["intpnt_iter"] = intinf[mosek.iinfitem.intpnt_iter]
        except Exception:
            pass
        try:
            snap["mio_num_relax"] = intinf[mosek.iinfitem.mio_num_relax]
        except Exception:
            pass
        try:
            snap["mio_num_branches"] = intinf[mosek.iinfitem.mio_num_branches]
        except Exception:
            pass
        try:
            snap["mio_obj_bound"] = douinf[mosek.dinfitem.mio_obj_bound]
        except Exception:
            pass
        try:
            snap["mio_obj_int"] = douinf[mosek.dinfitem.mio_obj_int]
        except Exception:
            pass
        progress_log.append(snap)
        return 0

    M.setDataCallbackHandler(user_callback)
    
    perf = None
    sol = None

    if solve:
        t0 = time.perf_counter()
        M.setSolverParam("optimizerMaxTime", 7200.0)
        M.solve()
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
        wallclock = time.perf_counter() - t0

        perf = extract_mosek_performance(M)
        perf.wallclock_python = wallclock

        if extract_sol:
            sol_vars = {
                "z": z, "y": y, "x": x, "d_a": d_a, "d_b": d_b, "D_b_sel": D_b_sel,
                "mu": mu, "rho": rho, "r": r
            }
            sol = extract_solution(data, sol_vars)

    V = {
        "z": z, "y": y, "x": x, "d_a": d_a, "d_b": d_b, "D_b_sel": D_b_sel,
        "mu": mu, "w": w, "theta": theta, "varphi": varphi, "chi": chi,
        "theta_b": theta_b, "eta_b": eta_b, "rho": rho, "r": r
    }

    

    if service_regime == "DSR":
        V["h"] = h
    else:
        V["phi"] = phi
        V["psi"] = psi
        V["varrho"] = varrho
        V["tau2"] = tau2
    
    
    # print("Performance summary:")
    # print("Data: ", data)
    # print("Objective:", objf)
    # print("Performance:", perf)
    # print("Sol: ", sol)
    # print("objective_params: ", objective_params)
    # print("Progress log (last 5 entries):")
    # for entry in progress_log[-5:]:
    #     print(entry)
    # print("M: ", M)

    res = CDNSolveResult(
        data=data,
        model=M,
        vars=V,
        performance=perf,
        progress_log=progress_log,
        solution=sol,
        objf=objf,
        objective_params=objective_params
    )


    return res

import numpy as np


def evaluate_response_times(xi, p, z, y, mu, d_a, d_b, kappa1, kappa2, eps=1e-12):
    """
    Evaluate
        r_i = kappa1 d_ij
              + Theta(mu_j^H, z_.j; p)
              + Theta(mu_j^M, z_.j; 1-p)
              + kappa2 Xi(d_j., z_.j; 1-p)

    Parameters
    ----------
    xi : array-like, shape (I,)
    p : array-like, shape (I,)
    z : array-like, shape (I, J)
    y : array-like, shape (J, K)
    mu : array-like, shape (J, 2)
    d_a : array-like, shape (I, J)
    d_b : array-like, shape (J, K)
    kappa1, kappa2 : float
    eps : float

    Returns
    -------
    r : ndarray, shape (I,)
    info : dict
    """
    xi = np.asarray(xi, dtype=float)
    p = np.asarray(p, dtype=float)
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    d_a = np.asarray(d_a, dtype=float)
    d_b = np.asarray(d_b, dtype=float)

    I, J = z.shape
    J2, K = y.shape
    if J != J2:
        raise ValueError("z and y have inconsistent number of edge servers.")

    z_bin = (z > 0.5).astype(int)
    y_bin = (y > 0.5).astype(int)

    j_of_i = np.argmax(z_bin, axis=1)
    l_of_j = np.argmax(y_bin, axis=1)

    B = xi @ z_bin
    A_H = (xi * p) @ z_bin
    A_M = (xi * (1.0 - p)) @ z_bin

    mu_H = mu[:, 0]
    mu_M = mu[:, 1]

    den_H = B * (mu_H - A_H)
    den_M = B * (mu_M - A_M)

    if np.any(B <= eps):
        bad = np.where(B <= eps)[0]
        raise ValueError(f"Some edge servers have B_j <= 0: indices {bad.tolist()}")

    if np.any(mu_H - A_H <= eps):
        bad = np.where(mu_H - A_H <= eps)[0]
        raise ValueError(f"Some edge servers violate/stress hit stability: indices {bad.tolist()}")

    if np.any(mu_M - A_M <= eps):
        bad = np.where(mu_M - A_M <= eps)[0]
        raise ValueError(f"Some edge servers violate/stress miss stability: indices {bad.tolist()}")

    Theta_H = A_H / den_H
    Theta_M = A_M / den_M

    d_jl = d_b[np.arange(J), l_of_j]
    Xi_M = d_jl * (A_M / B)
    d_ij = d_a[np.arange(I), j_of_i]

    r = (
        kappa1 * d_ij
        + Theta_H[j_of_i]
        + Theta_M[j_of_i]
        + kappa2 * Xi_M[j_of_i]
    )

    info = {
        "j_of_i": j_of_i,
        "l_of_j": l_of_j,
        "B": B,
        "A_H": A_H,
        "A_M": A_M,
        "Theta_H": Theta_H,
        "Theta_M": Theta_M,
        "d_jl": d_jl,
        "Xi_M": Xi_M,
        "d_ij": d_ij,
    }

    return r, info

def evaluate_response_times_from_solution(regime, data, sol, eps=1e-12):
    """
    Evaluate response times from CDNInputData and CDNSolution.
    """
    if regime == "DSR":
        return compute_dsr_response_times(data, sol)
    elif regime == "ISR":
        return compute_isr_response_times(data, sol)
    else:
        return compute_unc_response_times(data, sol)


import numpy as np

def compute_unc_response_times(data, sol):
    """
    Compute the DSR response times r_i from a solved solution.

    Parameters
    ----------
    data : CDNInputData
        Instance data. Uses:
        - data.xi
        - data.p_i
        - data.kappa1
        - data.kappa2
    sol : object
        Solution object with attributes:
        - sol.muH : array-like, shape (J,)
        - sol.muM : array-like, shape (J,)
        - sol.z   : array-like, shape (I,J)
        - sol.y   : array-like, shape (J,K)
        - sol.d_a : array-like, shape (I,J)
        - sol.d_b : array-like, shape (J,K)

    Returns
    -------
    r : np.ndarray
        Array of shape (I,) with the computed DSR response times.
    info : dict
        Auxiliary information:
        - "j_of_i": assigned edge server for each demand point
        - "k_of_j": assigned origin server for each edge server
        - "D_a": selected D_i^a
        - "D_b": selected D_j^b
        - "Lambda": total arrival rate per edge
        - "LambdaH": hit arrival rate per edge
        - "LambdaM": miss arrival rate per edge
    """
    xi = np.asarray(data.xi, dtype=float)
    p = np.asarray(data.p_i, dtype=float)
    kappa1 = float(data.kappa1)
    kappa2 = float(data.kappa2)

    z = np.asarray(sol.z, dtype=float)
    y = np.asarray(sol.y, dtype=float)
    d_a = np.asarray(sol.d_a, dtype=float)
    d_b = np.asarray(sol.d_b, dtype=float)

    I, J = z.shape
    K = y.shape[1]


    # Assigned edge for each i, and assigned origin for each j
    j_of_i = np.argmax(z, axis=1)
    k_of_j = np.argmax(y, axis=1)

    # Selected distances
    D_a = d_a[np.arange(I), j_of_i]
    D_b = d_b[np.arange(J), k_of_j]

    # Aggregate rates per edge j
    Lambda = np.zeros(J, dtype=float)
    LambdaH = np.zeros(J, dtype=float)
    LambdaM = np.zeros(J, dtype=float)

    for j in range(J):
        z_j = z[:, j]
        Lambda[j] = np.sum(xi * z_j)
        LambdaH[j] = np.sum(p * xi * z_j)
        LambdaM[j] = np.sum((1.0 - p) * xi * z_j)

    # Compute response times
    r = np.zeros(I, dtype=float)

    term1=[]
    term2=[]
    term3=[]
    term4=[]
    for i in range(I):
        j = j_of_i[i]

        if Lambda[j] <= 0:
            raise ValueError(f"Edge server j={j} has zero assigned demand but is assigned to i={i}.")

        origin_term = kappa2 * D_b[j] * (LambdaM[j] / Lambda[j])
        term1.append(kappa1 * D_a[i])
        term2.append(0)
        term3.append(0)
        term4.append(origin_term)

        r[i] = kappa1 * D_a[i] + origin_term
    CostH= data.cH*sum(sol.muH)
    CostM= data.cM*sum(sol.muM)
    Cost= CostH + CostM

    print("Cost: ", Cost, " (Hit: ", CostH, ", Miss: ", CostM, ")")

    info = {
        "j_of_i": j_of_i,
        "k_of_j": k_of_j,
        "D_a": D_a,
        "D_b": D_b,
        "Lambda": Lambda,
        "LambdaH": LambdaH,
        "LambdaM": LambdaM,
        "term1": term1,
        "term2": term2,
        "term3": term3,
        "term4": term4,
        "sum": np.sum(r),
    }

    return r, info

def compute_dsr_response_times(data, sol):
    """
    Compute the DSR response times r_i from a solved solution.

    Parameters
    ----------
    data : CDNInputData
        Instance data. Uses:
        - data.xi
        - data.p_i
        - data.kappa1
        - data.kappa2
    sol : object
        Solution object with attributes:
        - sol.muH : array-like, shape (J,)
        - sol.muM : array-like, shape (J,)
        - sol.z   : array-like, shape (I,J)
        - sol.y   : array-like, shape (J,K)
        - sol.d_a : array-like, shape (I,J)
        - sol.d_b : array-like, shape (J,K)

    Returns
    -------
    r : np.ndarray
        Array of shape (I,) with the computed DSR response times.
    info : dict
        Auxiliary information:
        - "j_of_i": assigned edge server for each demand point
        - "k_of_j": assigned origin server for each edge server
        - "D_a": selected D_i^a
        - "D_b": selected D_j^b
        - "Lambda": total arrival rate per edge
        - "LambdaH": hit arrival rate per edge
        - "LambdaM": miss arrival rate per edge
    """
    xi = np.asarray(data.xi, dtype=float)
    p = np.asarray(data.p_i, dtype=float)
    kappa1 = float(data.kappa1)
    kappa2 = float(data.kappa2)

    z = np.asarray(sol.z, dtype=float)
    y = np.asarray(sol.y, dtype=float)
    d_a = np.asarray(sol.d_a, dtype=float)
    d_b = np.asarray(sol.d_b, dtype=float)
    muH = np.asarray(sol.muH, dtype=float)
    muM = np.asarray(sol.muM, dtype=float)

    I, J = z.shape
    K = y.shape[1]

    if muH.shape != (J,):
        raise ValueError(f"sol.muH must have shape ({J},), got {muH.shape}")
    if muM.shape != (J,):
        raise ValueError(f"sol.muM must have shape ({J},), got {muM.shape}")
    if d_a.shape != (I, J):
        raise ValueError(f"sol.d_a must have shape ({I},{J}), got {d_a.shape}")
    if d_b.shape != (J, K):
        raise ValueError(f"sol.d_b must have shape ({J},{K}), got {d_b.shape}")

    # Assigned edge for each i, and assigned origin for each j
    j_of_i = np.argmax(z, axis=1)
    k_of_j = np.argmax(y, axis=1)

    # Selected distances
    D_a = d_a[np.arange(I), j_of_i]
    D_b = d_b[np.arange(J), k_of_j]

    # Aggregate rates per edge j
    Lambda = np.zeros(J, dtype=float)
    LambdaH = np.zeros(J, dtype=float)
    LambdaM = np.zeros(J, dtype=float)

    for j in range(J):
        z_j = z[:, j]
        Lambda[j] = np.sum(xi * z_j)
        LambdaH[j] = np.sum(p * xi * z_j)
        LambdaM[j] = np.sum((1.0 - p) * xi * z_j)

    # Compute response times
    r = np.zeros(I, dtype=float)

    term1=[]
    term2=[]
    term3=[]
    term4=[]
    for i in range(I):
        j = j_of_i[i]

        if Lambda[j] <= 0:
            raise ValueError(f"Edge server j={j} has zero assigned demand but is assigned to i={i}.")

        denomH = Lambda[j] * (muH[j] - LambdaH[j])
        denomM = Lambda[j] * (muM[j] - LambdaM[j])

        if denomH <= 0:
            raise ValueError(
                f"Nonpositive DSR hit denominator at j={j}: "
                f"Lambda={Lambda[j]}, muH={muH[j]}, LambdaH={LambdaH[j]}"
            )
        if denomM <= 0:
            raise ValueError(
                f"Nonpositive DSR miss denominator at j={j}: "
                f"Lambda={Lambda[j]}, muM={muM[j]}, LambdaM={LambdaM[j]}"
            )

        hit_term = LambdaH[j] / denomH
        miss_term = LambdaM[j] / denomM
        origin_term = kappa2 * D_b[j] * (LambdaM[j] / Lambda[j])
        term1.append(kappa1 * D_a[i])
        term2.append(hit_term)
        term3.append(miss_term)
        term4.append(origin_term)

        r[i] = kappa1 * D_a[i] + hit_term + miss_term + origin_term
    CostH= data.cH*sum(sol.muH)
    CostM= data.cM*sum(sol.muM)
    Cost= CostH + CostM

    print("Cost: ", Cost, " (Hit: ", CostH, ", Miss: ", CostM, ")")

    info = {
        "j_of_i": j_of_i,
        "k_of_j": k_of_j,
        "D_a": D_a,
        "D_b": D_b,
        "Lambda": Lambda,
        "LambdaH": LambdaH,
        "LambdaM": LambdaM,
        "term1": term1,
        "term2": term2,
        "term3": term3,
        "term4": term4,
        "sum": np.sum(r),
    }

    return r, info

import numpy as np

def compute_isr_response_times(data, sol):
    """
    Compute the ISR response times r_i from a solved solution.

    Parameters
    ----------
    data : CDNInputData
        Instance data. Uses:
        - data.xi
        - data.p_i
        - data.kappa1
        - data.kappa2
    sol : object
        Solution object with attributes:
        - sol.muH : array-like, shape (J,)
        - sol.muM : array-like, shape (J,)
        - sol.z   : array-like, shape (I,J)
        - sol.y   : array-like, shape (J,K)
        - sol.d_a : array-like, shape (I,J)
        - sol.d_b : array-like, shape (J,K)

    Returns
    -------
    r : np.ndarray
        Array of shape (I,) with the computed ISR response times.
    info : dict
        Auxiliary information:
        - "j_of_i": assigned edge server for each demand point
        - "k_of_j": assigned origin server for each edge server
        - "D_a": selected D_i^a
        - "D_b": selected D_j^b
        - "Lambda": total arrival rate per edge
        - "LambdaH": hit arrival rate per edge
        - "LambdaM": miss arrival rate per edge
        - "mean_service_term": first two fractions per edge
        - "waiting_term": rational waiting term per edge
        - "load": shared load per edge
    """
    xi = np.asarray(data.xi, dtype=float)
    p = np.asarray(data.p_i, dtype=float)
    kappa1 = float(data.kappa1)
    kappa2 = float(data.kappa2)

    z = np.asarray(sol.z, dtype=float)
    y = np.asarray(sol.y, dtype=float)
    d_a = np.asarray(sol.d_a, dtype=float)
    d_b = np.asarray(sol.d_b, dtype=float)
    muH = np.asarray(sol.muH, dtype=float)
    muM = np.asarray(sol.muM, dtype=float)

    I, J = z.shape
    K = y.shape[1]

    if muH.shape != (J,):
        raise ValueError(f"sol.muH must have shape ({J},), got {muH.shape}")
    if muM.shape != (J,):
        raise ValueError(f"sol.muM must have shape ({J},), got {muM.shape}")
    if d_a.shape != (I, J):
        raise ValueError(f"sol.d_a must have shape ({I},{J}), got {d_a.shape}")
    if d_b.shape != (J, K):
        raise ValueError(f"sol.d_b must have shape ({J},{K}), got {d_b.shape}")

    # Assigned edge for each i, and assigned origin for each j
    j_of_i = np.argmax(z, axis=1)
    k_of_j = np.argmax(y, axis=1)

    # Selected distances
    D_a = d_a[np.arange(I), j_of_i]
    D_b = d_b[np.arange(J), k_of_j]

    # Aggregate rates per edge j
    Lambda = np.zeros(J, dtype=float)
    LambdaH = np.zeros(J, dtype=float)
    LambdaM = np.zeros(J, dtype=float)

    for j in range(J):
        z_j = z[:, j]
        Lambda[j] = np.sum(xi * z_j)
        LambdaH[j] = np.sum(p * xi * z_j)
        LambdaM[j] = np.sum((1.0 - p) * xi * z_j)

    mean_service_term = np.zeros(J, dtype=float)
    waiting_term = np.zeros(J, dtype=float)
    load = np.zeros(J, dtype=float)

    for j in range(J):
        if Lambda[j] <= 0:
            mean_service_term[j] = 0.0
            waiting_term[j] = 0.0
            load[j] = 0.0
            continue

        if muH[j] <= 0 or muM[j] <= 0:
            raise ValueError(f"Nonpositive service rate at j={j}: muH={muH[j]}, muM={muM[j]}")

        mean_service_term[j] = (
            LambdaH[j] / (Lambda[j] * muH[j])
            + LambdaM[j] / (Lambda[j] * muM[j])
        )

        load[j] = LambdaH[j] / muH[j] + LambdaM[j] / muM[j]

        denom = 1.0 - load[j]
        numer = (
            LambdaH[j] / (muH[j] ** 2)
            + LambdaM[j] / (muM[j] ** 2)
        )

        if denom <= 0:
            raise ValueError(
                f"Nonpositive ISR denominator at j={j}: "
                f"1 - LambdaH/muH - LambdaM/muM = {denom}"
            )

        waiting_term[j] = numer / denom

    # Compute response times
    r = np.zeros(I, dtype=float)
    term1=[]
    term2=[]
    term3=[]
    term4=[]
    for i in range(I):
        j = j_of_i[i]

        if Lambda[j] <= 0:
            raise ValueError(f"Edge server j={j} has zero assigned demand but is assigned to i={i}.")

        origin_term = kappa2 * D_b[j] * (LambdaM[j] / Lambda[j])

        r[i] = (
            kappa1 * D_a[i]
            + mean_service_term[j]
            + waiting_term[j]
            + origin_term
        )
        term1.append(kappa1 * D_a[i])
        term2.append(mean_service_term[j])
        term3.append(waiting_term[j])
        term4.append(origin_term)
    
    CostH= data.cH*sum(sol.muH)
    CostM= data.cM*sum(sol.muM)
    Cost= CostH + CostM

    print("Cost: ", Cost, " (Hit: ", CostH, ", Miss: ", CostM, ")")

    info = {
        "j_of_i": j_of_i,
        "k_of_j": k_of_j,
        "D_a": D_a,
        "D_b": D_b,
        "Lambda": Lambda,
        "LambdaH": LambdaH,
        "LambdaM": LambdaM,
        "mean_service_term": mean_service_term,
        "waiting_term": waiting_term,
        "load": load,
        "term1": term1,
        "term2": term2,
        "term3": term3,
        "term4": term4,
        "sum": np.sum(r),
    }

    return r, info

def compute_unc_response_times(data, sol):
    """
    Compute the ISR response times r_i from a solved solution.

    Parameters
    ----------
    data : CDNInputData
        Instance data. Uses:
        - data.xi
        - data.p_i
        - data.kappa1
        - data.kappa2
    sol : object
        Solution object with attributes:
        - sol.muH : array-like, shape (J,)
        - sol.muM : array-like, shape (J,)
        - sol.z   : array-like, shape (I,J)
        - sol.y   : array-like, shape (J,K)
        - sol.d_a : array-like, shape (I,J)
        - sol.d_b : array-like, shape (J,K)

    Returns
    -------
    r : np.ndarray
        Array of shape (I,) with the computed ISR response times.
    info : dict
        Auxiliary information:
        - "j_of_i": assigned edge server for each demand point
        - "k_of_j": assigned origin server for each edge server
        - "D_a": selected D_i^a
        - "D_b": selected D_j^b
        - "Lambda": total arrival rate per edge
        - "LambdaH": hit arrival rate per edge
        - "LambdaM": miss arrival rate per edge
        - "mean_service_term": first two fractions per edge
        - "waiting_term": rational waiting term per edge
        - "load": shared load per edge
    """
    xi = np.asarray(data.xi, dtype=float)
    p = np.asarray(data.p_i, dtype=float)
    kappa1 = float(data.kappa1)
    kappa2 = float(data.kappa2)

    z = np.asarray(sol.z, dtype=float)
    y = np.asarray(sol.y, dtype=float)
    d_a = np.asarray(sol.d_a, dtype=float)
    d_b = np.asarray(sol.d_b, dtype=float)
    muH = np.asarray(sol.muH, dtype=float)
    muM = np.asarray(sol.muM, dtype=float)

    I, J = z.shape
    K = y.shape[1]

    if muH.shape != (J,):
        raise ValueError(f"sol.muH must have shape ({J},), got {muH.shape}")
    if muM.shape != (J,):
        raise ValueError(f"sol.muM must have shape ({J},), got {muM.shape}")
    if d_a.shape != (I, J):
        raise ValueError(f"sol.d_a must have shape ({I},{J}), got {d_a.shape}")
    if d_b.shape != (J, K):
        raise ValueError(f"sol.d_b must have shape ({J},{K}), got {d_b.shape}")

    # Assigned edge for each i, and assigned origin for each j
    j_of_i = np.argmax(z, axis=1)
    k_of_j = np.argmax(y, axis=1)

    # Selected distances
    D_a = d_a[np.arange(I), j_of_i]
    D_b = d_b[np.arange(J), k_of_j]

    # Aggregate rates per edge j
    Lambda = np.zeros(J, dtype=float)
    LambdaH = np.zeros(J, dtype=float)
    LambdaM = np.zeros(J, dtype=float)

    for j in range(J):
        z_j = z[:, j]
        Lambda[j] = np.sum(xi * z_j)
        LambdaH[j] = np.sum(p * xi * z_j)
        LambdaM[j] = np.sum((1.0 - p) * xi * z_j)

    mean_service_term = np.zeros(J, dtype=float)
    waiting_term = np.zeros(J, dtype=float)
    load = np.zeros(J, dtype=float)

    for j in range(J):
        if Lambda[j] <= 0:
            mean_service_term[j] = 0.0
            waiting_term[j] = 0.0
            load[j] = 0.0
            continue

        

    # Compute response times
    r = np.zeros(I, dtype=float)
    term1=[]
    term2=[]
    term3=[]
    term4=[]
    for i in range(I):
        j = j_of_i[i]

        if Lambda[j] <= 0:
            raise ValueError(f"Edge server j={j} has zero assigned demand but is assigned to i={i}.")

        origin_term = kappa2 * D_b[j] * (LambdaM[j] / Lambda[j])

        r[i] = (
            kappa1 * D_a[i]
            + origin_term
        )
        term1.append(kappa1 * D_a[i])
        term2.append(0)
        term3.append(0)
        term4.append(origin_term)
    
    CostH= data.cH*sum(sol.muH)
    CostM= data.cM*sum(sol.muM)
    Cost= CostH + CostM

    print("Cost: ", Cost, " (Hit: ", CostH, ", Miss: ", CostM, ")")

    info = {
        "j_of_i": j_of_i,
        "k_of_j": k_of_j,
        "D_a": D_a,
        "D_b": D_b,
        "Lambda": Lambda,
        "LambdaH": LambdaH,
        "LambdaM": LambdaM,
        "mean_service_term": mean_service_term,
        "waiting_term": waiting_term,
        "load": load,
        "term1": term1,
        "term2": term2,
        "term3": term3,
        "term4": term4,
        "sum": np.sum(r),
    }

    return r, info

import numpy as np
from sklearn.datasets import make_blobs

def make_blob_cdn_data(
    I: int,
    J: int,
    K: int,
    *,
    m: int = 2,
    cluster_std: float = 1.0,
    box_padding: float = 2.0,
    xi_range: tuple[float, float] = (1.0, 100.0),
    p_range: tuple[float, float] = (0.5, 0.95),
    cH: float = 1.0,
    cM: float = 2.0,
    Gamma: float = 100.0,
    kappa1: float = 1.0,
    kappa2: float = 0.5,
    Delta: float | None = None,
    eps: float = 1e-2,
    eps_tau: float = 1e-2,
    T: float = 10.0,
    seed: int | None = 0,
) -> CDNInputData:
    """
    Generate a random planar CDN instance using Gaussian blobs.

    Demand points a_i are generated from J blobs.
    Origin servers b_k are sampled uniformly in a box covering the demand points.

    Parameters
    ----------
    I, J, K : int
        Number of demand points, edge servers, and origin servers.
    m : int
        Dimension of the space. Default is 2.
    cluster_std : float
        Standard deviation of the blobs.
    box_padding : float
        Padding added to the bounding box of demand points before sampling origins.
    xi_range : tuple[float, float]
        Range for the demand rates xi_i.
    p_range : tuple[float, float]
        Range for the hit probabilities p_i.
    Delta : float | None
        Global upper bound on distances. If None, it is computed automatically.

    Returns
    -------
    CDNInputData
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Generate J blob centers first
    # ------------------------------------------------------------
    centers = rng.uniform(-10.0, 10.0, size=(J, m))

    # Demand points a_i from J blobs
    a, labels = make_blobs(
        n_samples=I,
        centers=centers,
        cluster_std=cluster_std,
        n_features=m,
        random_state=seed,
    )
    a = np.asarray(a, dtype=float)

    # ------------------------------------------------------------
    # Origin servers b_k sampled in a box containing all demand pts
    # ------------------------------------------------------------
    mins = a.min(axis=0) - box_padding
    maxs = a.max(axis=0) + box_padding
    b = rng.uniform(mins, maxs, size=(K, m))

    # ------------------------------------------------------------
    # Demand rates and hit probabilities
    # ------------------------------------------------------------
    xi = rng.uniform(xi_range[0], xi_range[1], size=I)
    p_i = rng.uniform(p_range[0], p_range[1], size=I)

    # ------------------------------------------------------------
    # Compute a safe Delta if not provided
    # ------------------------------------------------------------
    if Delta is None:
        all_pts = np.vstack([a, b])
        # diameter of all input points, inflated slightly
        diam = 0.0
        for u in range(all_pts.shape[0]):
            for v in range(u + 1, all_pts.shape[0]):
                diam = max(diam, np.linalg.norm(all_pts[u] - all_pts[v]))
        Delta = 2 * diam + 1.0

    return CDNInputData(
        I=I,
        J=J,
        K=K,
        m=m,
        a=a,
        b=b,
        xi=xi,
        p_i=p_i,
        cH=cH,
        cM=cM,
        Gamma=Gamma,
        kappa1=kappa1,
        kappa2=kappa2,
        Delta=float(Delta),
        eps=eps,
        eps_tau=eps_tau,
        T=T,
        meta={
            "name": f"blob_instance_I{I}_J{J}_K{K}",
            "description": "Random CDN instance generated from Gaussian blobs.",
            "seed": seed,
            "cluster_std": cluster_std,
            "labels": labels,
        },
    )

import numpy as np
from sklearn.datasets import make_blobs

def make_diffuse_cdn_data(
    I: int,
    J: int,
    K: int,
    *,
    m: int = 2,
    pattern: str = "uniform",   # "uniform", "overlap", "annulus", "correlated"
    box_halfwidth: float = 10.0,
    overlap_centers: int | None = None,
    overlap_std: float = 4.0,
    annulus_radius: float = 8.0,
    annulus_noise: float = 2.5,
    corr_scale: float = 5.0,
    box_padding: float = 2.0,
    xi_range: tuple[float, float] = (1.0, 10.0),
    p_range: tuple[float, float] = (0.5, 0.95),
    cH: float = 1.0,
    cM: float = 2.0,
    Gamma: float = 100.0,
    kappa1: float = 1.0,
    kappa2: float = 0.5,
    Delta: float | None = None,
    eps: float = 1e-2,
    eps_tau: float = 1e-2,
    T: float = 10.0,
    seed: int | None = 0,
) -> CDNInputData:
    """
    Generate a CDN instance whose demand points are intentionally
    less clusterizable than Gaussian blobs with well-separated centers.

    Parameters
    ----------
    pattern : str
        One of:
        - "uniform": almost uniform spread in a box
        - "overlap": several strongly overlapping Gaussian clouds
        - "annulus": ring-shaped cloud
        - "correlated": one elongated correlated cloud
    overlap_centers : int | None
        Number of centers used in "overlap" mode. If None, uses max(3, J).
    overlap_std : float
        Standard deviation for overlapping blobs.
    annulus_radius : float
        Mean radius in annulus mode.
    annulus_noise : float
        Radial noise in annulus mode.
    corr_scale : float
        Overall scale in correlated-cloud mode.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Generate demand points a_i
    # ------------------------------------------------------------
    labels = None

    if pattern == "uniform":
        # No intrinsic clusters: points spread uniformly in a box
        a = rng.uniform(-box_halfwidth, box_halfwidth, size=(I, m))
        labels = np.zeros(I, dtype=int)

    elif pattern == "overlap":
        # Many wide blobs with strong overlap => hard to separate
        n_centers = overlap_centers if overlap_centers is not None else max(3, J)
        centers = rng.uniform(
            -0.4 * box_halfwidth, 0.4 * box_halfwidth, size=(n_centers, m)
        )
        a, labels = make_blobs(
            n_samples=I,
            centers=centers,
            cluster_std=overlap_std,
            n_features=m,
            random_state=seed,
        )
        a = np.asarray(a, dtype=float)

    elif pattern == "annulus":
        if m != 2:
            raise ValueError("pattern='annulus' is implemented only for m=2.")
        angles = rng.uniform(0.0, 2.0 * np.pi, size=I)
        radii = annulus_radius + rng.normal(0.0, annulus_noise, size=I)
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        a = np.column_stack([x, y])
        labels = np.zeros(I, dtype=int)

    elif pattern == "correlated":
        # One elongated cloud with nontrivial covariance
        mean = np.zeros(m)
        M = rng.normal(size=(m, m))
        cov = M @ M.T
        cov = cov / np.max(np.linalg.eigvalsh(cov)) * (corr_scale ** 2)
        a = rng.multivariate_normal(mean, cov, size=I)
        labels = np.zeros(I, dtype=int)

    else:
        raise ValueError(
            "Unknown pattern. Use one of: 'uniform', 'overlap', 'annulus', 'correlated'."
        )

    # ------------------------------------------------------------
    # Origin servers b_k sampled in a box containing all demand pts
    # ------------------------------------------------------------
    mins = a.min(axis=0) - box_padding
    maxs = a.max(axis=0) + box_padding
    b = rng.uniform(mins, maxs, size=(K, m))

    # ------------------------------------------------------------
    # Demand rates and hit probabilities
    # ------------------------------------------------------------
    xi = rng.uniform(xi_range[0], xi_range[1], size=I)
    p_i = rng.uniform(p_range[0], p_range[1], size=I)

    # ------------------------------------------------------------
    # Compute a safe Delta if not provided
    # ------------------------------------------------------------
    if Delta is None:
        all_pts = np.vstack([a, b])
        diam = 0.0
        for u in range(all_pts.shape[0]):
            for v in range(u + 1, all_pts.shape[0]):
                diam = max(diam, np.linalg.norm(all_pts[u] - all_pts[v]))
        Delta = 2 * diam + 1.0

    return CDNInputData(
        I=I,
        J=J,
        K=K,
        m=m,
        a=a,
        b=b,
        xi=xi,
        p_i=p_i,
        cH=cH,
        cM=cM,
        Gamma=Gamma,
        kappa1=kappa1,
        kappa2=kappa2,
        Delta=float(Delta),
        eps=eps,
        eps_tau=eps_tau,
        T=T,
        meta={
            "name": f"diffuse_instance_{pattern}_I{I}_J{J}_K{K}",
            "description": f"Random CDN instance with weakly clusterizable demand pattern: {pattern}.",
            "seed": seed,
            "pattern": pattern,
            "labels": labels,
        },
    )

def PlotSol(data, sol, title="CDN Solution"):

    A = data.a
    B = data.b
    X = sol.x  # shape (J,2)

    plt.figure(figsize=(7,6))

    # demand points
    plt.scatter(A[:,0], A[:,1], marker="o", s=80, label="Demand points $a_i$")

    # origins
    plt.scatter(B[:,0], B[:,1], marker="s", s=100, label="Origin servers $b_k$")

    # optimized edge servers
    plt.scatter(X[:,0], X[:,1], marker="^", s=120, label="Edge servers $x_j$")

    for i in range(A.shape[0]):
        plt.text(A[i,0]+0.1, A[i,1]+0.1, f"$a_{i+1}$")

    for k in range(B.shape[0]):
        plt.text(B[k,0]+0.1, B[k,1]+0.1, f"$b_{k+1}$")

    for j in range(X.shape[0]):
        plt.text(X[j,0]+0.1, X[j,1]+0.1, f"$x_{j+1}$")

    for i in range(A.shape[0]):
        for j in range(X.shape[0]):
            if sol.z[i,j] > 1e-3:  # if demand point i is served by edge server j
                plt.plot([A[i,0], X[j,0]], [A[i,1], X[j,1]], "k--", alpha=0.3)
    for j in range(X.shape[0]):
        for k in range(B.shape[0]):
            if sol.y[j,k] > 1e-3:  # if edge server j is served by origin k
                plt.plot([X[j,0], B[k,0]], [X[j,1], B[k,1]], "r--", alpha=0.3)

    plt.axis("equal")
    #plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(title)
    plt.show()

def compute_gamma_min(data):
    xi = np.asarray(data.xi, dtype=float)
    p = np.asarray(data.p_i, dtype=float)

    cH = float(data.cH)
    cM = float(data.cM)
    eps = float(data.eps)

    LambdaH = np.sum(p * xi)
    LambdaM = np.sum((1.0 - p) * xi)

    # DSR bound
    gamma_dsr = cH * (LambdaH + eps) + cM * (LambdaM + eps)

    # ISR bound (safe sufficient)
    gamma_isr = (
        (np.sqrt(cH * LambdaH) + np.sqrt(cM * LambdaM)) ** 2
    ) / (1.0 - eps)

    gamma_min = max(gamma_dsr, gamma_isr)

    return {
        "Gamma_min": float(gamma_min),
        "Gamma_DSR": float(gamma_dsr),
        "Gamma_ISR": float(gamma_isr),
        "LambdaH": float(LambdaH),
        "LambdaM": float(LambdaM),
    }

import numpy as np

def tikz_plot_sol_styled(
    data,
    sol,
    filepath: str | None = None,
    scale: float = 1.0,
    standalone: bool = True,
    draw_arrows: bool = False,
    assignment_threshold: float = 1e-3,
    point_size_mm: float = 3.0,
    edge_box_mm: float = 5.0,
) -> str:
    """
    Generate TikZ code for a CDN solution using a style close to the provided figure.

    Parameters
    ----------
    data : object
        Must have:
            - a : array-like (I,2), demand points
            - b : array-like (K,2), origin servers
    sol : object
        Must have:
            - x : array-like (J,2), edge server positions
            - z : array-like (I,J), demand-edge assignments
            - y : array-like (J,K), edge-origin assignments
    filepath : str | None
        If provided, save the generated code there.
    scale : float
        TikZ scale factor.
    standalone : bool
        If True, returns a compilable standalone LaTeX file.
        If False, returns only the tikzpicture.
    draw_arrows : bool
        If True, use -> on links. If False, draw plain dotted/solid segments.
    assignment_threshold : float
        Threshold to decide whether an assignment is active.
    point_size_mm : float
        Size of demand points.
    edge_box_mm : float
        Size of edge server boxes.

    Returns
    -------
    str
        TikZ/LaTeX code.
    """
    A = np.asarray(data.a, dtype=float)
    B = np.asarray(data.b, dtype=float)
    X = np.asarray(sol.x, dtype=float)
    Z = np.asarray(sol.z, dtype=float)
    Y = np.asarray(sol.y, dtype=float)

    arr1 = "->," if draw_arrows else ""
    arr2 = "->," if draw_arrows else ""

    lines = []

    if standalone:
        lines.extend([
            r"\documentclass[tikz,border=5pt]{standalone}",
            r"\usepackage{tikz}",
            r"\usetikzlibrary{arrows.meta,calc,positioning}",
            r"\begin{document}",
        ])

    lines.extend([
        rf"\begin{{tikzpicture}}[",
        r"    >=Latex,",
        rf"    scale={scale},",
        rf"    demand/.style    = {{draw,fill=blue!30,circle,minimum size={point_size_mm}mm,inner sep=0pt}},",
        r"    originbox/.style = {draw,circle,fill=green!10,minimum size=5mm,inner sep=0pt},",
        rf"    facility/.style  = {{draw,font=\tiny,fill=purple!10,rounded corners=2pt,minimum width={edge_box_mm}mm,minimum height={edge_box_mm}mm,inner sep=0pt}},",
        rf"    demandlink/.style = {{{arr1}thin,black!55,opacity=0.55}},",
        rf"    originlink/.style = {{{arr2}line width=0.8pt,dotted,red!70!black,opacity=0.7}},",
        r"    every node/.style = {align=center}",
        r"]",
    ])

    # Demand -> edge assignments
    for i in range(A.shape[0]):
        for j in range(X.shape[0]):
            if Z[i, j] > assignment_threshold:
                lines.append(
                    rf"  \draw[demandlink] ({A[i,0]:.5f},{A[i,1]:.5f}) -- ({X[j,0]:.5f},{X[j,1]:.5f});"
                )

    # Edge -> origin assignments
    for j in range(X.shape[0]):
        for k in range(B.shape[0]):
            if Y[j, k] > assignment_threshold:
                lines.append(
                    rf"  \draw[originlink] ({X[j,0]:.5f},{X[j,1]:.5f}) -- ({B[k,0]:.5f},{B[k,1]:.5f});"
                )

    # Demand points
    for i in range(A.shape[0]):
        lines.append(
            rf"  \node[demand] at ({A[i,0]:.5f},{A[i,1]:.5f}) {{}};"
        )

    # Origin servers
    for k in range(B.shape[0]):
        lines.append(
            rf"  \node[originbox] at ({B[k,0]:.5f},{B[k,1]:.5f}) {{}};"
        )

    # Edge servers
    for j in range(X.shape[0]):
        lines.append(
            rf"  \node[facility] at ({X[j,0]:.5f},{X[j,1]:.5f}) {{}};"
        )

    lines.append(r"\end{tikzpicture}")

    if standalone:
        lines.append(r"\end{document}")

    code = "\n".join(lines)

    if filepath is not None:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)

    return code