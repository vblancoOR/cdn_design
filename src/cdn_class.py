from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import sys
import time
import numpy as np
import mosek
import mosek.fusion as mf

# ============================================================
# INPUT DATA
# ============================================================

@dataclass
class CDNInputData:
    I: int
    J: int
    K: int
    m: int

    a: np.ndarray              # shape (I, m)
    b: np.ndarray              # shape (K, m)
    xi: np.ndarray             # shape (I,)
    p_i: np.ndarray            # hit probabilities, shape (I,)

    kappa1: float
    kappa2: float
    Delta: float

    cH: float = 1.0            # unit capacity cost, hits
    cM: float = 2.0            # unit capacity cost, misses
    Gamma: float | None = None # capacity budget
    beta: float | None = None  # budget scaling factor

    eps: float = 1e-6
    eps_tau: float = 1e-6
    T: float = 1e6
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.a = np.asarray(self.a, dtype=float)
        self.b = np.asarray(self.b, dtype=float)
        self.xi = np.asarray(self.xi, dtype=float)
        self.p_i = np.asarray(self.p_i, dtype=float)

        if self.a.shape != (self.I, self.m):
            raise ValueError(f"a must have shape {(self.I, self.m)}, got {self.a.shape}")
        if self.b.shape != (self.K, self.m):
            raise ValueError(f"b must have shape {(self.K, self.m)}, got {self.b.shape}")
        if self.xi.shape != (self.I,):
            raise ValueError(f"xi must have shape {(self.I,)}, got {self.xi.shape}")
        if self.p_i.shape != (self.I,):
            raise ValueError(f"p_i must have shape {(self.I,)}, got {self.p_i.shape}")

        if self.cH <= 0 or self.cM <= 0:
            raise ValueError("cH and cM must be positive.")
        if self.Delta <= 0:
            raise ValueError("Delta must be positive.")
        if self.T <= 0:
            raise ValueError("T must be positive.")

        # Generalized notation by request type (0: hit, 1: miss)
        self.R = 2
        self.p_i_rho = np.column_stack([self.p_i, 1.0 - self.p_i])
        self.c_rho = np.array([self.cH, self.cM], dtype=float)

    # @property
    # def bigM(self) -> np.ndarray:
    #     return np.full(self.J, self.Gamma / min(self.cH, self.cM), dtype=float)

    def summary_row(self) -> dict[str, Any]:
        return {
            "I": self.I,
            "J": self.J,
            "K": self.K,
            "m": self.m,
            "cH": self.cH,
            "cM": self.cM,
            "kappa1": self.kappa1,
            "kappa2": self.kappa2,
            "eps": self.eps,
            "eps_tau": self.eps_tau,
            "Delta": self.Delta,
            "T": self.T,
        }


# ============================================================
# PERFORMANCE
# ============================================================

@dataclass
class SolverPerformance:
    problem_status: str | None = None
    primal_solution_status: str | None = None
    dual_solution_status: str | None = None
    primal_obj_value: float | None = None
    dual_obj_value: float | None = None
    wallclock_python: float | None = None

    double_info: dict[str, float | None] = field(default_factory=dict)
    int_info: dict[str, int | None] = field(default_factory=dict)
    lint_info: dict[str, int | None] = field(default_factory=dict)

    def flatten(self) -> dict[str, Any]:
        row = {
            "problem_status": self.problem_status,
            "primal_solution_status": self.primal_solution_status,
            "dual_solution_status": self.dual_solution_status,
            "objective": self.primal_obj_value,
            "dual_obj_value": self.dual_obj_value,
            "wallclock": self.wallclock_python,
        }
        row.update(self.double_info)
        row.update(self.int_info)
        row.update(self.lint_info)
        return row


# ============================================================
# EXTRACTED SOLUTION
# ============================================================

@dataclass
class CDNSolution:
    z: np.ndarray
    y: np.ndarray
    x: np.ndarray
    d_a: np.ndarray
    d_b: np.ndarray
    mu: np.ndarray
    rho: np.ndarray
    tau: np.ndarray | None
    theta: np.ndarray | None
    chi: np.ndarray | None
    r: np.ndarray

    # derived
    muH: np.ndarray
    muM: np.ndarray
    LambdaH: np.ndarray
    LambdaM: np.ndarray
    Lambda: np.ndarray
    z_assign: np.ndarray
    y_assign: np.ndarray
    cost: float

    @property
    def ThetaH(self) -> np.ndarray:
        return self.LambdaH / (self.Lambda * (self.muH - self.LambdaH))

    @property
    def ThetaM(self) -> np.ndarray:
        return self.LambdaM / (self.Lambda * (self.muM - self.LambdaM))

    def summary_row(self) -> dict[str, Any]:
        return {
            "objective_from_r": float(np.sum(self.r)),
            "max_r": float(np.max(self.r)),
            "mean_r": float(np.mean(self.r)),
            "cost": float(self.cost),
        }


# ============================================================
# FINAL RETURN OBJECT
# ============================================================

from dataclasses import dataclass
from typing import Any
import numpy as np
import mosek.fusion as mf


@dataclass
class CDNSolveResult:
    data: CDNInputData
    model: mf.Model
    vars: dict[str, Any]
    performance: SolverPerformance | None
    progress_log: list[dict[str, Any]]
    solution: CDNSolution | None = None
    objf: str | None = None
    objective_params: dict[str, Any] | None = None

    def build_experiment_row(self) -> dict[str, Any]:
        data = self.data
        perf = self.performance
        sol = self.solution


        row = {
            "I": data.I,
            "J": data.J,
            "K": data.K,
            "m": data.m,
            "R": data.R,
            "Gamma": data.Gamma,
            "beta": data.beta,
            "kappa1": data.kappa1,
            "kappa2": data.kappa2,
            "Delta": data.Delta,
            "eps": data.eps,
            "eps_tau": data.eps_tau,
            "T": data.T,
            "objf": self.objf,
            "obj_params": self.objective_params,
        }

        # Store generalized costs c_rho
        for r in range(data.R):
            row[f"c_rho_{r}"] = float(data.c_rho[r])

        # Optional summaries of type probabilities
        if hasattr(data, "p_i_rho") and data.p_i_rho is not None:
            p_i_rho = np.asarray(data.p_i_rho, dtype=float)
            for r in range(data.R):
                row[f"mean_p_rho_{r}"] = float(np.mean(p_i_rho[:, r]))
                row[f"std_p_rho_{r}"] = float(np.std(p_i_rho[:, r]))

        if perf is not None:
            row.update(perf.flatten())

        if sol is not None:
            row.update(sol.summary_row())

        return row
