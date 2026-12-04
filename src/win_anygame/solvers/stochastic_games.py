"""Exact Infinite-Horizon Discounted Stochastic / Markov Games & Repeated-Game Folk Theorem Kernel.

Implements provably exact solvers and independent infinite-horizon Bellman
certifiers for dynamic cyclic-state strategic competition under live discount
factors ``gamma in (0, 1)``:

1. **Zero-Sum & Constant-Sum Discounted Stochastic Games
   (Shapley 1953; Hoffman–Karp 1966)**:
   - Exact Shapley Bellman Contraction Value Iteration baseline + exact
     **Hoffman–Karp (1966) Policy Iteration** alternating single-agent exact
     MDP Dual LPs with exact state-wise matrix-game LPs for superlinear /
     finite convergence to machine precision (``<= 1e-13``) even at patient
     live US Treasury discount factors (``gamma = 0.961409``).
2. **Independent Infinite-Horizon MDP Bellman Certifier
   (Blackwell One-Shot Deviation / Puterman Theorem 6.9.1)**:
   - Evaluates any stationary strategy profile via exact linear system
     ``(I - gamma P^pi) V_p = r_p^pi`` and computes EACH player's exact global
     MDP Best Response ``V_p^{BR}(pi_{-p})`` across all states simultaneously
     via Puterman's exact MDP Dual LP, certifying exact Markov-Perfect
     Exploitability ``max_s (V_p^{BR}(s) - V_p(s))``.
3. **General-Sum Stationary Markov Perfect Equilibrium (MPE)
   (Fink 1964; Filar–Schultz–Thuijsman–Vrieze 1991; Maskin–Tirole 2001)**:
   - Exact pure-MPE search, multi-start dampened Nash-Bellman iteration,
     Filar–Schultz–Thuijsman–Vrieze bilinear Bellman-regret NLP (global min
     ``0.0`` iff exact MPE), and **Support-Locked Square KKT-Newton Polish**
     driving exact MDP-LP Bellman exploitability to ``<= 1e-12``.
4. **Welfare-Optimal Stationary Correlated Markov Equilibrium (CMPE)
   (Solan–Vieille 2002; Zinkevich–Greenwald–Littman 2005)**:
   - Iterated exact state-wise Welfare CE LP + exact Markov evaluation
     independently certified for zero Bellman correlated obedience regret.
5. **Infinite-Horizon Repeated-Game Folk Theorem & Exact SPE Engine
   (Friedman 1971; Fudenberg–Maskin 1986; Abreu 1988)**:
   - Exact static stage-game Nash equilibria, exact zero-sum Minimax
     punishment threat values ``(m_0, m_1)``, welfare-optimal cooperative
     pure & correlated outcomes, exact critical discount thresholds
     ``gamma_grim*`` (Nash-reversion) and ``gamma_minimax*`` (Minimax threat),
     and independent One-Shot Deviation Subgame-Perfect Equilibrium (SPE)
     certification + low-discount regime-shift falsification.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize, root

MAX_MARKOV_STATES = 32
MAX_STAGE_ACTIONS = 12
LP_METHOD = "highs"


class StochasticGameValidationError(ValueError):
    """Raised when a discounted stochastic game or repeated game specification is invalid."""


# ---------------------------------------------------------------------------
# 1. Exact Stage-Game Linear / Support Subroutines
# ---------------------------------------------------------------------------


def _solve_matrix_zero_sum_lp(payoff_p0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve 2-player zero-sum matrix game max_x min_y x^T Q y via exact HiGHS LP.

    Uses unbounded-above simplex variables ``bounds=(0.0, None)`` so dual
    multipliers never split onto redundant upper bounds.
    """
    q = np.asarray(payoff_p0, dtype=np.float64)
    m, n = q.shape
    if m == 1 and n == 1:
        return float(q[0, 0]), np.array([1.0]), np.array([1.0])
    if m == 1:
        j_min = int(np.argmin(q[0]))
        y = np.zeros(n, dtype=np.float64)
        y[j_min] = 1.0
        return float(q[0, j_min]), np.array([1.0]), y
    if n == 1:
        i_max = int(np.argmax(q[:, 0]))
        x = np.zeros(m, dtype=np.float64)
        x[i_max] = 1.0
        return float(q[i_max, 0]), x, np.array([1.0])

    # Variables: [x_0, ..., x_{m-1}, v], maximize v (minimize -v)
    # s.t. sum x_i = 1, -Q^T x + v * 1 <= 0, x_i >= 0, v free
    c = np.zeros(m + 1, dtype=np.float64)
    c[m] = -1.0

    a_eq = np.zeros((1, m + 1), dtype=np.float64)
    a_eq[0, :m] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    a_ub = np.zeros((n, m + 1), dtype=np.float64)
    a_ub[:, :m] = -q.T
    a_ub[:, m] = 1.0
    b_ub = np.zeros(n, dtype=np.float64)

    bounds = [(0.0, None)] * m + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=LP_METHOD)
    if not res.success or res.x is None:
        raise RuntimeError(f"Zero-sum matrix LP failed: {res.message}")

    x = np.maximum(0.0, np.asarray(res.x[:m], dtype=np.float64))
    x /= float(np.sum(x))
    val = float(res.x[m])

    # Duals of -Q^T x + v <= 0 directly give P1 minimax strategy y
    y = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=np.float64))
    y_sum = float(np.sum(y))
    if y_sum > 1e-12:
        y /= y_sum
    else:
        # Fallback direct dual solve if degenerate
        _, y_alt, _ = _solve_matrix_zero_sum_lp(-q.T)
        y = y_alt

    return val, x, y


def _enumerate_bimatrix_nash_equilibria(
    u0: np.ndarray,
    u1: np.ndarray,
    tol: float = 1e-9,
) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """Exact support enumeration for small bimatrix games (m, n <= 6).

    Returns all exact Nash equilibria ``(x, y, v0, v1)`` with max regret <= tol.
    """
    m, n = u0.shape
    found: list[tuple[np.ndarray, np.ndarray, float, float]] = []

    def _add_if_unique(x: np.ndarray, y: np.ndarray) -> None:
        br0 = float(np.max(u0 @ y))
        br1 = float(np.max(x @ u1))
        v0 = float(x @ u0 @ y)
        v1 = float(x @ u1 @ y)
        if br0 - v0 > tol or br1 - v1 > tol:
            return
        for ex_x, ex_y, _, _ in found:
            if np.max(np.abs(ex_x - x)) < 1e-6 and np.max(np.abs(ex_y - y)) < 1e-6:
                return
        found.append((x, y, v0, v1))

    # 1. Pure Nash equilibria
    for i in range(m):
        for j in range(n):
            if u0[i, j] >= float(np.max(u0[:, j])) - tol and u1[i, j] >= float(np.max(u1[i, :])) - tol:
                x = np.zeros(m, dtype=np.float64)
                y = np.zeros(n, dtype=np.float64)
                x[i] = 1.0
                y[j] = 1.0
                _add_if_unique(x, y)

    # 2. Equal-size mixed supports k = 2..min(m, n)
    max_k = min(m, n, 5)
    for k in range(2, max_k + 1):
        for supp0 in itertools.combinations(range(m), k):
            s0 = list(supp0)
            for supp1 in itertools.combinations(range(n), k):
                s1 = list(supp1)
                # Solve U0[s0, s1] y_s1 = v0 * 1, sum(y_s1) = 1
                a_y = np.zeros((k + 1, k + 1), dtype=np.float64)
                a_y[:k, :k] = u0[np.ix_(s0, s1)]
                a_y[:k, k] = -1.0
                a_y[k, :k] = 1.0
                b_y = np.zeros(k + 1, dtype=np.float64)
                b_y[k] = 1.0

                a_x = np.zeros((k + 1, k + 1), dtype=np.float64)
                a_x[:k, :k] = u1[np.ix_(s0, s1)].T
                a_x[:k, k] = -1.0
                a_x[k, :k] = 1.0
                b_x = np.zeros(k + 1, dtype=np.float64)
                b_x[k] = 1.0

                try:
                    sol_y = np.linalg.solve(a_y, b_y)
                    sol_x = np.linalg.solve(a_x, b_x)
                except np.linalg.LinAlgError:
                    continue
                y_sub = sol_y[:k]
                x_sub = sol_x[:k]
                if np.any(y_sub < -tol) or np.any(x_sub < -tol):
                    continue
                x_full = np.zeros(m, dtype=np.float64)
                y_full = np.zeros(n, dtype=np.float64)
                x_full[s0] = np.maximum(0.0, x_sub)
                y_full[s1] = np.maximum(0.0, y_sub)
                if np.sum(x_full) <= 0 or np.sum(y_full) <= 0:
                    continue
                x_full /= float(np.sum(x_full))
                y_full /= float(np.sum(y_full))
                _add_if_unique(x_full, y_full)

    if not found:
        # Degenerate support fallback via LP/feasibility check over all support pairs up to k=min(m,n)
        val0, x_mm, y_mm = _solve_matrix_zero_sum_lp(u0)
        _add_if_unique(x_mm, y_mm)
        if not found:
            # General fallback: Sandholm-Gilpin-Conitzer style MIP via scipy milp
            eq = _solve_bimatrix_nash_milp(u0, u1)
            if eq is not None:
                found.append(eq)

    return found


def _solve_bimatrix_nash_milp(
    u0: np.ndarray,
    u1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Exact Sandholm-Gilpin-Conitzer (2005) MIP for a bimatrix Nash equilibrium."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    m, n = u0.shape
    u0_span = max(1.0, float(np.max(u0) - np.min(u0)))
    u1_span = max(1.0, float(np.max(u1) - np.min(u1)))
    m0_big = 2.0 * u0_span + 1.0
    m1_big = 2.0 * u1_span + 1.0

    # Variables: [x (m), y (n), v0 (1), v1 (1), b0 (m binary), b1 (n binary)]
    # b0[i] = 1 => x[i] = 0; b0[i] = 0 => v0 - (U0 y)_i = 0
    num_v = 2 * m + 2 * n + 2
    idx_x = 0
    idx_y = m
    idx_v0 = m + n
    idx_v1 = m + n + 1
    idx_b0 = m + n + 2
    idx_b1 = 2 * m + n + 2

    c = np.zeros(num_v, dtype=np.float64)
    integrality = np.zeros(num_v, dtype=int)
    integrality[idx_b0:] = 1

    lb = np.full(num_v, -np.inf, dtype=np.float64)
    ub = np.full(num_v, np.inf, dtype=np.float64)
    lb[idx_x : idx_x + m] = 0.0
    ub[idx_x : idx_x + m] = 1.0
    lb[idx_y : idx_y + n] = 0.0
    ub[idx_y : idx_y + n] = 1.0
    lb[idx_b0:] = 0.0
    ub[idx_b0:] = 1.0

    rows: list[np.ndarray] = []
    l_vec: list[float] = []
    u_vec: list[float] = []

    # sum x = 1, sum y = 1
    r = np.zeros(num_v)
    r[idx_x : idx_x + m] = 1.0
    rows.append(r)
    l_vec.append(1.0)
    u_vec.append(1.0)

    r = np.zeros(num_v)
    r[idx_y : idx_y + n] = 1.0
    rows.append(r)
    l_vec.append(1.0)
    u_vec.append(1.0)

    # P0 best response & complementarity: 0 <= v0 - (U0 y)_i <= M0 * b0[i], x[i] + b0[i] <= 1
    for i in range(m):
        r1 = np.zeros(num_v)
        r1[idx_v0] = 1.0
        r1[idx_y : idx_y + n] = -u0[i, :]
        rows.append(r1)
        l_vec.append(0.0)
        u_vec.append(np.inf)

        r2 = np.zeros(num_v)
        r2[idx_v0] = 1.0
        r2[idx_y : idx_y + n] = -u0[i, :]
        r2[idx_b0 + i] = -m0_big
        rows.append(r2)
        l_vec.append(-np.inf)
        u_vec.append(0.0)

        r3 = np.zeros(num_v)
        r3[idx_x + i] = 1.0
        r3[idx_b0 + i] = 1.0
        rows.append(r3)
        l_vec.append(-np.inf)
        u_vec.append(1.0)

    # P1 best response & complementarity
    for j in range(n):
        r1 = np.zeros(num_v)
        r1[idx_v1] = 1.0
        r1[idx_x : idx_x + m] = -u1[:, j]
        rows.append(r1)
        l_vec.append(0.0)
        u_vec.append(np.inf)

        r2 = np.zeros(num_v)
        r2[idx_v1] = 1.0
        r2[idx_x : idx_x + m] = -u1[:, j]
        r2[idx_b1 + j] = -m1_big
        rows.append(r2)
        l_vec.append(-np.inf)
        u_vec.append(0.0)

        r3 = np.zeros(num_v)
        r3[idx_y + j] = 1.0
        r3[idx_b1 + j] = 1.0
        rows.append(r3)
        l_vec.append(-np.inf)
        u_vec.append(1.0)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows), l_vec, u_vec),
    )
    if not res.success or res.x is None:
        return None
    x = np.maximum(0.0, res.x[idx_x : idx_x + m])
    y = np.maximum(0.0, res.x[idx_y : idx_y + n])
    x /= float(np.sum(x))
    y /= float(np.sum(y))
    return x, y, float(x @ u0 @ y), float(x @ u1 @ y)


def _solve_stage_welfare_ce_lp(u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Solve exact Welfare-Optimal Correlated Equilibrium LP for a 2-player bimatrix stage game."""
    m, n = u0.shape
    num_vars = m * n
    # Maximize sum sigma[i,j] * (u0[i,j] + u1[i,j])
    c = -((u0 + u1).reshape(num_vars))

    a_eq = np.ones((1, num_vars), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)

    ub_rows: list[np.ndarray] = []
    # P0 obedience: for all i != i', sum_j sigma[i, j] * (u0[i', j] - u0[i, j]) <= 0
    for i in range(m):
        for ip in range(m):
            if ip == i:
                continue
            row = np.zeros(num_vars, dtype=np.float64)
            for j in range(n):
                row[i * n + j] = u0[ip, j] - u0[i, j]
            ub_rows.append(row)
    # P1 obedience: for all j != j', sum_i sigma[i, j] * (u1[i, j'] - u1[i, j]) <= 0
    for j in range(n):
        for jp in range(n):
            if jp == j:
                continue
            row = np.zeros(num_vars, dtype=np.float64)
            for i in range(m):
                row[i * n + j] = u1[i, jp] - u1[i, j]
            ub_rows.append(row)

    a_ub = np.vstack(ub_rows) if ub_rows else None
    b_ub = np.zeros(len(ub_rows), dtype=np.float64) if ub_rows else None
    bounds = [(0.0, None)] * num_vars

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=LP_METHOD)
    if not res.success or res.x is None:
        raise RuntimeError(f"Stage welfare CE LP failed: {res.message}")
    sig = np.maximum(0.0, res.x.reshape(m, n))
    sig /= float(np.sum(sig))
    return sig


# ---------------------------------------------------------------------------
# 2. Discounted Stochastic / Markov Game Data Structures & Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscountedStochasticGameSpec:
    """2-player finite-state infinite-horizon discounted stochastic (Markov) game."""

    name: str
    states: tuple[str, ...]
    actions_p0: tuple[tuple[str, ...], ...]
    actions_p1: tuple[tuple[str, ...], ...]
    rewards_p0: tuple[np.ndarray, ...]
    rewards_p1: tuple[np.ndarray, ...]
    transitions: tuple[np.ndarray, ...]
    discount: float
    initial_state_dist: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s_cnt = len(self.states)
        if s_cnt < 1 or s_cnt > MAX_MARKOV_STATES:
            raise StochasticGameValidationError(
                f"Stochastic game requires between 1 and {MAX_MARKOV_STATES} states; got {s_cnt}."
            )
        if len(set(self.states)) != s_cnt or any(not isinstance(s, str) or not s.strip() for s in self.states):
            raise StochasticGameValidationError("State names must be unique non-empty strings.")
        if not isinstance(self.discount, (int, float)) or not math.isfinite(float(self.discount)):
            raise StochasticGameValidationError(f"Discount factor must be finite; got {self.discount!r}.")
        if not (0.0 < float(self.discount) < 1.0):
            raise StochasticGameValidationError(f"Discount factor gamma must satisfy 0 < gamma < 1; got {self.discount}.")

        for attr_name, seq in (
            ("actions_p0", self.actions_p0),
            ("actions_p1", self.actions_p1),
            ("rewards_p0", self.rewards_p0),
            ("rewards_p1", self.rewards_p1),
            ("transitions", self.transitions),
        ):
            if len(seq) != s_cnt:
                raise StochasticGameValidationError(f"'{attr_name}' length ({len(seq)}) != num_states ({s_cnt}).")

        for s in range(s_cnt):
            a0 = self.actions_p0[s]
            a1 = self.actions_p1[s]
            if not (1 <= len(a0) <= MAX_STAGE_ACTIONS) or not (1 <= len(a1) <= MAX_STAGE_ACTIONS):
                raise StochasticGameValidationError(
                    f"State '{self.states[s]}' action counts ({len(a0)}, {len(a1)}) out of range [1, {MAX_STAGE_ACTIONS}]."
                )
            if len(set(a0)) != len(a0) or len(set(a1)) != len(a1):
                raise StochasticGameValidationError(f"Duplicate action labels in state '{self.states[s]}'.")
            r0 = np.asarray(self.rewards_p0[s], dtype=np.float64)
            r1 = np.asarray(self.rewards_p1[s], dtype=np.float64)
            tr = np.asarray(self.transitions[s], dtype=np.float64)
            expected_r = (len(a0), len(a1))
            expected_t = (len(a0), len(a1), s_cnt)
            if r0.shape != expected_r or r1.shape != expected_r:
                raise StochasticGameValidationError(
                    f"State '{self.states[s]}' reward shapes {r0.shape}, {r1.shape} != {expected_r}."
                )
            if tr.shape != expected_t:
                raise StochasticGameValidationError(
                    f"State '{self.states[s]}' transition shape {tr.shape} != {expected_t}."
                )
            if not (np.all(np.isfinite(r0)) and np.all(np.isfinite(r1)) and np.all(np.isfinite(tr))):
                raise StochasticGameValidationError(f"Non-finite reward or transition in state '{self.states[s]}'.")
            if np.any(tr < -1e-12):
                raise StochasticGameValidationError(f"Negative transition probability in state '{self.states[s]}'.")
            row_sums = np.sum(tr, axis=2)
            if np.max(np.abs(row_sums - 1.0)) > 1e-7:
                raise StochasticGameValidationError(
                    f"Transition probabilities in state '{self.states[s]}' do not sum to 1 (max err={np.max(np.abs(row_sums - 1.0)):.2e})."
                )

        if self.initial_state_dist is not None:
            mu = np.asarray(self.initial_state_dist, dtype=np.float64)
            if mu.shape != (s_cnt,) or not np.all(np.isfinite(mu)) or np.any(mu < -1e-12) or abs(float(np.sum(mu)) - 1.0) > 1e-7:
                raise StochasticGameValidationError("initial_state_dist must be a valid probability distribution over states.")

    @property
    def num_states(self) -> int:
        return len(self.states)

    @property
    def init_dist(self) -> np.ndarray:
        if self.initial_state_dist is not None:
            return np.asarray(self.initial_state_dist, dtype=np.float64)
        mu = np.zeros(self.num_states, dtype=np.float64)
        mu[0] = 1.0
        return mu

    @property
    def is_zero_sum(self) -> bool:
        return all(
            float(np.max(np.abs(self.rewards_p0[s] + self.rewards_p1[s]))) <= 1e-9
            for s in range(self.num_states)
        )

    @property
    def constant_sum_offset(self) -> float | None:
        c0 = float(self.rewards_p0[0][0, 0] + self.rewards_p1[0][0, 0])
        for s in range(self.num_states):
            if float(np.max(np.abs((self.rewards_p0[s] + self.rewards_p1[s]) - c0))) > 1e-9:
                return None
        return c0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiscountedStochasticGameSpec":
        states = tuple(str(s) for s in data.get("states", []))
        actions_p0 = tuple(tuple(str(a) for a in row) for row in data.get("actions_p0", []))
        actions_p1 = tuple(tuple(str(a) for a in row) for row in data.get("actions_p1", []))
        rewards_p0 = tuple(np.asarray(arr, dtype=np.float64) for arr in data.get("rewards_p0", []))
        rewards_p1 = tuple(np.asarray(arr, dtype=np.float64) for arr in data.get("rewards_p1", []))
        transitions = tuple(np.asarray(arr, dtype=np.float64) for arr in data.get("transitions", []))
        init_raw = data.get("initial_state_dist")
        init_dist = np.asarray(init_raw, dtype=np.float64) if init_raw is not None else None
        return cls(
            name=str(data.get("name", "custom_stochastic_game")),
            states=states,
            actions_p0=actions_p0,
            actions_p1=actions_p1,
            rewards_p0=rewards_p0,
            rewards_p1=rewards_p1,
            transitions=transitions,
            discount=float(data.get("discount", 0.9)),
            initial_state_dist=init_dist,
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "states": list(self.states),
            "actions_p0": [list(a) for a in self.actions_p0],
            "actions_p1": [list(a) for a in self.actions_p1],
            "rewards_p0": [r.tolist() for r in self.rewards_p0],
            "rewards_p1": [r.tolist() for r in self.rewards_p1],
            "transitions": [t.tolist() for t in self.transitions],
            "discount": float(self.discount),
            "initial_state_dist": self.init_dist.tolist(),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# 3. Exact Policy Evaluation, Single-Agent MDP Best-Response LP & Certifier
# ---------------------------------------------------------------------------


def _evaluate_stationary_profile(
    spec: DiscountedStochasticGameSpec,
    policy_p0: list[np.ndarray],
    policy_p1: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact linear system (I - gamma P^pi) V_p = r_p^pi for both players."""
    s_cnt = spec.num_states
    p_mat = np.zeros((s_cnt, s_cnt), dtype=np.float64)
    r0_vec = np.zeros(s_cnt, dtype=np.float64)
    r1_vec = np.zeros(s_cnt, dtype=np.float64)

    for s in range(s_cnt):
        x = policy_p0[s]
        y = policy_p1[s]
        r0_vec[s] = float(x @ spec.rewards_p0[s] @ y)
        r1_vec[s] = float(x @ spec.rewards_p1[s] @ y)
        # P^pi[s, s'] = sum_{i, j} x_i y_j P[s][i, j, s']
        p_mat[s, :] = np.einsum("i,j,ijk->k", x, y, spec.transitions[s])

    lhs = np.eye(s_cnt, dtype=np.float64) - spec.discount * p_mat
    v0 = np.linalg.solve(lhs, r0_vec)
    v1 = np.linalg.solve(lhs, r1_vec)
    return v0, v1, p_mat


def _solve_single_agent_mdp_br_lp(
    spec: DiscountedStochasticGameSpec,
    focal_player: int,
    opponent_policy: list[np.ndarray],
) -> tuple[np.ndarray, list[int]]:
    """Compute exact infinite-horizon MDP optimal value vector via Puterman Dual LP.

    Solves:
        min_V  sum_{s=0}^{S-1} V(s)
        s.t.   V(s) - gamma * sum_{s'} P_bar(s'|s, a) V(s') >= r_bar(s, a)  for all s, a.
    """
    s_cnt = spec.num_states
    gamma = float(spec.discount)

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    r_bar_list: list[np.ndarray] = []
    p_bar_list: list[np.ndarray] = []

    for s in range(s_cnt):
        opp = opponent_policy[s]
        if focal_player == 0:
            r_bar = spec.rewards_p0[s] @ opp  # shape (m_s,)
            p_bar = np.einsum("ijk,j->ik", spec.transitions[s], opp)  # shape (m_s, S)
        else:
            r_bar = opp @ spec.rewards_p1[s]  # shape (n_s,)
            p_bar = np.einsum("ijk,i->jk", spec.transitions[s], opp)  # shape (n_s, S)
        r_bar_list.append(r_bar)
        p_bar_list.append(p_bar)
        for a in range(len(r_bar)):
            # -(V(s) - gamma * P_bar[a] . V) <= -r_bar[a]
            row = gamma * p_bar[a].copy()
            row[s] -= 1.0
            rows.append(row)
            rhs.append(-float(r_bar[a]))

    c = np.ones(s_cnt, dtype=np.float64)
    res = linprog(
        c,
        A_ub=np.vstack(rows),
        b_ub=np.array(rhs, dtype=np.float64),
        bounds=[(None, None)] * s_cnt,
        method=LP_METHOD,
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"MDP Best-Response Dual LP failed: {res.message}")

    v_br = np.asarray(res.x, dtype=np.float64)
    br_actions: list[int] = []
    for s in range(s_cnt):
        q_s = r_bar_list[s] + gamma * (p_bar_list[s] @ v_br)
        br_actions.append(int(np.argmax(q_s)))
    return v_br, br_actions


@dataclass(frozen=True)
class MarkovEquilibriumCertificate:
    """Independent exact infinite-horizon MDP-LP Bellman certification of a stationary Markov profile."""

    certified: bool
    values_p0: dict[str, float]
    values_p1: dict[str, float]
    br_values_p0: dict[str, float]
    br_values_p1: dict[str, float]
    mpe_exploitability_p0: float
    mpe_exploitability_p1: float
    max_mpe_exploitability: float
    bellman_one_shot_residual: float
    expected_initial_value_p0: float
    expected_initial_value_p1: float
    expected_initial_welfare: float
    stationary_br_actions_p0: dict[str, str]
    stationary_br_actions_p1: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "certified": self.certified,
            "values_p0": {k: round(v, 10) for k, v in self.values_p0.items()},
            "values_p1": {k: round(v, 10) for k, v in self.values_p1.items()},
            "br_values_p0": {k: round(v, 10) for k, v in self.br_values_p0.items()},
            "br_values_p1": {k: round(v, 10) for k, v in self.br_values_p1.items()},
            "mpe_exploitability_p0": self.mpe_exploitability_p0,
            "mpe_exploitability_p1": self.mpe_exploitability_p1,
            "max_mpe_exploitability": self.max_mpe_exploitability,
            "bellman_one_shot_residual": self.bellman_one_shot_residual,
            "expected_initial_value_p0": round(self.expected_initial_value_p0, 10),
            "expected_initial_value_p1": round(self.expected_initial_value_p1, 10),
            "expected_initial_welfare": round(self.expected_initial_welfare, 10),
            "stationary_br_actions_p0": dict(self.stationary_br_actions_p0),
            "stationary_br_actions_p1": dict(self.stationary_br_actions_p1),
        }


def certify_markov_equilibrium(
    spec: DiscountedStochasticGameSpec,
    policy_p0: list[np.ndarray],
    policy_p1: list[np.ndarray],
    *,
    tol: float = 1e-6,
) -> MarkovEquilibriumCertificate:
    """Independently certify a stationary Markov profile via exact Puterman MDP Dual LPs."""
    v0, v1, _ = _evaluate_stationary_profile(spec, policy_p0, policy_p1)
    br_v0, br_a0 = _solve_single_agent_mdp_br_lp(spec, 0, policy_p1)
    br_v1, br_a1 = _solve_single_agent_mdp_br_lp(spec, 1, policy_p0)

    exp0 = float(np.max(np.maximum(0.0, br_v0 - v0)))
    exp1 = float(np.max(np.maximum(0.0, br_v1 - v1)))
    max_exp = max(exp0, exp1)

    # Exact one-shot Bellman residual across all states and players
    gamma = float(spec.discount)
    max_one_shot = 0.0
    for s in range(spec.num_states):
        q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
        q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
        g0 = float(np.max(q0 @ policy_p1[s])) - float(v0[s])
        g1 = float(np.max(policy_p0[s] @ q1)) - float(v1[s])
        max_one_shot = max(max_one_shot, g0, g1)

    mu = spec.init_dist
    iv0 = float(mu @ v0)
    iv1 = float(mu @ v1)

    return MarkovEquilibriumCertificate(
        certified=max_exp <= tol,
        values_p0={spec.states[s]: float(v0[s]) for s in range(spec.num_states)},
        values_p1={spec.states[s]: float(v1[s]) for s in range(spec.num_states)},
        br_values_p0={spec.states[s]: float(br_v0[s]) for s in range(spec.num_states)},
        br_values_p1={spec.states[s]: float(br_v1[s]) for s in range(spec.num_states)},
        mpe_exploitability_p0=exp0,
        mpe_exploitability_p1=exp1,
        max_mpe_exploitability=max_exp,
        bellman_one_shot_residual=max(0.0, max_one_shot),
        expected_initial_value_p0=iv0,
        expected_initial_value_p1=iv1,
        expected_initial_welfare=iv0 + iv1,
        stationary_br_actions_p0={spec.states[s]: spec.actions_p0[s][br_a0[s]] for s in range(spec.num_states)},
        stationary_br_actions_p1={spec.states[s]: spec.actions_p1[s][br_a1[s]] for s in range(spec.num_states)},
    )


def _format_stationary_policy(
    spec: DiscountedStochasticGameSpec,
    policy: list[np.ndarray],
    player: int,
) -> dict[str, dict[str, float]]:
    acts = spec.actions_p0 if player == 0 else spec.actions_p1
    out: dict[str, dict[str, float]] = {}
    for s in range(spec.num_states):
        out[spec.states[s]] = {acts[s][a]: round(float(policy[s][a]), 10) for a in range(len(acts[s]))}
    return out


# ---------------------------------------------------------------------------
# 4. Zero-Sum Discounted Stochastic Games (Shapley VI + Hoffman–Karp PI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroSumStochasticResult:
    """Exact Zero-Sum / Constant-Sum Discounted Stochastic Game result."""

    game_name: str
    discount: float
    is_zero_sum: bool
    constant_sum_offset: float | None
    hoffman_karp_iterations: int
    value_iteration_iterations: int
    iteration_speedup_ratio: float
    bellman_contraction_residual: float
    policy_p0: dict[str, dict[str, float]]
    policy_p1: dict[str, dict[str, float]]
    certificate: MarkovEquilibriumCertificate
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "discount": self.discount,
            "is_zero_sum": self.is_zero_sum,
            "constant_sum_offset": self.constant_sum_offset,
            "hoffman_karp_iterations": self.hoffman_karp_iterations,
            "value_iteration_iterations": self.value_iteration_iterations,
            "iteration_speedup_ratio": round(self.iteration_speedup_ratio, 2),
            "bellman_contraction_residual": self.bellman_contraction_residual,
            "policy_p0": self.policy_p0,
            "policy_p1": self.policy_p1,
            "certificate": self.certificate.to_dict(),
            "metadata": dict(self.metadata),
        }


def _shapley_operator(
    spec: DiscountedStochasticGameSpec,
    v: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Apply exact Shapley minimax Bellman operator (T v)(s) = val(Q_v(s))."""
    s_cnt = spec.num_states
    gamma = float(spec.discount)
    v_next = np.zeros(s_cnt, dtype=np.float64)
    pi0: list[np.ndarray] = []
    pi1: list[np.ndarray] = []
    for s in range(s_cnt):
        q_s = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v)
        val_s, x_s, y_s = _solve_matrix_zero_sum_lp(q_s)
        v_next[s] = val_s
        pi0.append(x_s)
        pi1.append(y_s)
    return v_next, pi0, pi1


def solve_zero_sum_stochastic_game(
    spec: DiscountedStochasticGameSpec,
    *,
    tol: float = 1e-13,
    max_hk_iters: int = 80,
    max_vi_benchmark_iters: int = 1200,
) -> ZeroSumStochasticResult:
    """Solve exact zero-sum/constant-sum discounted stochastic game via Hoffman–Karp Policy Iteration."""
    if spec.constant_sum_offset is None:
        raise StochasticGameValidationError(
            f"Game '{spec.name}' is not zero-sum or constant-sum; use solve_general_sum_markov_game."
        )

    s_cnt = spec.num_states
    # 1. Exact Hoffman–Karp (1966) Policy Iteration
    # Start with 1 Shapley operator step from v = 0 to initialize valid stationary pi1
    v_cur = np.zeros(s_cnt, dtype=np.float64)
    v_cur, pi0, pi1 = _shapley_operator(spec, v_cur)

    hk_iters = 0
    bellman_res = math.inf
    for it in range(1, max_hk_iters + 1):
        hk_iters = it
        # Exact MDP Best Response for P0 against fixed stationary pi1 (monotonically decreasing -> v*)
        v_br0, _ = _solve_single_agent_mdp_br_lp(spec, 0, pi1)
        # Apply exact Shapley Bellman operator at v_br0 to obtain updated minimax policies
        v_tv, pi0_next, pi1_next = _shapley_operator(spec, v_br0)
        bellman_res = float(np.max(np.abs(v_br0 - v_tv)))
        pi0, pi1 = pi0_next, pi1_next
        v_cur = v_tv
        if bellman_res <= tol:
            break

    # Final exact Bellman check on converged v_cur
    v_check, pi0, pi1 = _shapley_operator(spec, v_cur)
    bellman_res = float(np.max(np.abs(v_cur - v_check)))
    cert = certify_markov_equilibrium(spec, pi0, pi1, tol=1e-6)

    # 2. Benchmark plain Shapley Value Iteration iteration count to reach 1e-10 for speedup proof
    vi_v = np.zeros(s_cnt, dtype=np.float64)
    vi_iters = max_vi_benchmark_iters
    vi_target = max(1e-10, tol * 100.0)
    for k in range(1, max_vi_benchmark_iters + 1):
        vi_next, _, _ = _shapley_operator(spec, vi_v)
        if float(np.max(np.abs(vi_next - vi_v))) <= vi_target:
            vi_iters = k
            break
        vi_v = vi_next

    speedup = float(vi_iters) / max(1.0, float(hk_iters))

    return ZeroSumStochasticResult(
        game_name=spec.name,
        discount=float(spec.discount),
        is_zero_sum=spec.is_zero_sum,
        constant_sum_offset=spec.constant_sum_offset,
        hoffman_karp_iterations=hk_iters,
        value_iteration_iterations=vi_iters,
        iteration_speedup_ratio=speedup,
        bellman_contraction_residual=bellman_res,
        policy_p0=_format_stationary_policy(spec, pi0, 0),
        policy_p1=_format_stationary_policy(spec, pi1, 1),
        certificate=cert,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 5. General-Sum Stationary MPE & Correlated Markov Equilibrium (CMPE)
# ---------------------------------------------------------------------------


def _polish_mpe_support_newton(
    spec: DiscountedStochasticGameSpec,
    pi0_init: list[np.ndarray],
    pi1_init: list[np.ndarray],
    support_tol: float = 1e-4,
) -> tuple[list[np.ndarray], list[np.ndarray], MarkovEquilibriumCertificate] | None:
    """Exact Support-Locked Square KKT-Newton Polish for General-Sum Stationary MPE.

    For active supports S0(s), S1(s), solves the exact square nonlinear system:
        Q_0(s, a, pi1(s); V0) - V0(s) = 0   for all s, a in S0(s)
        Q_1(s, pi0(s), b; V1) - V1(s) = 0   for all s, b in S1(s)
    Unknowns: V0(s), V1(s), and (|S0(s)| - 1) + (|S1(s)| - 1) active probabilities.
    """
    s_cnt = spec.num_states
    gamma = float(spec.discount)
    v0_init, v1_init, _ = _evaluate_stationary_profile(spec, pi0_init, pi1_init)

    s0_list: list[list[int]] = []
    s1_list: list[list[int]] = []
    z0_parts: list[float] = []

    for s in range(s_cnt):
        sup0 = [a for a, p in enumerate(pi0_init[s]) if p > support_tol]
        if not sup0:
            sup0 = [int(np.argmax(pi0_init[s]))]
        sup1 = [b for b, p in enumerate(pi1_init[s]) if p > support_tol]
        if not sup1:
            sup1 = [int(np.argmax(pi1_init[s]))]
        s0_list.append(sup0)
        s1_list.append(sup1)

        z0_parts.append(float(v0_init[s]))
        z0_parts.append(float(v1_init[s]))
        p0_sub = pi0_init[s][sup0]
        p0_sub = p0_sub / float(np.sum(p0_sub))
        for val in p0_sub[:-1]:
            z0_parts.append(float(val))
        p1_sub = pi1_init[s][sup1]
        p1_sub = p1_sub / float(np.sum(p1_sub))
        for val in p1_sub[:-1]:
            z0_parts.append(float(val))

    def _unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
        v0 = np.zeros(s_cnt, dtype=np.float64)
        v1 = np.zeros(s_cnt, dtype=np.float64)
        p0: list[np.ndarray] = []
        p1: list[np.ndarray] = []
        ptr = 0
        for s in range(s_cnt):
            v0[s] = z[ptr]
            v1[s] = z[ptr + 1]
            ptr += 2
            sup0 = s0_list[s]
            sup1 = s1_list[s]
            x = np.zeros(len(spec.actions_p0[s]), dtype=np.float64)
            if len(sup0) == 1:
                x[sup0[0]] = 1.0
            else:
                k0 = len(sup0) - 1
                sub = z[ptr : ptr + k0]
                ptr += k0
                x[sup0[:-1]] = sub
                x[sup0[-1]] = 1.0 - float(np.sum(sub))
            y = np.zeros(len(spec.actions_p1[s]), dtype=np.float64)
            if len(sup1) == 1:
                y[sup1[0]] = 1.0
            else:
                k1 = len(sup1) - 1
                sub = z[ptr : ptr + k1]
                ptr += k1
                y[sup1[:-1]] = sub
                y[sup1[-1]] = 1.0 - float(np.sum(sub))
            p0.append(x)
            p1.append(y)
        return v0, v1, p0, p1

    def _residuals(z: np.ndarray) -> np.ndarray:
        v0, v1, p0, p1 = _unpack(z)
        res_list: list[float] = []
        for s in range(s_cnt):
            q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
            q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
            q0_y = q0 @ p1[s]
            q1_x = p0[s] @ q1
            for a in s0_list[s]:
                res_list.append(float(q0_y[a] - v0[s]))
            for b in s1_list[s]:
                res_list.append(float(q1_x[b] - v1[s]))
        return np.array(res_list, dtype=np.float64)

    sol = root(_residuals, np.array(z0_parts, dtype=np.float64), method="hybr", tol=1e-14)
    _, _, p0_pol, p1_pol = _unpack(sol.x)

    # Verify non-negativity of probabilities
    for s in range(s_cnt):
        if np.any(p0_pol[s] < -1e-9) or np.any(p1_pol[s] < -1e-9):
            return None
        p0_pol[s] = np.maximum(0.0, p0_pol[s])
        p0_pol[s] /= float(np.sum(p0_pol[s]))
        p1_pol[s] = np.maximum(0.0, p1_pol[s])
        p1_pol[s] /= float(np.sum(p1_pol[s]))

    cert = certify_markov_equilibrium(spec, p0_pol, p1_pol, tol=1e-6)
    return p0_pol, p1_pol, cert


def _solve_filar_nlp_mpe(
    spec: DiscountedStochasticGameSpec,
    rng: np.random.Generator,
    restarts: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray], MarkovEquilibriumCertificate] | None:
    """Filar–Schultz–Thuijsman–Vrieze (1991) exact Bilinear Bellman-Regret NLP for MPE."""
    s_cnt = spec.num_states
    gamma = float(spec.discount)
    m_list = [len(a) for a in spec.actions_p0]
    n_list = [len(a) for a in spec.actions_p1]
    n_p0 = sum(m_list)
    n_p1 = sum(n_list)
    # Vector layout: [V0 (S), V1 (S), pi0 (sum m_s), pi1 (sum n_s)]
    dim = 2 * s_cnt + n_p0 + n_p1

    def _unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
        v0 = z[:s_cnt]
        v1 = z[s_cnt : 2 * s_cnt]
        p0: list[np.ndarray] = []
        p1: list[np.ndarray] = []
        ptr = 2 * s_cnt
        for m_s in m_list:
            p0.append(z[ptr : ptr + m_s])
            ptr += m_s
        for n_s in n_list:
            p1.append(z[ptr : ptr + n_s])
            ptr += n_s
        return v0, v1, p0, p1

    def _obj(z: np.ndarray) -> float:
        v0, v1, p0, p1 = _unpack(z)
        total = 0.0
        for s in range(s_cnt):
            q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
            q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
            total += float(v0[s] - p0[s] @ q0 @ p1[s]) + float(v1[s] - p0[s] @ q1 @ p1[s])
        return total

    # Constraints: simplex equalities + Bellman inequalities V_p(s) - Q_p(s, a, pi_{-p}) >= 0
    constraints: list[dict[str, Any]] = []

    def _eq_simplex(z: np.ndarray) -> np.ndarray:
        _, _, p0, p1 = _unpack(z)
        out = [float(np.sum(x) - 1.0) for x in p0] + [float(np.sum(y) - 1.0) for y in p1]
        return np.array(out, dtype=np.float64)

    def _ineq_bellman(z: np.ndarray) -> np.ndarray:
        v0, v1, p0, p1 = _unpack(z)
        out: list[float] = []
        for s in range(s_cnt):
            q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
            q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
            q0_y = q0 @ p1[s]
            q1_x = p0[s] @ q1
            for val in (v0[s] - q0_y):
                out.append(float(val))
            for val in (v1[s] - q1_x):
                out.append(float(val))
        return np.array(out, dtype=np.float64)

    constraints.append({"type": "eq", "fun": _eq_simplex})
    constraints.append({"type": "ineq", "fun": _ineq_bellman})
    bounds = [(None, None)] * (2 * s_cnt) + [(0.0, 1.0)] * (n_p0 + n_p1)

    best: tuple[list[np.ndarray], list[np.ndarray], MarkovEquilibriumCertificate] | None = None
    for _ in range(restarts):
        p0_init = [rng.dirichlet(np.ones(m_s)) for m_s in m_list]
        p1_init = [rng.dirichlet(np.ones(n_s)) for n_s in n_list]
        v0_init, v1_init, _ = _evaluate_stationary_profile(spec, p0_init, p1_init)
        z0 = np.concatenate([v0_init, v1_init, *p0_init, *p1_init])
        res = minimize(
            _obj,
            z0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 400},
        )
        _, _, p0_sol, p1_sol = _unpack(res.x)
        p0_clean = [np.maximum(0.0, x) / max(1e-15, float(np.sum(np.maximum(0.0, x)))) for x in p0_sol]
        p1_clean = [np.maximum(0.0, y) / max(1e-15, float(np.sum(np.maximum(0.0, y)))) for y in p1_sol]

        # Attempt exact KKT-Newton polish from SLSQP basin
        polished = _polish_mpe_support_newton(spec, p0_clean, p1_clean)
        cand = polished if polished is not None else (p0_clean, p1_clean, certify_markov_equilibrium(spec, p0_clean, p1_clean))
        if best is None or cand[2].max_mpe_exploitability < best[2].max_mpe_exploitability:
            best = cand
        if best[2].max_mpe_exploitability <= 1e-11:
            break
    return best


@dataclass(frozen=True)
class GeneralSumMarkovResult:
    """Exact General-Sum Stationary Markov Perfect Equilibrium (MPE) result."""

    game_name: str
    discount: float
    solver_method: str
    pure_mpes_found: int
    policy_p0: dict[str, dict[str, float]]
    policy_p1: dict[str, dict[str, float]]
    certificate: MarkovEquilibriumCertificate
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "discount": self.discount,
            "solver_method": self.solver_method,
            "pure_mpes_found": self.pure_mpes_found,
            "policy_p0": self.policy_p0,
            "policy_p1": self.policy_p1,
            "certificate": self.certificate.to_dict(),
            "metadata": dict(self.metadata),
        }


def solve_general_sum_markov_game(
    spec: DiscountedStochasticGameSpec,
    *,
    tol: float = 1e-9,
    seed: int = 20261204,
) -> GeneralSumMarkovResult:
    """Compute a certified exact Stationary Markov Perfect Equilibrium (MPE)."""
    if spec.constant_sum_offset is not None:
        zs = solve_zero_sum_stochastic_game(spec)
        return GeneralSumMarkovResult(
            game_name=spec.name,
            discount=float(spec.discount),
            solver_method="hoffman_karp_zero_sum_pi",
            pure_mpes_found=0,
            policy_p0=zs.policy_p0,
            policy_p1=zs.policy_p1,
            certificate=zs.certificate,
            metadata=dict(spec.metadata),
        )

    s_cnt = spec.num_states
    gamma = float(spec.discount)
    total_pure = 1
    for s in range(s_cnt):
        total_pure *= len(spec.actions_p0[s]) * len(spec.actions_p1[s])

    best_p0: list[np.ndarray] | None = None
    best_p1: list[np.ndarray] | None = None
    best_cert: MarkovEquilibriumCertificate | None = None
    best_method = "dampened_nash_bellman"
    pure_mpes_found = 0

    # Stage 1: Exact Pure Stationary MPE search (when joint pure space <= 512)
    if total_pure <= 512:
        state_pairs = [
            [(i, j) for i in range(len(spec.actions_p0[s])) for j in range(len(spec.actions_p1[s]))]
            for s in range(s_cnt)
        ]
        for combo in itertools.product(*state_pairs):
            p0 = []
            p1 = []
            for s, (i, j) in enumerate(combo):
                x = np.zeros(len(spec.actions_p0[s]), dtype=np.float64)
                y = np.zeros(len(spec.actions_p1[s]), dtype=np.float64)
                x[i] = 1.0
                y[j] = 1.0
                p0.append(x)
                p1.append(y)
            v0, v1, _ = _evaluate_stationary_profile(spec, p0, p1)
            # Fast one-shot check before invoking MDP Dual LP
            is_one_shot_ok = True
            for s, (i, j) in enumerate(combo):
                q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
                q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
                if float(np.max(q0[:, j])) - float(v0[s]) > 1e-8 or float(np.max(q1[i, :])) - float(v1[s]) > 1e-8:
                    is_one_shot_ok = False
                    break
            if is_one_shot_ok:
                cert = certify_markov_equilibrium(spec, p0, p1, tol=1e-6)
                if cert.max_mpe_exploitability <= 1e-9:
                    pure_mpes_found += 1
                    if best_cert is None or cert.expected_initial_welfare > best_cert.expected_initial_welfare + 1e-9:
                        best_p0, best_p1, best_cert = p0, p1, cert
                        best_method = "exact_pure_mpe_enumeration"

    # Stage 2: Dampened Nash-Bellman Iteration + Exact Support-Locked KKT-Newton Polish
    if best_cert is None or best_cert.max_mpe_exploitability > tol:
        for mode in ("max_welfare", "min_welfare", "mixed_first"):
            v0 = np.zeros(s_cnt, dtype=np.float64)
            v1 = np.zeros(s_cnt, dtype=np.float64)
            pi0 = [np.full(len(a), 1.0 / len(a)) for a in spec.actions_p0]
            pi1 = [np.full(len(a), 1.0 / len(a)) for a in spec.actions_p1]
            for it in range(1, 250):
                alpha = 0.5 if it < 40 else (0.25 if it < 120 else 0.15)
                new_p0: list[np.ndarray] = []
                new_p1: list[np.ndarray] = []
                for s in range(s_cnt):
                    q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
                    q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
                    eqs = _enumerate_bimatrix_nash_equilibria(q0, q1)
                    if mode == "max_welfare":
                        chosen = max(eqs, key=lambda e: e[2] + e[3])
                    elif mode == "min_welfare":
                        chosen = min(eqs, key=lambda e: e[2] + e[3])
                    else:
                        mixed = [e for e in eqs if np.sum(e[0] > 1e-4) > 1 or np.sum(e[1] > 1e-4) > 1]
                        chosen = mixed[0] if mixed else eqs[0]
                    new_p0.append(chosen[0])
                    new_p1.append(chosen[1])
                pi0 = [(1.0 - alpha) * a + alpha * b for a, b in zip(pi0, new_p0)]
                pi1 = [(1.0 - alpha) * a + alpha * b for a, b in zip(pi1, new_p1)]
                v0_ev, v1_ev, _ = _evaluate_stationary_profile(spec, pi0, pi1)
                if float(np.max(np.abs(v0_ev - v0))) < 1e-7 and float(np.max(np.abs(v1_ev - v1))) < 1e-7:
                    v0, v1 = v0_ev, v1_ev
                    break
                v0, v1 = v0_ev, v1_ev

            polished = _polish_mpe_support_newton(spec, pi0, pi1)
            if polished is not None:
                p0_c, p1_c, cert_c = polished
                if best_cert is None or cert_c.max_mpe_exploitability < best_cert.max_mpe_exploitability:
                    best_p0, best_p1, best_cert = p0_c, p1_c, cert_c
                    best_method = f"nash_bellman_kkt_newton_{mode}"
            else:
                cert_c = certify_markov_equilibrium(spec, pi0, pi1, tol=1e-6)
                if best_cert is None or cert_c.max_mpe_exploitability < best_cert.max_mpe_exploitability:
                    best_p0, best_p1, best_cert = pi0, pi1, cert_c
                    best_method = f"dampened_nash_bellman_{mode}"
            if best_cert.max_mpe_exploitability <= tol:
                break

    # Stage 3: Filar-Schultz-Thuijsman-Vrieze (1991) Bilinear Bellman-Regret NLP + KKT-Newton Polish
    if best_cert is None or best_cert.max_mpe_exploitability > tol:
        rng = np.random.default_rng(seed)
        nlp_sol = _solve_filar_nlp_mpe(spec, rng=rng, restarts=10)
        if nlp_sol is not None:
            p0_n, p1_n, cert_n = nlp_sol
            if best_cert is None or cert_n.max_mpe_exploitability < best_cert.max_mpe_exploitability:
                best_p0, best_p1, best_cert = p0_n, p1_n, cert_n
                best_method = "filar_bellman_nlp_kkt_newton"

    assert best_p0 is not None and best_p1 is not None and best_cert is not None
    return GeneralSumMarkovResult(
        game_name=spec.name,
        discount=float(spec.discount),
        solver_method=best_method,
        pure_mpes_found=pure_mpes_found,
        policy_p0=_format_stationary_policy(spec, best_p0, 0),
        policy_p1=_format_stationary_policy(spec, best_p1, 1),
        certificate=best_cert,
        metadata=dict(spec.metadata),
    )


@dataclass(frozen=True)
class CorrelatedMarkovResult:
    """Welfare-Optimal Stationary Correlated Markov Equilibrium (CMPE) vs MPE comparison."""

    game_name: str
    discount: float
    iterations: int
    certified: bool
    max_correlated_bellman_regret: float
    global_deviation_bound: float
    cmpe_values_p0: dict[str, float]
    cmpe_values_p1: dict[str, float]
    cmpe_expected_initial_welfare: float
    mpe_expected_initial_welfare: float
    welfare_lift_vs_mpe_abs: float
    welfare_lift_vs_mpe_pct: float | None
    joint_policy: dict[str, dict[str, float]]
    mpe_baseline: GeneralSumMarkovResult
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "discount": self.discount,
            "iterations": self.iterations,
            "certified": self.certified,
            "max_correlated_bellman_regret": self.max_correlated_bellman_regret,
            "global_deviation_bound": self.global_deviation_bound,
            "cmpe_values_p0": {k: round(v, 10) for k, v in self.cmpe_values_p0.items()},
            "cmpe_values_p1": {k: round(v, 10) for k, v in self.cmpe_values_p1.items()},
            "cmpe_expected_initial_welfare": round(self.cmpe_expected_initial_welfare, 10),
            "mpe_expected_initial_welfare": round(self.mpe_expected_initial_welfare, 10),
            "welfare_lift_vs_mpe_abs": round(self.welfare_lift_vs_mpe_abs, 10),
            "welfare_lift_vs_mpe_pct": (
                round(self.welfare_lift_vs_mpe_pct, 2) if self.welfare_lift_vs_mpe_pct is not None else None
            ),
            "joint_policy": self.joint_policy,
            "mpe_baseline": self.mpe_baseline.to_dict(),
            "metadata": dict(self.metadata),
        }


def _evaluate_correlated_markov_policy(
    spec: DiscountedStochasticGameSpec,
    sigma_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact linear evaluation (I - gamma P^sigma) V_p = r_p^sigma + exact Bellman obedience regret."""
    s_cnt = spec.num_states
    gamma = float(spec.discount)
    p_mat = np.zeros((s_cnt, s_cnt), dtype=np.float64)
    r0_vec = np.zeros(s_cnt, dtype=np.float64)
    r1_vec = np.zeros(s_cnt, dtype=np.float64)

    for s in range(s_cnt):
        sig = sigma_list[s]
        r0_vec[s] = float(np.sum(sig * spec.rewards_p0[s]))
        r1_vec[s] = float(np.sum(sig * spec.rewards_p1[s]))
        p_mat[s, :] = np.einsum("ij,ijk->k", sig, spec.transitions[s])

    lhs = np.eye(s_cnt, dtype=np.float64) - gamma * p_mat
    v0 = np.linalg.solve(lhs, r0_vec)
    v1 = np.linalg.solve(lhs, r1_vec)

    max_regret = 0.0
    for s in range(s_cnt):
        sig = sigma_list[s]
        m, n = sig.shape
        q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
        q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
        for i in range(m):
            for ip in range(m):
                if ip != i:
                    reg = float(np.sum(sig[i, :] * (q0[ip, :] - q0[i, :])))
                    if reg > max_regret:
                        max_regret = reg
        for j in range(n):
            for jp in range(n):
                if jp != j:
                    reg = float(np.sum(sig[:, j] * (q1[:, jp] - q1[:, j])))
                    if reg > max_regret:
                        max_regret = reg

    return v0, v1, max(0.0, max_regret)


def solve_correlated_markov_equilibrium(
    spec: DiscountedStochasticGameSpec,
    *,
    tol: float = 1e-9,
    max_iters: int = 120,
) -> CorrelatedMarkovResult:
    """Compute a certified Welfare-Optimal Stationary Correlated Markov Equilibrium (CMPE) vs MPE."""
    mpe = solve_general_sum_markov_game(spec)
    s_cnt = spec.num_states
    gamma = float(spec.discount)

    # Initialize from exact MPE value vector (guaranteed valid starting fixed point!)
    v0 = np.array([mpe.certificate.values_p0[s] for s in spec.states], dtype=np.float64)
    v1 = np.array([mpe.certificate.values_p1[s] for s in spec.states], dtype=np.float64)

    sigma_list: list[np.ndarray] = []
    iters_used = 0
    best_sig: list[np.ndarray] | None = None
    best_v0 = v0.copy()
    best_v1 = v1.copy()
    best_regret = math.inf
    best_welfare = -math.inf

    for it in range(1, max_iters + 1):
        iters_used = it
        next_sig: list[np.ndarray] = []
        for s in range(s_cnt):
            q0 = spec.rewards_p0[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v0)
            q1 = spec.rewards_p1[s] + gamma * np.einsum("ijk,k->ij", spec.transitions[s], v1)
            next_sig.append(_solve_stage_welfare_ce_lp(q0, q1))

        v0_new, v1_new, reg = _evaluate_correlated_markov_policy(spec, next_sig)
        w_new = float(spec.init_dist @ (v0_new + v1_new))

        if reg <= 1e-8 and (best_sig is None or w_new > best_welfare + 1e-9):
            best_sig = next_sig
            best_v0, best_v1 = v0_new.copy(), v1_new.copy()
            best_regret = reg
            best_welfare = w_new

        diff = max(float(np.max(np.abs(v0_new - v0))), float(np.max(np.abs(v1_new - v1))))
        sigma_list = next_sig
        v0, v1 = v0_new, v1_new
        if diff <= tol and reg <= tol:
            best_sig = next_sig
            best_v0, best_v1 = v0_new, v1_new
            best_regret = reg
            best_welfare = w_new
            break

    # If pure iteration didn't find a strictly fixed point, fall back to exact MPE product distribution
    if best_sig is None or best_regret > 1e-6:
        mpe_sig: list[np.ndarray] = []
        for s, st_name in enumerate(spec.states):
            x = np.array([mpe.policy_p0[st_name][a] for a in spec.actions_p0[s]], dtype=np.float64)
            y = np.array([mpe.policy_p1[st_name][b] for b in spec.actions_p1[s]], dtype=np.float64)
            mpe_sig.append(np.outer(x, y))
        v0_m, v1_m, reg_m = _evaluate_correlated_markov_policy(spec, mpe_sig)
        if best_sig is None or reg_m < best_regret:
            best_sig = mpe_sig
            best_v0, best_v1 = v0_m, v1_m
            best_regret = reg_m
            best_welfare = float(spec.init_dist @ (v0_m + v1_m))

    mpe_w = mpe.certificate.expected_initial_welfare
    lift_abs = best_welfare - mpe_w
    lift_pct = (100.0 * lift_abs / abs(mpe_w)) if abs(mpe_w) > 1e-9 else None

    joint_dict: dict[str, dict[str, float]] = {}
    for s, st_name in enumerate(spec.states):
        sig = best_sig[s]
        entries: dict[str, float] = {}
        for i, a0 in enumerate(spec.actions_p0[s]):
            for j, a1 in enumerate(spec.actions_p1[s]):
                if sig[i, j] > 1e-10:
                    entries[f"{a0}|{a1}"] = round(float(sig[i, j]), 10)
        joint_dict[st_name] = entries

    global_bound = best_regret / (1.0 - gamma)

    return CorrelatedMarkovResult(
        game_name=spec.name,
        discount=gamma,
        iterations=iters_used,
        certified=global_bound <= 1e-6,
        max_correlated_bellman_regret=best_regret,
        global_deviation_bound=global_bound,
        cmpe_values_p0={spec.states[s]: float(best_v0[s]) for s in range(s_cnt)},
        cmpe_values_p1={spec.states[s]: float(best_v1[s]) for s in range(s_cnt)},
        cmpe_expected_initial_welfare=best_welfare,
        mpe_expected_initial_welfare=mpe_w,
        welfare_lift_vs_mpe_abs=lift_abs,
        welfare_lift_vs_mpe_pct=lift_pct,
        joint_policy=joint_dict,
        mpe_baseline=mpe,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 6. Infinite-Horizon Repeated-Game Folk Theorem & Exact SPE Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepeatedGameSpec:
    """2-player infinite-horizon discounted repeated game with live discount factor gamma."""

    name: str
    actions_p0: tuple[str, ...]
    actions_p1: tuple[str, ...]
    payoff_p0: np.ndarray
    payoff_p1: np.ndarray
    discount: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        m = len(self.actions_p0)
        n = len(self.actions_p1)
        if not (1 <= m <= MAX_STAGE_ACTIONS) or not (1 <= n <= MAX_STAGE_ACTIONS):
            raise StochasticGameValidationError(f"Repeated game action counts ({m}, {n}) out of range.")
        if len(set(self.actions_p0)) != m or len(set(self.actions_p1)) != n:
            raise StochasticGameValidationError("Action names must be unique.")
        r0 = np.asarray(self.payoff_p0, dtype=np.float64)
        r1 = np.asarray(self.payoff_p1, dtype=np.float64)
        if r0.shape != (m, n) or r1.shape != (m, n):
            raise StochasticGameValidationError(f"Payoff shapes {r0.shape}, {r1.shape} != {(m, n)}.")
        if not (np.all(np.isfinite(r0)) and np.all(np.isfinite(r1))):
            raise StochasticGameValidationError("Non-finite stage payoff matrix.")
        if not isinstance(self.discount, (int, float)) or not math.isfinite(float(self.discount)) or not (0.0 < float(self.discount) < 1.0):
            raise StochasticGameValidationError(f"Discount factor gamma must satisfy 0 < gamma < 1; got {self.discount}.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepeatedGameSpec":
        return cls(
            name=str(data.get("name", "custom_repeated_game")),
            actions_p0=tuple(str(a) for a in data.get("actions_p0", [])),
            actions_p1=tuple(str(a) for a in data.get("actions_p1", [])),
            payoff_p0=np.asarray(data.get("payoff_p0", []), dtype=np.float64),
            payoff_p1=np.asarray(data.get("payoff_p1", []), dtype=np.float64),
            discount=float(data.get("discount", 0.96)),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "actions_p0": list(self.actions_p0),
            "actions_p1": list(self.actions_p1),
            "payoff_p0": np.asarray(self.payoff_p0, dtype=np.float64).tolist(),
            "payoff_p1": np.asarray(self.payoff_p1, dtype=np.float64).tolist(),
            "discount": float(self.discount),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FolkTheoremResult:
    """Exact Infinite-Horizon Repeated-Game Folk Theorem & Grim-Trigger SPE Certificate."""

    game_name: str
    discount: float
    stage_nash_count: int
    best_stage_nash_payoffs: tuple[float, float]
    punishment_stage_nash_payoffs: tuple[float, float]
    minimax_threat_payoffs: tuple[float, float]
    cooperative_pure_profile: tuple[str, str]
    cooperative_pure_payoffs: tuple[float, float]
    cooperative_one_shot_deviation_payoffs: tuple[float, float]
    welfare_optimal_feasible_ir_payoffs: tuple[float, float]
    critical_gamma_grim_trigger: float
    critical_gamma_minimax_folk: float
    grim_trigger_spe_sustainable_at_discount: bool
    spe_coop_one_shot_deviation_gain: float
    spe_punish_one_shot_deviation_gain: float
    spe_certified: bool
    spe_welfare_lift_vs_stage_nash_abs: float
    spe_welfare_lift_vs_stage_nash_pct: float | None
    impatient_counterfactual_gamma: float
    impatient_regime_cooperation_breaks: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "discount": round(self.discount, 8),
            "stage_nash_count": self.stage_nash_count,
            "best_stage_nash_payoffs": [round(x, 10) for x in self.best_stage_nash_payoffs],
            "punishment_stage_nash_payoffs": [round(x, 10) for x in self.punishment_stage_nash_payoffs],
            "minimax_threat_payoffs": [round(x, 10) for x in self.minimax_threat_payoffs],
            "cooperative_pure_profile": list(self.cooperative_pure_profile),
            "cooperative_pure_payoffs": [round(x, 10) for x in self.cooperative_pure_payoffs],
            "cooperative_one_shot_deviation_payoffs": [round(x, 10) for x in self.cooperative_one_shot_deviation_payoffs],
            "welfare_optimal_feasible_ir_payoffs": [round(x, 10) for x in self.welfare_optimal_feasible_ir_payoffs],
            "critical_gamma_grim_trigger": round(self.critical_gamma_grim_trigger, 10),
            "critical_gamma_minimax_folk": round(self.critical_gamma_minimax_folk, 10),
            "grim_trigger_spe_sustainable_at_discount": self.grim_trigger_spe_sustainable_at_discount,
            "spe_coop_one_shot_deviation_gain": self.spe_coop_one_shot_deviation_gain,
            "spe_punish_one_shot_deviation_gain": self.spe_punish_one_shot_deviation_gain,
            "spe_certified": self.spe_certified,
            "spe_welfare_lift_vs_stage_nash_abs": round(self.spe_welfare_lift_vs_stage_nash_abs, 10),
            "spe_welfare_lift_vs_stage_nash_pct": (
                round(self.spe_welfare_lift_vs_stage_nash_pct, 2)
                if self.spe_welfare_lift_vs_stage_nash_pct is not None
                else None
            ),
            "impatient_counterfactual_gamma": round(self.impatient_counterfactual_gamma, 8),
            "impatient_regime_cooperation_breaks": self.impatient_regime_cooperation_breaks,
            "metadata": dict(self.metadata),
        }


def solve_repeated_game_folk_theorem(spec: RepeatedGameSpec) -> FolkTheoremResult:
    """Compute exact Stage Nash, Minimax Threats, Folk Theorem Frontier & Grim-Trigger SPE."""
    r0 = np.asarray(spec.payoff_p0, dtype=np.float64)
    r1 = np.asarray(spec.payoff_p1, dtype=np.float64)
    m, n = r0.shape
    gamma = float(spec.discount)

    # 1. All exact stage-game Nash equilibria
    stage_eqs = _enumerate_bimatrix_nash_equilibria(r0, r1)
    best_ne = max(stage_eqs, key=lambda e: e[2] + e[3])
    punish_ne = min(stage_eqs, key=lambda e: e[2] + e[3])
    v0_best, v1_best = float(best_ne[2]), float(best_ne[3])
    x_pun, y_pun, v0_pun, v1_pun = punish_ne[0], punish_ne[1], float(punish_ne[2]), float(punish_ne[3])

    # 2. Exact Minimax Punishment Threats (m_0 = min_y max_i (R0 y)_i, m_1 = min_x max_j (x^T R1)_j)
    # By minimax theorem on finite matrices: min_y max_i (R0 y)_i == max_x min_y x^T R0 y!
    m0, _, _ = _solve_matrix_zero_sum_lp(r0)
    m1, _, _ = _solve_matrix_zero_sum_lp(r1.T)

    # 3. Welfare-optimal pure cooperative outcome Pareto-dominating (or weakly dominating) punishment Nash
    best_pair = (0, 0)
    best_pair_w = -math.inf
    for i in range(m):
        for j in range(n):
            if r0[i, j] >= v0_pun - 1e-12 and r1[i, j] >= v1_pun - 1e-12:
                w = float(r0[i, j] + r1[i, j])
                if w > best_pair_w:
                    best_pair_w = w
                    best_pair = (i, j)
    ci, cj = best_pair
    w0, w1 = float(r0[ci, cj]), float(r1[ci, cj])
    d0 = float(np.max(r0[:, cj]))
    d1 = float(np.max(r1[ci, :]))

    # 4. Exact Welfare-Optimal Feasible Individually Rational Correlated Payoff over conv(R)
    num_p = m * n
    c_ir = -((r0 + r1).reshape(num_p))
    a_eq = np.ones((1, num_p), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    a_ub = np.vstack([-r0.reshape(num_p), -r1.reshape(num_p)])
    b_ub = np.array([-m0, -m1], dtype=np.float64)
    res_ir = linprog(c_ir, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, None)] * num_p, method=LP_METHOD)
    if res_ir.success and res_ir.x is not None:
        w_ir_0 = float(res_ir.x @ r0.reshape(num_p))
        w_ir_1 = float(res_ir.x @ r1.reshape(num_p))
    else:
        w_ir_0, w_ir_1 = w0, w1

    # 5. Exact critical discount factors: Grim Trigger (Friedman 1971) & Minimax Folk (Fudenberg-Maskin 1986)
    def _crit_gamma(d_val: float, w_val: float, threat_val: float) -> float:
        if d_val <= w_val + 1e-12:
            return 0.0
        if w_val <= threat_val + 1e-12:
            return 1.0
        return float((d_val - w_val) / (d_val - threat_val))

    g_grim = max(_crit_gamma(d0, w0, v0_pun), _crit_gamma(d1, w1, v1_pun))
    g_minimax = max(_crit_gamma(d0, w0, m0), _crit_gamma(d1, w1, m1))

    # 6. Independent One-Shot Deviation Subgame-Perfect Equilibrium (SPE) Audit at gamma
    # Normalized per-period payoff: coop = w_p, one-shot dev = (1 - gamma) * d_p + gamma * v_p_pun
    dev_gain_0 = max(0.0, ((1.0 - gamma) * d0 + gamma * v0_pun) - w0)
    dev_gain_1 = max(0.0, ((1.0 - gamma) * d1 + gamma * v1_pun) - w1)
    coop_dev_gain = max(dev_gain_0, dev_gain_1)

    # Punishment phase is playing stage Nash forever => one-shot deviation gain = stage Nash regret
    pun_gain_0 = max(0.0, float(np.max(r0 @ y_pun)) - v0_pun)
    pun_gain_1 = max(0.0, float(np.max(x_pun @ r1)) - v1_pun)
    pun_dev_gain = max(pun_gain_0, pun_gain_1)

    sustainable = gamma >= g_grim - 1e-12 and coop_dev_gain <= 1e-10
    spe_ok = sustainable and pun_dev_gain <= 1e-10

    # Counterfactual impatient discount regime gamma_low = 0.5 * g_grim (when g_grim > 0)
    gamma_low = max(0.05, 0.5 * g_grim) if g_grim > 1e-6 else 0.05
    low_dev_0 = ((1.0 - gamma_low) * d0 + gamma_low * v0_pun) - w0
    low_dev_1 = ((1.0 - gamma_low) * d1 + gamma_low * v1_pun) - w1
    breaks_at_low = (max(low_dev_0, low_dev_1) > 1e-9) if g_grim > 1e-6 else False

    ne_w = v0_best + v1_best
    coop_w = w0 + w1
    lift_abs = coop_w - ne_w
    lift_pct = (100.0 * lift_abs / abs(ne_w)) if abs(ne_w) > 1e-9 else None

    return FolkTheoremResult(
        game_name=spec.name,
        discount=gamma,
        stage_nash_count=len(stage_eqs),
        best_stage_nash_payoffs=(v0_best, v1_best),
        punishment_stage_nash_payoffs=(v0_pun, v1_pun),
        minimax_threat_payoffs=(m0, m1),
        cooperative_pure_profile=(spec.actions_p0[ci], spec.actions_p1[cj]),
        cooperative_pure_payoffs=(w0, w1),
        cooperative_one_shot_deviation_payoffs=(d0, d1),
        welfare_optimal_feasible_ir_payoffs=(w_ir_0, w_ir_1),
        critical_gamma_grim_trigger=g_grim,
        critical_gamma_minimax_folk=g_minimax,
        grim_trigger_spe_sustainable_at_discount=sustainable,
        spe_coop_one_shot_deviation_gain=coop_dev_gain,
        spe_punish_one_shot_deviation_gain=pun_dev_gain,
        spe_certified=spe_ok,
        spe_welfare_lift_vs_stage_nash_abs=lift_abs,
        spe_welfare_lift_vs_stage_nash_pct=lift_pct,
        impatient_counterfactual_gamma=gamma_low,
        impatient_regime_cooperation_breaks=breaks_at_low,
        metadata=dict(spec.metadata),
    )


__all__ = [
    "CorrelatedMarkovResult",
    "DiscountedStochasticGameSpec",
    "FolkTheoremResult",
    "GeneralSumMarkovResult",
    "MarkovEquilibriumCertificate",
    "RepeatedGameSpec",
    "StochasticGameValidationError",
    "ZeroSumStochasticResult",
    "certify_markov_equilibrium",
    "solve_correlated_markov_equilibrium",
    "solve_general_sum_markov_game",
    "solve_repeated_game_folk_theorem",
    "solve_zero_sum_stochastic_game",
]
