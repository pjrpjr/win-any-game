r"""Exact Principal-Agent Contract Theory, Moral Hazard & Adverse Selection / Non-Linear Screening Kernel.

Implements provably exact solvers and independent optimality / duality / IC-IR certifiers for:

1. **Hidden-Action Moral Hazard & Algorithmic Contract Design
   (`Holmström 1979`; `Grossman–Hart 1983`; `Dütting–Roughgarden–Talgam-Cohen 2019` EC Best Paper)**:
   - Solves exact Min-Cost-Per-Action Limited-Liability LPs over every candidate action $a_i$ to find
     the globally optimal Second-Best General Contract ($t_j \ge 0$), Optimal Monotone Contract
     ($t_{\pi(1)} \le \dots \le t_{\pi(m)}$ preventing output sabotage), and exact Optimal Linear Contract
     ($t_j = \alpha^* r_j$) via exact upper-envelope breakpoints.
   - Independently certifies via LP strong duality: (i) Zero LP primal-dual optimality gap,
     (ii) Exact IC regret ($0.0$) across all $n$ actions, (iii) Exact IR and Limited Liability,
     (iv) Exact 4-tier profit hierarchy $V^{\text{FB}} \ge V^{\text{Opt}} \ge V^{\text{Mono}} \ge V^{\text{Linear}}$,
     and (v) the celebrated **Dütting–Roughgarden–Talgam-Cohen (2019)** tight linear approximation
     bound $V^{\text{Opt}} / V^{\text{Linear}} \le n$.

2. **Multi-Agent Team Moral Hazard & Budget-Breaking Impossibility
   (`Holmström 1982`; `Babaioff–Feldman–Nisan 2006`; `Dütting–Ezra–Feldman–Kesselheim 2023`)**:
   - Exact $2^K$ combinatorial equilibrium search over all working subsets $S \subseteq [K]$ for
     $K$-agent team production with private binary effort $e_k \in \{0, 1\}$, costs $c_k$, and
     monotone success probabilities $p(S)$.
   - Computes exact minimum Nash-implementable limited-liability bonus shares $t_k^*(S) = c_k / \Delta_k(S)$,
     globally optimal Principal-mediated team contract $(S^*, t^*)$, exact Best Budget-Balanced Partnership,
     and constructive certification of **Holmström (1982) Budget-Breaking Impossibility** (no budget-balanced
     sharing rule can implement First-Best team effort in Nash equilibrium whenever $\sum_{k \in S^{\text{FB}}} t_k^* > R$).

3. **Hidden-Information Adverse Selection & Non-Linear Screening Menu Design
   (`Mussa–Rosen 1978`; `Baron–Myerson 1982`; `Maskin–Riley 1984`)**:
   - Exact discrete PAVA-Ironed Virtual Valuation optimal non-linear menu $(q_t^*, p_t^*)$ under
     strictly convex quadratic production cost $C(q) = \frac{1}{2}\kappa q^2 + c_0 q$, **independently
     double-certified** against a direct unconstrained $T \times T$ global IC/IR Convex QP!
   - Certifies all 4 foundational Adverse Selection theorems: (i) **No Distortion at the Top**
     ($q_T^{\text{SB}} = q_T^{\text{FB}}$), (ii) **Downward Distortion Below the Top** ($q_t^{\text{SB}} \le q_t^{\text{FB}}$),
     (iii) **Zero Information Rent at the Bottom** ($u_1^{\text{SB}} = u_{\min}$), (iv) **Zero Global $T^2$ IC Regret**
     and strict profit domination over optimal Single-Tier Posted Pricing ($V^{\text{FB}} \ge V^{\text{SB}} \ge V^{\text{Posted}}$).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize

MAX_CONTRACT_ACTIONS = 32
MAX_CONTRACT_OUTCOMES = 64
MAX_TEAM_AGENTS = 10
MAX_SCREENING_TYPES = 32
LP_METHOD = "highs"


class ContractTheoryValidationError(ValueError):
    """Raised when a moral-hazard, team-agency, or screening menu specification is invalid."""


# ---------------------------------------------------------------------------
# 1. Hidden-Action Moral Hazard (Grossman–Hart 1983; DRTC 2019)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoralHazardContractSpec:
    """Single-agent hidden-action Principal-Agent contract problem with Limited Liability."""

    name: str
    actions: tuple[str, ...]
    costs: np.ndarray  # shape (n,), finite, >= 0
    outcomes: tuple[str, ...]
    rewards: np.ndarray  # shape (m,), finite, >= 0
    distributions: np.ndarray  # shape (n, m), row-stochastic
    reservation_utility: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.actions)
        m = len(self.outcomes)
        if not (2 <= n <= MAX_CONTRACT_ACTIONS):
            raise ContractTheoryValidationError(
                f"Moral hazard problem requires between 2 and {MAX_CONTRACT_ACTIONS} actions; got {n}."
            )
        if not (2 <= m <= MAX_CONTRACT_OUTCOMES):
            raise ContractTheoryValidationError(
                f"Moral hazard problem requires between 2 and {MAX_CONTRACT_OUTCOMES} outcomes; got {m}."
            )
        if len(set(self.actions)) != n or any(not isinstance(a, str) or not a.strip() for a in self.actions):
            raise ContractTheoryValidationError("Action names must be unique non-empty strings.")
        if len(set(self.outcomes)) != m or any(not isinstance(o, str) or not o.strip() for o in self.outcomes):
            raise ContractTheoryValidationError("Outcome names must be unique non-empty strings.")

        c = np.asarray(self.costs, dtype=np.float64)
        r = np.asarray(self.rewards, dtype=np.float64)
        f = np.asarray(self.distributions, dtype=np.float64)
        u0 = float(self.reservation_utility)

        if c.shape != (n,) or not np.all(np.isfinite(c)) or np.any(c < 0.0):
            raise ContractTheoryValidationError("Action costs must be finite and non-negative.")
        if r.shape != (m,) or not np.all(np.isfinite(r)) or np.any(r < 0.0):
            raise ContractTheoryValidationError("Outcome rewards must be finite and non-negative.")
        if f.shape != (n, m) or not np.all(np.isfinite(f)) or np.any(f < -1e-12):
            raise ContractTheoryValidationError("Outcome distributions must be finite and non-negative.")
        f = np.maximum(0.0, f)
        row_sums = np.sum(f, axis=1)
        if np.any(np.abs(row_sums - 1.0) > 1e-6):
            raise ContractTheoryValidationError(
                f"Each action's outcome distribution must sum to 1.0; got row sums {row_sums.tolist()}."
            )
        f = f / row_sums[:, None]
        if not math.isfinite(u0) or u0 < 0.0:
            raise ContractTheoryValidationError("reservation_utility must be finite and non-negative.")

        object.__setattr__(self, "costs", c)
        object.__setattr__(self, "rewards", r)
        object.__setattr__(self, "distributions", f)
        object.__setattr__(self, "reservation_utility", u0)

    @property
    def num_actions(self) -> int:
        return len(self.actions)

    @property
    def num_outcomes(self) -> int:
        return len(self.outcomes)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MoralHazardContractSpec":
        return cls(
            name=str(data.get("name", "custom_moral_hazard")),
            actions=tuple(str(x) for x in data.get("actions", [])),
            costs=np.asarray(data.get("costs", []), dtype=np.float64),
            outcomes=tuple(str(x) for x in data.get("outcomes", [])),
            rewards=np.asarray(data.get("rewards", []), dtype=np.float64),
            distributions=np.asarray(data.get("distributions", []), dtype=np.float64),
            reservation_utility=float(data.get("reservation_utility", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "actions": list(self.actions),
            "costs": self.costs.tolist(),
            "outcomes": list(self.outcomes),
            "rewards": self.rewards.tolist(),
            "distributions": self.distributions.tolist(),
            "reservation_utility": float(self.reservation_utility),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ContractSolutionSummary:
    """Verified contract payment schedule & Principal/Agent payoffs for one contract class."""

    contract_class: str
    implemented_action: str
    implemented_action_idx: int
    transfers: dict[str, float]
    expected_reward: float
    expected_payment: float
    principal_profit: float
    agent_utility: float
    agent_ic_regret: float
    agent_ir_violation: float
    limited_liability_violation: float
    lp_primal_dual_gap: float
    linear_share_alpha: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "contract_class": self.contract_class,
            "implemented_action": self.implemented_action,
            "implemented_action_idx": self.implemented_action_idx,
            "transfers": {k: round(v, 10) for k, v in self.transfers.items()},
            "expected_reward": round(self.expected_reward, 10),
            "expected_payment": round(self.expected_payment, 10),
            "principal_profit": round(self.principal_profit, 10),
            "agent_utility": round(self.agent_utility, 10),
            "agent_ic_regret": self.agent_ic_regret,
            "agent_ir_violation": self.agent_ir_violation,
            "limited_liability_violation": self.limited_liability_violation,
            "lp_primal_dual_gap": self.lp_primal_dual_gap,
        }
        if self.linear_share_alpha is not None:
            out["linear_share_alpha"] = round(self.linear_share_alpha, 10)
        return out


@dataclass(frozen=True)
class MoralHazardContractReport:
    """Complete Principal-Agent Moral Hazard Report certifying the 4-tier contract hierarchy & DRTC bound."""

    problem_name: str
    num_actions: int
    num_outcomes: int
    first_best_action: str
    first_best_welfare: float
    optimal_general_contract: ContractSolutionSummary
    optimal_monotone_contract: ContractSolutionSummary
    optimal_linear_contract: ContractSolutionSummary
    agency_cost_vs_first_best: float
    nonlinear_lift_vs_linear_pct: float
    opt_to_linear_ratio: float
    drtc_linear_approx_bound_n: int
    drtc_bound_verified: bool
    hierarchy_verified: bool
    certified: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "num_actions": self.num_actions,
            "num_outcomes": self.num_outcomes,
            "first_best_action": self.first_best_action,
            "first_best_welfare": round(self.first_best_welfare, 10),
            "optimal_general_contract": self.optimal_general_contract.to_dict(),
            "optimal_monotone_contract": self.optimal_monotone_contract.to_dict(),
            "optimal_linear_contract": self.optimal_linear_contract.to_dict(),
            "agency_cost_vs_first_best": round(self.agency_cost_vs_first_best, 10),
            "nonlinear_lift_vs_linear_pct": round(self.nonlinear_lift_vs_linear_pct, 4),
            "opt_to_linear_ratio": round(self.opt_to_linear_ratio, 10),
            "drtc_linear_approx_bound_n": self.drtc_linear_approx_bound_n,
            "drtc_bound_verified": self.drtc_bound_verified,
            "hierarchy_verified": self.hierarchy_verified,
            "certified": self.certified,
            "metadata": dict(self.metadata),
        }


def _evaluate_contract(
    spec: MoralHazardContractSpec,
    action_idx: int,
    t: np.ndarray,
    contract_class: str,
    lp_dual_gap: float = 0.0,
    linear_alpha: float | None = None,
) -> ContractSolutionSummary:
    f = spec.distributions
    c = spec.costs
    r = spec.rewards
    exp_rewards = f @ r
    agent_utils = f @ t - c
    chosen_u = float(agent_utils[action_idx])
    best_u = float(np.max(agent_utils))
    ic_regret = max(0.0, best_u - chosen_u)
    ir_viol = max(0.0, spec.reservation_utility - chosen_u)
    ll_viol = max(0.0, float(-np.min(t)))
    exp_pay = float(f[action_idx] @ t)
    exp_rew = float(exp_rewards[action_idx])
    return ContractSolutionSummary(
        contract_class=contract_class,
        implemented_action=spec.actions[action_idx],
        implemented_action_idx=action_idx,
        transfers={spec.outcomes[j]: float(t[j]) for j in range(spec.num_outcomes)},
        expected_reward=exp_rew,
        expected_payment=exp_pay,
        principal_profit=exp_rew - exp_pay,
        agent_utility=chosen_u,
        agent_ic_regret=ic_regret,
        agent_ir_violation=ir_viol,
        limited_liability_violation=ll_viol,
        lp_primal_dual_gap=lp_dual_gap,
        linear_share_alpha=linear_alpha,
    )


def _solve_min_cost_action_lp(
    spec: MoralHazardContractSpec,
    action_idx: int,
    monotone: bool = False,
) -> tuple[np.ndarray, float] | None:
    """Solve Grossman–Hart (1983) min-cost Limited-Liability LP for implementing ``action_idx``."""
    n = spec.num_actions
    m = spec.num_outcomes
    f = spec.distributions
    c = spec.costs

    c_obj = f[action_idx].copy()
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    # IC: (F_k - F_i) @ t <= c_k - c_i  for all k != i
    for k in range(n):
        if k == action_idx:
            continue
        ub_rows.append(f[k] - f[action_idx])
        ub_rhs.append(float(c[k] - c[action_idx]))

    # IR: -F_i @ t <= -(c_i + u_min)
    ub_rows.append(-f[action_idx])
    ub_rhs.append(-float(c[action_idx] + spec.reservation_utility))

    if monotone:
        order = np.argsort(spec.rewards, kind="mergesort")
        for s in range(m - 1):
            row = np.zeros(m, dtype=np.float64)
            row[int(order[s])] = 1.0
            row[int(order[s + 1])] = -1.0
            ub_rows.append(row)
            ub_rhs.append(0.0)

    a_ub = np.vstack(ub_rows)
    b_ub = np.array(ub_rhs, dtype=np.float64)
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=[(0.0, None)] * m, method=LP_METHOD)
    if not res.success or res.x is None:
        return None
    t_sol = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
    primal_val = float(c_obj @ t_sol)
    # Dual certificate from HiGHS marginals (for A_ub @ x <= b_ub, dual y <= 0, dual obj = y @ b_ub)
    dual_gap = 0.0
    if hasattr(res, "ineqlin") and res.ineqlin is not None and res.ineqlin.marginals is not None:
        y_dual = np.asarray(res.ineqlin.marginals, dtype=np.float64)
        dual_obj = float(y_dual @ b_ub)
        dual_gap = abs(primal_val - dual_obj)
    return t_sol, dual_gap


def _solve_optimal_linear_contract(spec: MoralHazardContractSpec) -> ContractSolutionSummary:
    """Exact optimal linear contract t_j = alpha * r_j via exact upper-envelope breakpoints (DRTC 2019)."""
    n = spec.num_actions
    exp_r = spec.distributions @ spec.rewards
    c = spec.costs
    u_min = spec.reservation_utility

    # Candidate critical shares alpha in [0, 1]
    alphas: list[float] = [0.0, 1.0]
    for i in range(n):
        if exp_r[i] > 1e-14 and (c[i] + u_min) > 0.0:
            a_ir = (c[i] + u_min) / exp_r[i]
            if 0.0 <= a_ir <= 1.0:
                alphas.append(float(a_ir))
        for k in range(n):
            if exp_r[i] > exp_r[k] + 1e-14:
                a_cross = (c[i] - c[k]) / (exp_r[i] - exp_r[k])
                if 0.0 <= a_cross <= 1.0:
                    alphas.append(float(a_cross))

    best_summary: ContractSolutionSummary | None = None
    best_profit = -1e18

    for alpha in sorted(set(alphas)):
        utils = alpha * exp_r - c
        max_u = float(np.max(utils))
        if max_u < u_min - 1e-12:
            continue
        # Agent breaks IC ties in Principal's favor (standard Stackelberg tie-breaking in contract theory)
        tied = [i for i in range(n) if utils[i] >= max_u - 1e-12]
        chosen_i = max(tied, key=lambda idx: (float((1.0 - alpha) * exp_r[idx]), float(exp_r[idx])))
        prof = float((1.0 - alpha) * exp_r[chosen_i])
        if prof > best_profit + 1e-13 or (
            abs(prof - best_profit) <= 1e-13
            and best_summary is not None
            and alpha < (best_summary.linear_share_alpha or 1.0)
        ):
            best_profit = prof
            best_summary = _evaluate_contract(
                spec,
                chosen_i,
                alpha * spec.rewards,
                contract_class="optimal_linear",
                lp_dual_gap=0.0,
                linear_alpha=alpha,
            )

    if best_summary is None:
        raise ContractTheoryValidationError(
            "No individually rational linear contract exists for the given reservation utility."
        )
    return best_summary


def solve_moral_hazard_contract(spec: MoralHazardContractSpec) -> MoralHazardContractReport:
    """Solve exact First-Best, General Optimal, Monotone Optimal & Linear Optimal Moral Hazard Contracts."""
    exp_r = spec.distributions @ spec.rewards
    fb_welfares = exp_r - spec.costs - spec.reservation_utility
    fb_idx = int(np.argmax(fb_welfares))
    fb_val = float(fb_welfares[fb_idx])

    def _best_over_actions(monotone: bool, label: str) -> ContractSolutionSummary:
        best: ContractSolutionSummary | None = None
        for i in range(spec.num_actions):
            solved = _solve_min_cost_action_lp(spec, i, monotone=monotone)
            if solved is None:
                continue
            t_sol, d_gap = solved
            cand = _evaluate_contract(spec, i, t_sol, contract_class=label, lp_dual_gap=d_gap)
            if best is None or cand.principal_profit > best.principal_profit + 1e-12 or (
                abs(cand.principal_profit - best.principal_profit) <= 1e-12
                and cand.expected_reward > best.expected_reward + 1e-12
            ):
                best = cand
        if best is None:
            raise ContractTheoryValidationError(f"No feasible '{label}' contract exists for '{spec.name}'.")
        return best

    opt_gen = _best_over_actions(monotone=False, label="optimal_general_ll")
    opt_mono = _best_over_actions(monotone=True, label="optimal_monotone_ll")
    opt_lin = _solve_optimal_linear_contract(spec)

    # Verify monotone ordering on opt_mono
    order = np.argsort(spec.rewards, kind="mergesort")
    mono_t = [opt_mono.transfers[spec.outcomes[int(idx)]] for idx in order]
    mono_ok = all(mono_t[s] <= mono_t[s + 1] + 1e-10 for s in range(len(mono_t) - 1))

    hierarchy_ok = (
        fb_val + 1e-9 >= opt_gen.principal_profit
        and opt_gen.principal_profit + 1e-9 >= opt_mono.principal_profit
        and opt_mono.principal_profit + 1e-9 >= opt_lin.principal_profit
    )

    if opt_lin.principal_profit > 1e-12:
        ratio = opt_gen.principal_profit / opt_lin.principal_profit
        lift_pct = ((opt_gen.principal_profit - opt_lin.principal_profit) / opt_lin.principal_profit) * 100.0
        drtc_ok = ratio <= float(spec.num_actions) + 1e-9
    else:
        ratio = 1.0 if opt_gen.principal_profit <= 1e-12 else float("inf")
        lift_pct = 0.0
        drtc_ok = opt_gen.principal_profit <= 1e-12

    all_contracts = (opt_gen, opt_mono, opt_lin)
    certified = (
        hierarchy_ok
        and mono_ok
        and drtc_ok
        and all(
            c.agent_ic_regret <= 1e-10
            and c.agent_ir_violation <= 1e-10
            and c.limited_liability_violation <= 1e-12
            and c.lp_primal_dual_gap <= 1e-9
            for c in all_contracts
        )
    )

    return MoralHazardContractReport(
        problem_name=spec.name,
        num_actions=spec.num_actions,
        num_outcomes=spec.num_outcomes,
        first_best_action=spec.actions[fb_idx],
        first_best_welfare=fb_val,
        optimal_general_contract=opt_gen,
        optimal_monotone_contract=opt_mono,
        optimal_linear_contract=opt_lin,
        agency_cost_vs_first_best=max(0.0, fb_val - opt_gen.principal_profit),
        nonlinear_lift_vs_linear_pct=lift_pct,
        opt_to_linear_ratio=ratio,
        drtc_linear_approx_bound_n=spec.num_actions,
        drtc_bound_verified=drtc_ok,
        hierarchy_verified=hierarchy_ok,
        certified=certified,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Agent Team Moral Hazard & Holmström (1982) Budget-Breaking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeamMoralHazardSpec:
    """Multi-agent binary-effort team production problem (Holmström 1982; Babaioff–Feldman–Nisan 2006)."""

    name: str
    agents: tuple[str, ...]
    effort_costs: np.ndarray  # shape (K,), strictly positive
    project_reward: float  # R > 0
    success_probs: dict[int, float]  # bitmask S in [0, 2^K - 1] -> p(S) in [0, 1]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        k = len(self.agents)
        if not (2 <= k <= MAX_TEAM_AGENTS):
            raise ContractTheoryValidationError(
                f"Team moral hazard requires between 2 and {MAX_TEAM_AGENTS} agents; got {k}."
            )
        if len(set(self.agents)) != k or any(not isinstance(a, str) or not a.strip() for a in self.agents):
            raise ContractTheoryValidationError("Agent names must be unique non-empty strings.")
        costs = np.asarray(self.effort_costs, dtype=np.float64)
        if costs.shape != (k,) or not np.all(np.isfinite(costs)) or np.any(costs <= 0.0):
            raise ContractTheoryValidationError("Agent effort costs must be finite and strictly positive.")
        if not isinstance(self.project_reward, (int, float)) or not math.isfinite(float(self.project_reward)) or float(self.project_reward) <= 0.0:
            raise ContractTheoryValidationError("project_reward must be finite and strictly positive.")

        n_masks = 1 << k
        norm_probs: dict[int, float] = {}
        for mask in range(n_masks):
            if mask not in self.success_probs:
                raise ContractTheoryValidationError(f"success_probs missing bitmask {mask} for K={k} agents.")
            p = float(self.success_probs[mask])
            if not math.isfinite(p) or p < -1e-12 or p > 1.0 + 1e-12:
                raise ContractTheoryValidationError(f"success_probs[{mask}]={p} must lie in [0, 1].")
            norm_probs[mask] = max(0.0, min(1.0, p))

        # Verify monotonicity: adding a working agent cannot decrease project success probability
        for mask in range(n_masks):
            for i in range(k):
                if not (mask & (1 << i)):
                    sup = mask | (1 << i)
                    if norm_probs[sup] + 1e-12 < norm_probs[mask]:
                        raise ContractTheoryValidationError(
                            f"success_probs violates monotonicity: p({sup})={norm_probs[sup]} < p({mask})={norm_probs[mask]}."
                        )

        object.__setattr__(self, "effort_costs", costs)
        object.__setattr__(self, "project_reward", float(self.project_reward))
        object.__setattr__(self, "success_probs", norm_probs)

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeamMoralHazardSpec":
        raw_sp = data.get("success_probs", {})
        agents = tuple(str(x) for x in data.get("agents", []))
        sp: dict[int, float] = {}
        if isinstance(raw_sp, dict):
            for key, val in raw_sp.items():
                if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
                    sp[int(key)] = float(val)
                else:
                    # Support comma-separated agent names like "A,B" or ""
                    names = [tok.strip() for tok in str(key).split(",") if tok.strip()]
                    mask = 0
                    for nm in names:
                        if nm not in agents:
                            raise ContractTheoryValidationError(f"Unknown agent '{nm}' in success_probs key '{key}'.")
                        mask |= 1 << agents.index(nm)
                    sp[mask] = float(val)
        return cls(
            name=str(data.get("name", "custom_team_moral_hazard")),
            agents=agents,
            effort_costs=np.asarray(data.get("effort_costs", []), dtype=np.float64),
            project_reward=float(data.get("project_reward", 1.0)),
            success_probs=sp,
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "agents": list(self.agents),
            "effort_costs": self.effort_costs.tolist(),
            "project_reward": float(self.project_reward),
            "success_probs": {str(k): v for k, v in self.success_probs.items()},
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TeamMoralHazardReport:
    """Exact Multi-Agent Team Moral Hazard & Holmström (1982) Budget-Breaking Certificate."""

    problem_name: str
    num_agents: int
    first_best_working_agents: tuple[str, ...]
    first_best_success_prob: float
    first_best_social_welfare: float
    first_best_min_nash_bonus_sum: float | None
    holmstrom_budget_balance_impossible_for_fb: bool
    optimal_principal_working_agents: tuple[str, ...]
    optimal_principal_bonuses: dict[str, float]
    optimal_principal_total_bonus_on_success: float
    optimal_principal_success_prob: float
    optimal_principal_profit: float
    optimal_principal_social_welfare: float
    best_budget_balanced_working_agents: tuple[str, ...]
    best_budget_balanced_social_welfare: float
    max_agent_nash_deviation_gain: float
    certified: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "num_agents": self.num_agents,
            "first_best_working_agents": list(self.first_best_working_agents),
            "first_best_success_prob": round(self.first_best_success_prob, 10),
            "first_best_social_welfare": round(self.first_best_social_welfare, 10),
            "first_best_min_nash_bonus_sum": (
                round(self.first_best_min_nash_bonus_sum, 10)
                if self.first_best_min_nash_bonus_sum is not None
                else None
            ),
            "holmstrom_budget_balance_impossible_for_fb": self.holmstrom_budget_balance_impossible_for_fb,
            "optimal_principal_working_agents": list(self.optimal_principal_working_agents),
            "optimal_principal_bonuses": {k: round(v, 10) for k, v in self.optimal_principal_bonuses.items()},
            "optimal_principal_total_bonus_on_success": round(self.optimal_principal_total_bonus_on_success, 10),
            "optimal_principal_success_prob": round(self.optimal_principal_success_prob, 10),
            "optimal_principal_profit": round(self.optimal_principal_profit, 10),
            "optimal_principal_social_welfare": round(self.optimal_principal_social_welfare, 10),
            "best_budget_balanced_working_agents": list(self.best_budget_balanced_working_agents),
            "best_budget_balanced_social_welfare": round(self.best_budget_balanced_social_welfare, 10),
            "max_agent_nash_deviation_gain": self.max_agent_nash_deviation_gain,
            "certified": self.certified,
            "metadata": dict(self.metadata),
        }


def solve_team_moral_hazard(spec: TeamMoralHazardSpec) -> TeamMoralHazardReport:
    """Solve exact 2^K Team Moral Hazard & certify Holmström (1982) Budget-Breaking Impossibility."""
    k = spec.num_agents
    r = spec.project_reward
    c = spec.effort_costs
    sp = spec.success_probs
    n_masks = 1 << k

    def _mask_to_names(mask: int) -> tuple[str, ...]:
        return tuple(spec.agents[i] for i in range(k) if mask & (1 << i))

    def _min_bonuses_for_mask(mask: int) -> np.ndarray | None:
        bonuses = np.zeros(k, dtype=np.float64)
        p_s = sp[mask]
        for i in range(k):
            if mask & (1 << i):
                delta_i = p_s - sp[mask ^ (1 << i)]
                if delta_i <= 1e-14:
                    return None
                bonuses[i] = float(c[i] / delta_i)
        return bonuses

    # 1. First-Best effort subset
    fb_mask = 0
    fb_welfare = -1e18
    for mask in range(n_masks):
        cost_sum = sum(float(c[i]) for i in range(k) if mask & (1 << i))
        w = sp[mask] * r - cost_sum
        if w > fb_welfare + 1e-12:
            fb_welfare = w
            fb_mask = mask

    fb_bonuses = _min_bonuses_for_mask(fb_mask)
    fb_bonus_sum = float(np.sum(fb_bonuses)) if fb_bonuses is not None else None
    # Holmström (1982): budget-balanced partnership (sum t_i <= R with limited liability) cannot implement FB!
    holmstrom_impossible = fb_bonuses is None or (fb_bonus_sum is not None and fb_bonus_sum > r + 1e-10)

    # 2. Globally optimal Principal-mediated contract & best budget-balanced partnership over all 2^K subsets
    opt_mask = 0
    opt_bonuses = np.zeros(k, dtype=np.float64)
    opt_profit = sp[0] * r

    bb_mask = 0
    bb_welfare = sp[0] * r

    for mask in range(n_masks):
        bonuses = _min_bonuses_for_mask(mask)
        if bonuses is None:
            continue
        tot_b = float(np.sum(bonuses))
        prof = sp[mask] * (r - tot_b)
        cost_sum = sum(float(c[i]) for i in range(k) if mask & (1 << i))
        welf = sp[mask] * r - cost_sum

        if prof > opt_profit + 1e-12 or (abs(prof - opt_profit) <= 1e-12 and welf > (sp[opt_mask] * r - sum(float(c[i]) for i in range(k) if opt_mask & (1 << i))) + 1e-12):
            opt_profit = prof
            opt_mask = mask
            opt_bonuses = bonuses

        # Budget-balanced partnership feasible iff sum_i t_i*(S) <= R
        if tot_b <= r + 1e-10 and welf > bb_welfare + 1e-12:
            bb_welfare = welf
            bb_mask = mask

    # 3. Independent Nash-equilibrium deviation verification under opt_bonuses at opt_mask
    max_nash_dev = 0.0
    p_opt = sp[opt_mask]
    for i in range(k):
        working = bool(opt_mask & (1 << i))
        u_cur = p_opt * opt_bonuses[i] - (float(c[i]) if working else 0.0)
        alt_mask = opt_mask ^ (1 << i)
        u_alt = sp[alt_mask] * opt_bonuses[i] - (0.0 if working else float(c[i]))
        dev = max(0.0, u_alt - u_cur)
        if dev > max_nash_dev:
            max_nash_dev = dev

    opt_cost_sum = sum(float(c[i]) for i in range(k) if opt_mask & (1 << i))
    opt_welfare = p_opt * r - opt_cost_sum

    certified = (
        max_nash_dev <= 1e-11
        and float(np.min(opt_bonuses)) >= -1e-12
        and opt_profit <= fb_welfare + 1e-9
        and bb_welfare <= fb_welfare + 1e-9
    )

    return TeamMoralHazardReport(
        problem_name=spec.name,
        num_agents=k,
        first_best_working_agents=_mask_to_names(fb_mask),
        first_best_success_prob=sp[fb_mask],
        first_best_social_welfare=fb_welfare,
        first_best_min_nash_bonus_sum=fb_bonus_sum,
        holmstrom_budget_balance_impossible_for_fb=holmstrom_impossible,
        optimal_principal_working_agents=_mask_to_names(opt_mask),
        optimal_principal_bonuses={spec.agents[i]: float(opt_bonuses[i]) for i in range(k)},
        optimal_principal_total_bonus_on_success=float(np.sum(opt_bonuses)),
        optimal_principal_success_prob=p_opt,
        optimal_principal_profit=opt_profit,
        optimal_principal_social_welfare=opt_welfare,
        best_budget_balanced_working_agents=_mask_to_names(bb_mask),
        best_budget_balanced_social_welfare=bb_welfare,
        max_agent_nash_deviation_gain=max_nash_dev,
        certified=certified,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 3. Hidden-Information Adverse Selection & Non-Linear Screening Menu
#    (Mussa–Rosen 1978; Baron–Myerson 1982; Maskin–Riley 1984)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScreeningMenuSpec:
    """Adverse Selection Non-Linear Screening problem with quadratic cost C(q) = 0.5*kappa*q^2 + c0*q."""

    name: str
    type_names: tuple[str, ...]
    thetas: np.ndarray  # strictly increasing marginal valuations, shape (T,)
    prior: np.ndarray  # strictly positive probabilities summing to 1, shape (T,)
    cost_quadratic: float  # kappa > 0
    cost_linear: float = 0.0  # c0 >= 0
    q_max: float | None = None
    reservation_utility: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        t_cnt = len(self.type_names)
        if not (2 <= t_cnt <= MAX_SCREENING_TYPES):
            raise ContractTheoryValidationError(
                f"Screening menu requires between 2 and {MAX_SCREENING_TYPES} buyer types; got {t_cnt}."
            )
        if len(set(self.type_names)) != t_cnt or any(not isinstance(x, str) or not x.strip() for x in self.type_names):
            raise ContractTheoryValidationError("Type names must be unique non-empty strings.")
        th = np.asarray(self.thetas, dtype=np.float64)
        pr = np.asarray(self.prior, dtype=np.float64)
        if th.shape != (t_cnt,) or not np.all(np.isfinite(th)) or np.any(th <= 0.0):
            raise ContractTheoryValidationError("thetas must be finite and strictly positive.")
        if np.any(np.diff(th) <= 1e-12):
            raise ContractTheoryValidationError("thetas must be strictly increasing (theta_1 < theta_2 < ... < theta_T).")
        if pr.shape != (t_cnt,) or not np.all(np.isfinite(pr)) or np.any(pr <= 0.0):
            raise ContractTheoryValidationError("prior must be finite and strictly positive.")
        if abs(float(np.sum(pr)) - 1.0) > 1e-6:
            raise ContractTheoryValidationError(f"prior must sum to 1.0; got {float(np.sum(pr))}.")
        pr = pr / float(np.sum(pr))

        kappa = float(self.cost_quadratic)
        c0 = float(self.cost_linear)
        u0 = float(self.reservation_utility)
        if not math.isfinite(kappa) or kappa <= 0.0:
            raise ContractTheoryValidationError("cost_quadratic (kappa) must be finite and strictly positive.")
        if not math.isfinite(c0) or c0 < 0.0:
            raise ContractTheoryValidationError("cost_linear (c0) must be finite and non-negative.")
        if not math.isfinite(u0) or u0 < 0.0:
            raise ContractTheoryValidationError("reservation_utility must be finite and non-negative.")
        if self.q_max is not None:
            qm = float(self.q_max)
            if not math.isfinite(qm) or qm <= 0.0:
                raise ContractTheoryValidationError("q_max must be finite and strictly positive if provided.")
            object.__setattr__(self, "q_max", qm)

        object.__setattr__(self, "thetas", th)
        object.__setattr__(self, "prior", pr)
        object.__setattr__(self, "cost_quadratic", kappa)
        object.__setattr__(self, "cost_linear", c0)
        object.__setattr__(self, "reservation_utility", u0)

    @property
    def num_types(self) -> int:
        return len(self.type_names)

    def cost(self, q: float | np.ndarray) -> float | np.ndarray:
        return 0.5 * self.cost_quadratic * (q ** 2) + self.cost_linear * q

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScreeningMenuSpec":
        qm_raw = data.get("q_max")
        return cls(
            name=str(data.get("name", "custom_screening_menu")),
            type_names=tuple(str(x) for x in data.get("type_names", [])),
            thetas=np.asarray(data.get("thetas", []), dtype=np.float64),
            prior=np.asarray(data.get("prior", []), dtype=np.float64),
            cost_quadratic=float(data.get("cost_quadratic", 1.0)),
            cost_linear=float(data.get("cost_linear", 0.0)),
            q_max=float(qm_raw) if qm_raw is not None else None,
            reservation_utility=float(data.get("reservation_utility", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type_names": list(self.type_names),
            "thetas": self.thetas.tolist(),
            "prior": self.prior.tolist(),
            "cost_quadratic": float(self.cost_quadratic),
            "cost_linear": float(self.cost_linear),
            "q_max": self.q_max,
            "reservation_utility": float(self.reservation_utility),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ScreeningMenuReport:
    """Exact Mussa–Rosen / Baron–Myerson / Maskin–Riley Screening Menu & Double-Certified QP Report."""

    problem_name: str
    num_types: int
    raw_virtual_valuations: dict[str, float]
    ironed_virtual_valuations: dict[str, float]
    ironing_was_active: bool
    first_best_quantities: dict[str, float]
    first_best_profit: float
    second_best_quantities: dict[str, float]
    second_best_transfers: dict[str, float]
    second_best_information_rents: dict[str, float]
    second_best_profit: float
    single_tier_posted_quantity: float
    single_tier_posted_price: float
    single_tier_posted_profit: float
    menu_lift_vs_posted_price_pct: float
    information_rent_cost_vs_fb: float
    no_distortion_at_top_err: float
    no_distortion_at_top_verified: bool
    downward_distortion_below_top_verified: bool
    strict_downward_distortion_below_top: bool
    zero_rent_at_bottom_err: float
    zero_rent_at_bottom_verified: bool
    max_global_ic_regret: float
    max_ir_violation: float
    independent_qp_quantity_diff: float
    independent_qp_profit_diff: float
    profit_hierarchy_verified: bool
    certified: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_name": self.problem_name,
            "num_types": self.num_types,
            "raw_virtual_valuations": {k: round(v, 10) for k, v in self.raw_virtual_valuations.items()},
            "ironed_virtual_valuations": {k: round(v, 10) for k, v in self.ironed_virtual_valuations.items()},
            "ironing_was_active": self.ironing_was_active,
            "first_best_quantities": {k: round(v, 10) for k, v in self.first_best_quantities.items()},
            "first_best_profit": round(self.first_best_profit, 10),
            "second_best_quantities": {k: round(v, 10) for k, v in self.second_best_quantities.items()},
            "second_best_transfers": {k: round(v, 10) for k, v in self.second_best_transfers.items()},
            "second_best_information_rents": {k: round(v, 10) for k, v in self.second_best_information_rents.items()},
            "second_best_profit": round(self.second_best_profit, 10),
            "single_tier_posted_quantity": round(self.single_tier_posted_quantity, 10),
            "single_tier_posted_price": round(self.single_tier_posted_price, 10),
            "single_tier_posted_profit": round(self.single_tier_posted_profit, 10),
            "menu_lift_vs_posted_price_pct": round(self.menu_lift_vs_posted_price_pct, 4),
            "information_rent_cost_vs_fb": round(self.information_rent_cost_vs_fb, 10),
            "no_distortion_at_top_err": self.no_distortion_at_top_err,
            "no_distortion_at_top_verified": self.no_distortion_at_top_verified,
            "downward_distortion_below_top_verified": self.downward_distortion_below_top_verified,
            "strict_downward_distortion_below_top": self.strict_downward_distortion_below_top,
            "zero_rent_at_bottom_err": self.zero_rent_at_bottom_err,
            "zero_rent_at_bottom_verified": self.zero_rent_at_bottom_verified,
            "max_global_ic_regret": self.max_global_ic_regret,
            "max_ir_violation": self.max_ir_violation,
            "independent_qp_quantity_diff": self.independent_qp_quantity_diff,
            "independent_qp_profit_diff": self.independent_qp_profit_diff,
            "profit_hierarchy_verified": self.profit_hierarchy_verified,
            "certified": self.certified,
            "metadata": dict(self.metadata),
        }


def _weighted_pava_nondecreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact weighted Pool-Adjacent-Violators Algorithm (Myerson Ironing)."""
    # Stack of [weighted_sum, total_weight, start_idx, end_idx]
    blocks: list[list[float]] = []
    for idx in range(len(values)):
        blocks.append([float(values[idx] * weights[idx]), float(weights[idx]), float(idx), float(idx)])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean > curr_mean + 1e-15:
                merged = [
                    blocks[-2][0] + blocks[-1][0],
                    blocks[-2][1] + blocks[-1][1],
                    blocks[-2][2],
                    blocks[-1][3],
                ]
                blocks.pop()
                blocks[-1] = merged
            else:
                break
    out = np.zeros_like(values, dtype=np.float64)
    for wsum, wtot, s_i, e_i in blocks:
        out[int(s_i): int(e_i) + 1] = wsum / wtot
    return out


def solve_nonlinear_screening_menu(spec: ScreeningMenuSpec) -> ScreeningMenuReport:
    """Solve exact Mussa–Rosen / Baron–Myerson Non-Linear Screening & independently double-certify via QP."""
    t_cnt = spec.num_types
    th = spec.thetas
    pr = spec.prior
    kappa = spec.cost_quadratic
    c0 = spec.cost_linear
    u0 = spec.reservation_utility

    def _clip_q(q_arr: np.ndarray) -> np.ndarray:
        q_pos = np.maximum(0.0, q_arr)
        return np.minimum(spec.q_max, q_pos) if spec.q_max is not None else q_pos

    # 1. First-Best Full-Information Menu
    q_fb = _clip_q((th - c0) / kappa)
    p_fb = th * q_fb - u0
    fb_profit = float(np.sum(pr * (p_fb - spec.cost(q_fb))))

    # 2. Exact Discrete Virtual Valuations & Myerson PAVA Ironing
    raw_psi = np.zeros(t_cnt, dtype=np.float64)
    for t in range(t_cnt - 1):
        tail_prob = float(np.sum(pr[t + 1:]))
        raw_psi[t] = th[t] - (tail_prob / pr[t]) * (th[t + 1] - th[t])
    raw_psi[t_cnt - 1] = th[t_cnt - 1]

    ironed_psi = _weighted_pava_nondecreasing(raw_psi, pr)
    ironing_active = bool(float(np.max(np.abs(ironed_psi - raw_psi))) > 1e-12)

    q_sb = _clip_q((ironed_psi - c0) / kappa)

    # Exact Envelope Information Rents & Transfers (with downward adjacent IC binding)
    rents = np.zeros(t_cnt, dtype=np.float64)
    rents[0] = u0
    for t in range(1, t_cnt):
        rents[t] = rents[t - 1] + (th[t] - th[t - 1]) * q_sb[t - 1]
    p_sb = th * q_sb - rents
    sb_profit = float(np.sum(pr * (p_sb - spec.cost(q_sb))))

    # 3. Independent Unconstrained Global T x T IC/IR Convex QP Double-Verification
    # Variables z = [q_0..q_{T-1}, p_0..p_{T-1}]
    # Minimize -sum_t pi_t (p_t - 0.5*kappa*q_t^2 - c0*q_t)
    def _qp_obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        q_z = z[:t_cnt]
        p_z = z[t_cnt:]
        obj = -float(np.sum(pr * (p_z - 0.5 * kappa * (q_z ** 2) - c0 * q_z)))
        grad_q = pr * (kappa * q_z + c0)
        grad_p = -pr
        return obj, np.concatenate([grad_q, grad_p])

    ineq_rows: list[np.ndarray] = []
    ineq_rhs: list[float] = []
    # Global IC: theta_t q_t - p_t - (theta_t q_s - p_s) >= 0  for all t != s
    for t in range(t_cnt):
        for s in range(t_cnt):
            if t == s:
                continue
            row = np.zeros(2 * t_cnt, dtype=np.float64)
            row[t] = th[t]
            row[t_cnt + t] = -1.0
            row[s] = -th[t]
            row[t_cnt + s] = 1.0
            ineq_rows.append(row)
            ineq_rhs.append(0.0)
    # Global IR: theta_t q_t - p_t >= u0
    for t in range(t_cnt):
        row = np.zeros(2 * t_cnt, dtype=np.float64)
        row[t] = th[t]
        row[t_cnt + t] = -1.0
        ineq_rows.append(row)
        ineq_rhs.append(u0)

    a_ineq = np.vstack(ineq_rows)
    b_ineq = np.array(ineq_rhs, dtype=np.float64)
    q_hi = spec.q_max if spec.q_max is not None else float(max(1.0, 2.0 * np.max(q_fb) + 1.0))
    bounds = [(0.0, q_hi)] * t_cnt + [(None, None)] * t_cnt
    # Start QP from First-Best quantities (NOT from q_sb!) so verification is genuinely independent!
    p_start = np.zeros(t_cnt, dtype=np.float64)
    u_start = u0
    for t in range(t_cnt):
        if t > 0:
            u_start += (th[t] - th[t - 1]) * q_fb[t - 1]
        p_start[t] = th[t] * q_fb[t] - u_start
    z0 = np.concatenate([q_fb, p_start])

    res_qp = minimize(
        _qp_obj_and_grad,
        z0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=[{
            "type": "ineq",
            "fun": lambda z: a_ineq @ z - b_ineq,
            "jac": lambda z: a_ineq,
        }],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    q_qp = np.asarray(res_qp.x[:t_cnt], dtype=np.float64)
    p_qp = np.asarray(res_qp.x[t_cnt:], dtype=np.float64)
    qp_profit = float(np.sum(pr * (p_qp - spec.cost(q_qp))))
    qp_q_diff = float(np.max(np.abs(q_qp - q_sb)))
    qp_prof_diff = abs(qp_profit - sb_profit)

    # 4. Optimal Single-Tier Posted-Price Baseline (single uniform (q, p) menu)
    # If cutoff type is k, types t >= k buy (q_k, p_k) with p_k = theta_k * q_k - u0,
    # maximizing P(t >= k) * (theta_k * q - u0 - C(q)) => q_k = clip((theta_k - c0)/kappa).
    best_posted_profit = 0.0
    best_posted_q = 0.0
    best_posted_p = 0.0
    for k in range(t_cnt):
        tail_mass = float(np.sum(pr[k:]))
        qk = float(_clip_q(np.array([(th[k] - c0) / kappa]))[0])
        pk = float(th[k] * qk - u0)
        prof_k = tail_mass * (pk - float(spec.cost(qk)))
        if prof_k > best_posted_profit + 1e-12:
            best_posted_profit = prof_k
            best_posted_q = qk
            best_posted_p = pk

    # 5. Independent Global T x T IC, IR, and 4 Adverse-Selection Theorem Certifications
    max_ic = 0.0
    max_ir = 0.0
    for t in range(t_cnt):
        u_own = float(th[t] * q_sb[t] - p_sb[t])
        max_ir = max(max_ir, u0 - u_own)
        for s in range(t_cnt):
            u_alt = float(th[t] * q_sb[s] - p_sb[s])
            max_ic = max(max_ic, u_alt - u_own)

    top_err = abs(float(q_sb[t_cnt - 1] - q_fb[t_cnt - 1]))
    top_ok = top_err <= 1e-12
    down_ok = all(float(q_sb[t]) <= float(q_fb[t]) + 1e-12 for t in range(t_cnt - 1))
    strict_down = any(float(q_sb[t]) < float(q_fb[t]) - 1e-9 for t in range(t_cnt - 1))
    bottom_err = abs(float(rents[0] - u0))
    bottom_ok = bottom_err <= 1e-12
    monotone_q = all(float(q_sb[t]) <= float(q_sb[t + 1]) + 1e-12 for t in range(t_cnt - 1))

    hier_ok = (fb_profit + 1e-9 >= sb_profit) and (sb_profit + 1e-9 >= best_posted_profit)
    lift_pct = (
        ((sb_profit - best_posted_profit) / best_posted_profit) * 100.0
        if best_posted_profit > 1e-12
        else 0.0
    )

    certified = (
        top_ok
        and down_ok
        and bottom_ok
        and monotone_q
        and hier_ok
        and max_ic <= 1e-12
        and max_ir <= 1e-12
        and qp_q_diff <= 1e-5
        and qp_prof_diff <= 1e-7
    )

    return ScreeningMenuReport(
        problem_name=spec.name,
        num_types=t_cnt,
        raw_virtual_valuations={spec.type_names[t]: float(raw_psi[t]) for t in range(t_cnt)},
        ironed_virtual_valuations={spec.type_names[t]: float(ironed_psi[t]) for t in range(t_cnt)},
        ironing_was_active=ironing_active,
        first_best_quantities={spec.type_names[t]: float(q_fb[t]) for t in range(t_cnt)},
        first_best_profit=fb_profit,
        second_best_quantities={spec.type_names[t]: float(q_sb[t]) for t in range(t_cnt)},
        second_best_transfers={spec.type_names[t]: float(p_sb[t]) for t in range(t_cnt)},
        second_best_information_rents={spec.type_names[t]: float(rents[t]) for t in range(t_cnt)},
        second_best_profit=sb_profit,
        single_tier_posted_quantity=best_posted_q,
        single_tier_posted_price=best_posted_p,
        single_tier_posted_profit=best_posted_profit,
        menu_lift_vs_posted_price_pct=lift_pct,
        information_rent_cost_vs_fb=max(0.0, fb_profit - sb_profit),
        no_distortion_at_top_err=top_err,
        no_distortion_at_top_verified=top_ok,
        downward_distortion_below_top_verified=down_ok,
        strict_downward_distortion_below_top=strict_down,
        zero_rent_at_bottom_err=bottom_err,
        zero_rent_at_bottom_verified=bottom_ok,
        max_global_ic_regret=max_ic,
        max_ir_violation=max_ir,
        independent_qp_quantity_diff=qp_q_diff,
        independent_qp_profit_diff=qp_prof_diff,
        profit_hierarchy_verified=hier_ok,
        certified=certified,
        metadata=dict(spec.metadata),
    )


__all__ = [
    "ContractSolutionSummary",
    "ContractTheoryValidationError",
    "MoralHazardContractReport",
    "MoralHazardContractSpec",
    "ScreeningMenuReport",
    "ScreeningMenuSpec",
    "TeamMoralHazardReport",
    "TeamMoralHazardSpec",
    "solve_moral_hazard_contract",
    "solve_nonlinear_screening_menu",
    "solve_team_moral_hazard",
]
