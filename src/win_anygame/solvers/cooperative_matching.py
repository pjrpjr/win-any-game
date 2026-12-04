"""Exact Cooperative TU-Game Theory & Two-Sided Matching Market Design Kernel.

Implements provably exact polynomial/combinatorial solvers and independent
mathematical certifiers for the cooperative and market-design half of game theory:

1. **Transferable-Utility (TU) Coalitional Games**:
   - **Least-Core LP & Bondareva–Shapley (1963/1967) Dual Balancedness**:
     Computes the exact least-core subsidy ``epsilon*`` and either an exact
     Core allocation (when ``epsilon* <= 0``) or an explicit constructive
     **Bondareva–Shapley dual balanced collection** ``delta_S >= 0`` with
     ``sum_{S ni i} delta_S = 1`` and ``sum_S delta_S v(S) = v(N) + eps*/mu > v(N)``
     proving Core emptiness.
   - **Exact Nucleolus & Pre-Nucleolus (Schmeidler 1969; Kopelowitz 1967;
     Maschler–Peleg–Shapley 1979)**:
     Degeneracy-proof sequential linear programming with exact optimal-face
     coalition identification (dual positive multipliers plus sum-of-slacks face
     LP) and linearly independent equality basis maintenance, guaranteed to
     terminate in at most ``n - 1`` rounds to machine precision.
   - **Independent Kohlberg (1971) Necessary & Sufficient Certifier**:
     Verifies via exact balancedness LPs that every cumulative excess-level
     coalition collection ``B_k`` admits strictly positive balancing weights
     ``y_S > 0`` with ``sum_{S ni i} y_S = 1`` for every player ``i``.
   - **Exact Shapley Value (1953) & Convexity / Core-Membership Auditor**:
     Exact ``O(n * 2^n)`` Shapley computation, supermodularity check, and
     worst blocking-coalition extraction (exposing non-convex balanced games
     where Shapley fails Core stability while the Nucleolus stays in the Core).

2. **Two-Sided Many-to-One Matching Markets (Gale–Shapley 1962; Roth 1982/1986)**:
   - Exact proposer-proposing (``DA-Proposer``) and receiver-proposing
     (``DA-Receiver``) Deferred Acceptance with capacities and incomplete
     preference lists (individual rationality / outside options).
   - Independent verification of **0 blocking pairs**, **Individual Rationality**,
     **Conway–Knuth–Roth Lattice Optimality**, **Rural Hospitals Theorem**,
     and **Exhaustive Strategy-Proofness / Roth Impossibility Audit** on small markets.

3. **Indivisible Resource Exchange (Shapley–Scarf 1974 Top Trading Cycles)**:
   - Exact Gale Top Trading Cycles (``TTC``) with cycle trace, **Individual
     Rationality**, **Pareto Efficiency**, exhaustive ``2^n - 1`` coalition
     **Strict Core Stability** certification (Roth–Postlewaite 1977) via exact
     linear sum assignment, and **Exhaustive Strategy-Proofness** audit (Roth 1982).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

MAX_COOP_PLAYERS = 12
MAX_TTC_AGENTS = 12
LP_METHOD = "highs"


class CooperativeMatchingValidationError(ValueError):
    """Raised when a cooperative game, matching market, or TTC instance is invalid."""


# ---------------------------------------------------------------------------
# 1. Cooperative TU-Game Data Structures & Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CooperativeGameSpec:
    """Characteristic-function Transferable-Utility (TU) coalitional game (N, v)."""

    name: str
    players: tuple[str, ...]
    coalition_values: dict[int, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.players)
        if n < 2 or n > MAX_COOP_PLAYERS:
            raise CooperativeMatchingValidationError(
                f"Cooperative TU game must have between 2 and {MAX_COOP_PLAYERS} players; got {n}."
            )
        if len(set(self.players)) != n or any(not isinstance(p, str) or not p.strip() for p in self.players):
            raise CooperativeMatchingValidationError("Player names must be unique non-empty strings.")
        full_mask = (1 << n) - 1
        expected_masks = set(range(1, full_mask + 1))
        provided_masks = set(self.coalition_values.keys())
        if 0 in provided_masks:
            v0 = float(self.coalition_values[0])
            if not math.isfinite(v0) or abs(v0) > 1e-12:
                raise CooperativeMatchingValidationError(f"v(empty) must be 0.0; got {v0}.")
        missing = expected_masks - provided_masks
        if missing:
            raise CooperativeMatchingValidationError(
                f"Missing characteristic values for {len(missing)} non-empty coalitions (e.g. mask={min(missing)})."
            )
        extra = provided_masks - expected_masks - {0}
        if extra:
            raise CooperativeMatchingValidationError(f"Invalid coalition bitmasks: {sorted(extra)[:5]}.")
        for m in expected_masks:
            val = self.coalition_values[m]
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise CooperativeMatchingValidationError(f"Non-finite value for coalition mask {m}: {val!r}.")

    @property
    def num_players(self) -> int:
        return len(self.players)

    @property
    def grand_mask(self) -> int:
        return (1 << len(self.players)) - 1

    def value(self, mask: int) -> float:
        if mask == 0:
            return 0.0
        return float(self.coalition_values[mask])

    def mask_to_names(self, mask: int) -> list[str]:
        return [self.players[i] for i in range(len(self.players)) if (mask >> i) & 1]

    def names_to_mask(self, names: list[str] | tuple[str, ...]) -> int:
        idx = {p: i for i, p in enumerate(self.players)}
        mask = 0
        for name in names:
            if name not in idx:
                raise CooperativeMatchingValidationError(f"Unknown player '{name}' in coalition.")
            mask |= 1 << idx[name]
        return mask

    @classmethod
    def from_coalition_map(
        cls,
        name: str,
        players: list[str] | tuple[str, ...],
        coalitions: dict[str, float] | dict[tuple[str, ...], float],
        metadata: dict[str, Any] | None = None,
    ) -> "CooperativeGameSpec":
        """Build from a mapping keyed by comma-separated player names or player-name tuples."""
        p_tuple = tuple(players)
        n = len(p_tuple)
        if n < 2 or n > MAX_COOP_PLAYERS:
            raise CooperativeMatchingValidationError(
                f"Cooperative TU game must have between 2 and {MAX_COOP_PLAYERS} players; got {n}."
            )
        idx = {p: i for i, p in enumerate(p_tuple)}
        values: dict[int, float] = {0: 0.0}
        for raw_key, raw_val in coalitions.items():
            if isinstance(raw_key, int):
                mask = raw_key
            elif isinstance(raw_key, str):
                cleaned = raw_key.strip()
                if not cleaned or cleaned == "{}":
                    mask = 0
                else:
                    parts = [s.strip() for s in cleaned.split(",") if s.strip()]
                    mask = 0
                    for part in parts:
                        if part not in idx:
                            raise CooperativeMatchingValidationError(
                                f"Unknown player '{part}' in coalition key '{raw_key}'."
                            )
                        bit = 1 << idx[part]
                        if mask & bit:
                            raise CooperativeMatchingValidationError(
                                f"Duplicate player '{part}' in coalition key '{raw_key}'."
                            )
                        mask |= bit
            elif isinstance(raw_key, (tuple, list, frozenset, set)):
                mask = 0
                for part in raw_key:
                    if part not in idx:
                        raise CooperativeMatchingValidationError(f"Unknown player '{part}' in coalition.")
                    bit = 1 << idx[part]
                    if mask & bit:
                        raise CooperativeMatchingValidationError(f"Duplicate player '{part}' in coalition.")
                    mask |= bit
            else:
                raise CooperativeMatchingValidationError(f"Unsupported coalition key type: {type(raw_key).__name__}.")
            if not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
                raise CooperativeMatchingValidationError(f"Non-finite coalition value for {raw_key!r}: {raw_val!r}.")
            values[mask] = float(raw_val)
        return cls(name=name, players=p_tuple, coalition_values=values, metadata=dict(metadata or {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "players": list(self.players),
            "coalitions": {
                ",".join(self.mask_to_names(m)): self.value(m)
                for m in range(1, self.grand_mask + 1)
            },
            "metadata": dict(self.metadata),
        }


def _indicator_row(mask: int, n: int) -> np.ndarray:
    return np.array([1.0 if ((mask >> i) & 1) else 0.0 for i in range(n)], dtype=np.float64)


def _check_superadditivity_and_convexity(spec: CooperativeGameSpec) -> tuple[bool, float, bool, float]:
    """Check exact superadditivity and convexity (supermodularity) of (N, v)."""
    n = spec.num_players
    full = spec.grand_mask
    # Superadditivity: v(S u T) >= v(S) + v(T) for disjoint S, T
    max_super_viol = 0.0
    for s in range(1, full):
        comp = full ^ s
        t = comp
        while t > 0:
            if t > s:
                viol = (spec.value(s) + spec.value(t)) - spec.value(s | t)
                if viol > max_super_viol:
                    max_super_viol = viol
            t = (t - 1) & comp

    # Convexity (equivalent to supermodularity on all pairs i < j and S disjoint from {i, j}):
    # v(S u {i,j}) + v(S) >= v(S u {i}) + v(S u {j})
    max_conv_viol = 0.0
    for i in range(n):
        bi = 1 << i
        for j in range(i + 1, n):
            bj = 1 << j
            rem = full ^ (bi | bj)
            s = rem
            while True:
                lhs = spec.value(s | bi | bj) + spec.value(s)
                rhs = spec.value(s | bi) + spec.value(s | bj)
                viol = rhs - lhs
                if viol > max_conv_viol:
                    max_conv_viol = viol
                if s == 0:
                    break
                s = (s - 1) & rem
    return (
        max_super_viol <= 1e-9,
        max(0.0, float(max_super_viol)),
        max_conv_viol <= 1e-9,
        max(0.0, float(max_conv_viol)),
    )


def _worst_excess(spec: CooperativeGameSpec, x: np.ndarray) -> tuple[float, int]:
    """Return (max_{0 < S < N} (v(S) - x(S)), argmax mask)."""
    n = spec.num_players
    best_e = -math.inf
    best_m = 1
    for m in range(1, spec.grand_mask):
        xs = sum(float(x[i]) for i in range(n) if (m >> i) & 1)
        e = spec.value(m) - xs
        if e > best_e:
            best_e = e
            best_m = m
    return float(best_e), best_m


# ---------------------------------------------------------------------------
# 2. Exact Least-Core LP & Bondareva–Shapley Dual Balancedness Certificate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoreLPResult:
    """Exact Least-Core LP solution & Bondareva–Shapley balancedness dual proof."""

    core_nonempty: bool
    least_core_epsilon: float
    least_core_allocation: dict[str, float]
    efficiency_residual: float
    max_blocking_excess: float
    worst_blocking_coalition: list[str]
    imputation_set_nonempty: bool
    dual_mu: float
    dual_duality_gap: float
    bondareva_shapley_balanced_weights: dict[str, float]
    bondareva_shapley_balance_residual: float
    bondareva_shapley_weighted_sum: float
    grand_coalition_value: float
    bondareva_shapley_violation: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_nonempty": self.core_nonempty,
            "least_core_epsilon": round(self.least_core_epsilon, 12),
            "least_core_allocation": {k: round(v, 10) for k, v in self.least_core_allocation.items()},
            "efficiency_residual": self.efficiency_residual,
            "max_blocking_excess": self.max_blocking_excess,
            "worst_blocking_coalition": list(self.worst_blocking_coalition),
            "imputation_set_nonempty": self.imputation_set_nonempty,
            "dual_mu": round(self.dual_mu, 12),
            "dual_duality_gap": self.dual_duality_gap,
            "bondareva_shapley_balanced_weights": {
                k: round(v, 10) for k, v in self.bondareva_shapley_balanced_weights.items()
            },
            "bondareva_shapley_balance_residual": self.bondareva_shapley_balance_residual,
            "bondareva_shapley_weighted_sum": round(self.bondareva_shapley_weighted_sum, 10),
            "grand_coalition_value": round(self.grand_coalition_value, 10),
            "bondareva_shapley_violation": round(self.bondareva_shapley_violation, 12),
        }


def solve_cooperative_core_lp(spec: CooperativeGameSpec) -> CoreLPResult:
    """Solve exact Least-Core LP and extract Bondareva–Shapley dual balancedness proof."""
    n = spec.num_players
    grand_v = spec.value(spec.grand_mask)
    proper_masks = list(range(1, spec.grand_mask))
    m_cnt = len(proper_masks)

    # Variables: [x_0, ..., x_{n-1}, eps], all free
    c = np.zeros(n + 1, dtype=np.float64)
    c[n] = 1.0

    # Equality: sum_i x_i = v(N)
    a_eq = np.zeros((1, n + 1), dtype=np.float64)
    a_eq[0, :n] = 1.0
    b_eq = np.array([grand_v], dtype=np.float64)

    # Inequalities: -x(S) - eps <= -v(S) for all proper non-empty S
    a_ub = np.zeros((m_cnt, n + 1), dtype=np.float64)
    b_ub = np.zeros(m_cnt, dtype=np.float64)
    for row_idx, mask in enumerate(proper_masks):
        a_ub[row_idx, :n] = -_indicator_row(mask, n)
        a_ub[row_idx, n] = -1.0
        b_ub[row_idx] = -spec.value(mask)

    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(None, None)] * (n + 1),
        method=LP_METHOD,
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"Least-Core LP failed for '{spec.name}': {res.message}")

    x = np.asarray(res.x[:n], dtype=np.float64)
    eps = float(res.x[n])
    eff_res = abs(float(np.sum(x)) - grand_v)
    worst_e, worst_m = _worst_excess(spec, x)

    # Extract dual multipliers lambda_S = -ineqlin.marginals >= 0
    raw_marginals = np.asarray(res.ineqlin.marginals, dtype=np.float64)
    lam = np.maximum(0.0, -raw_marginals)
    # Normalize sum(lam) to 1.0 defensively (exact LP dual has sum(lam) == 1)
    lam_sum = float(np.sum(lam))
    if lam_sum > 1e-12:
        lam = lam / lam_sum

    # Player coverages mu_i = sum_{S ni i} lam_S (equal across all i in exact dual!)
    player_cov = np.zeros(n, dtype=np.float64)
    for row_idx, mask in enumerate(proper_masks):
        if lam[row_idx] > 1e-14:
            for i in range(n):
                if (mask >> i) & 1:
                    player_cov[i] += lam[row_idx]
    dual_mu = float(np.mean(player_cov)) if n > 0 else 1.0
    if dual_mu <= 1e-14:
        dual_mu = 1.0 / n

    # Bondareva–Shapley normalized balanced weights delta_S = lam_S / mu
    delta = lam / dual_mu
    delta_cov = np.zeros(n, dtype=np.float64)
    bs_weights: dict[str, float] = {}
    bs_weighted_sum = 0.0
    for row_idx, mask in enumerate(proper_masks):
        d_val = float(delta[row_idx])
        if d_val > 1e-10:
            key = ",".join(spec.mask_to_names(mask))
            bs_weights[key] = d_val
            bs_weighted_sum += d_val * spec.value(mask)
            for i in range(n):
                if (mask >> i) & 1:
                    delta_cov[i] += d_val

    bs_balance_res = float(np.max(np.abs(delta_cov - 1.0)))
    dual_obj = float(sum(lam[idx] * spec.value(mask) for idx, mask in enumerate(proper_masks))) - dual_mu * grand_v
    duality_gap = abs(eps - dual_obj)
    bs_violation = bs_weighted_sum - grand_v

    sum_singletons = sum(spec.value(1 << i) for i in range(n))
    imp_nonempty = sum_singletons <= grand_v + 1e-9
    core_nonempty = eps <= 1e-9

    return CoreLPResult(
        core_nonempty=core_nonempty,
        least_core_epsilon=eps,
        least_core_allocation={spec.players[i]: float(x[i]) for i in range(n)},
        efficiency_residual=eff_res,
        max_blocking_excess=max(0.0, worst_e),
        worst_blocking_coalition=spec.mask_to_names(worst_m),
        imputation_set_nonempty=imp_nonempty,
        dual_mu=dual_mu,
        dual_duality_gap=duality_gap,
        bondareva_shapley_balanced_weights=bs_weights,
        bondareva_shapley_balance_residual=bs_balance_res,
        bondareva_shapley_weighted_sum=bs_weighted_sum,
        grand_coalition_value=grand_v,
        bondareva_shapley_violation=bs_violation,
    )


# ---------------------------------------------------------------------------
# 3. Exact Sequential LP Nucleolus & Independent Kohlberg (1971) Certifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KohlbergCertificate:
    """Independent Kohlberg (1971) necessary-and-sufficient balancedness proof."""

    certified: bool
    num_excess_levels: int
    min_strict_balance_weight: float
    max_balance_equation_residual: float
    level_summaries: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "certified": self.certified,
            "num_excess_levels": self.num_excess_levels,
            "min_strict_balance_weight": round(self.min_strict_balance_weight, 10),
            "max_balance_equation_residual": self.max_balance_equation_residual,
            "level_summaries": list(self.level_summaries),
        }


def verify_kohlberg_criterion(
    spec: CooperativeGameSpec,
    allocation: dict[str, float] | np.ndarray,
    *,
    binding_imputation_singletons: set[int] | None = None,
    level_tol: float = 1e-7,
) -> KohlbergCertificate:
    """Independently verify Kohlberg's (1971) balancedness criterion for an allocation.

    By Kohlberg's Theorem, ``x`` is the unique Pre-nucleolus iff for every
    cumulative excess level ``B_k = {S : v(S) - x(S) >= e_k}``, there exist
    strictly positive weights ``y_S > 0`` for all ``S in B_k`` satisfying
    ``sum_{S ni i} y_S = 1`` for every player ``i in N``.

    When ``binding_imputation_singletons`` is supplied (for an imputation-constrained
    Nucleolus on a non-zero-monotonic game where ``x_i = v({i})`` binds), Kohlberg's
    imputation theorem allows ``y_{i} >= 0`` for those binding singletons while
    requiring strict positivity ``y_S > 0`` on all other coalitions in ``B_k``.
    """
    n = spec.num_players
    if isinstance(allocation, dict):
        x = np.array([float(allocation[p]) for p in spec.players], dtype=np.float64)
    else:
        x = np.asarray(allocation, dtype=np.float64)

    grand_v = spec.value(spec.grand_mask)
    if abs(float(np.sum(x)) - grand_v) > 1e-6:
        return KohlbergCertificate(
            certified=False,
            num_excess_levels=0,
            min_strict_balance_weight=0.0,
            max_balance_equation_residual=abs(float(np.sum(x)) - grand_v),
            level_summaries=[],
        )

    binding_s = set(binding_imputation_singletons or set())

    excess_pairs: list[tuple[float, int]] = []
    for mask in range(1, spec.grand_mask):
        xs = sum(float(x[i]) for i in range(n) if (mask >> i) & 1)
        excess_pairs.append((spec.value(mask) - xs, mask))
    excess_pairs.sort(key=lambda t: (-t[0], t[1]))

    # Group into descending excess levels within level_tol
    levels: list[tuple[float, list[int]]] = []
    for exc, mask in excess_pairs:
        if not levels or (levels[-1][0] - exc) > level_tol:
            levels.append((exc, [mask]))
        else:
            levels[-1][1].append(mask)

    cumulative_masks: list[int] = []
    level_summaries: list[dict[str, Any]] = []
    all_balanced = True
    min_t = math.inf
    max_eq_res = 0.0

    for lvl_idx, (lvl_exc, lvl_masks) in enumerate(levels, start=1):
        cumulative_masks.extend(lvl_masks)
        k_cnt = len(cumulative_masks)
        # LP: max t s.t. sum_{S in B_k, i in S} y_S = 1 (for all i),
        # y_S >= t for strict coalitions (all S not in binding_s), y_S >= 0 for binding_s, 0 <= t <= 1.
        c = np.zeros(k_cnt + 1, dtype=np.float64)
        c[k_cnt] = -1.0  # minimize -t

        a_eq = np.zeros((n, k_cnt + 1), dtype=np.float64)
        for col, mask in enumerate(cumulative_masks):
            for i in range(n):
                if (mask >> i) & 1:
                    a_eq[i, col] = 1.0
        b_eq = np.ones(n, dtype=np.float64)

        strict_cols = [col for col, mask in enumerate(cumulative_masks) if mask not in binding_s]
        if strict_cols:
            a_ub = np.zeros((len(strict_cols), k_cnt + 1), dtype=np.float64)
            b_ub = np.zeros(len(strict_cols), dtype=np.float64)
            for r_idx, col in enumerate(strict_cols):
                a_ub[r_idx, col] = -1.0
                a_ub[r_idx, k_cnt] = 1.0  # t - y_S <= 0
        else:
            a_ub = None
            b_ub = None

        bounds = [(0.0, None)] * k_cnt + [(0.0, 1.0)]
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=LP_METHOD)
        if not res.success or res.x is None:
            all_balanced = False
            t_val = 0.0
            eq_res = float("inf")
        else:
            y = res.x[:k_cnt]
            t_val = float(res.x[k_cnt])
            eq_res = float(np.max(np.abs(a_eq[:, :k_cnt] @ y - b_eq)))
            if t_val <= 1e-8 or eq_res > 1e-7:
                all_balanced = False
        min_t = min(min_t, t_val)
        if math.isfinite(eq_res):
            max_eq_res = max(max_eq_res, eq_res)
        level_summaries.append({
            "level": lvl_idx,
            "excess": round(lvl_exc, 10),
            "new_coalitions_count": len(lvl_masks),
            "cumulative_coalitions_count": k_cnt,
            "strict_balance_min_weight": round(t_val, 10),
            "balanced": bool(t_val > 1e-8 and eq_res <= 1e-7),
        })

    if not math.isfinite(min_t):
        min_t = 0.0

    return KohlbergCertificate(
        certified=all_balanced,
        num_excess_levels=len(levels),
        min_strict_balance_weight=float(min_t),
        max_balance_equation_residual=float(max_eq_res),
        level_summaries=level_summaries,
    )


@dataclass(frozen=True)
class NucleolusResult:
    """Exact Nucleolus / Pre-Nucleolus result with sequential LP trace & Kohlberg proof."""

    allocation: dict[str, float]
    prenucleolus_allocation: dict[str, float]
    equals_prenucleolus: bool
    lp_rounds: int
    round_epsilons: list[float]
    sorted_excess_vector_top8: list[dict[str, Any]]
    efficiency_residual: float
    max_blocking_excess: float
    in_core: bool
    individually_rational: bool
    kohlberg_certificate: KohlbergCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation": {k: round(v, 10) for k, v in self.allocation.items()},
            "prenucleolus_allocation": {k: round(v, 10) for k, v in self.prenucleolus_allocation.items()},
            "equals_prenucleolus": self.equals_prenucleolus,
            "lp_rounds": self.lp_rounds,
            "round_epsilons": [round(e, 10) for e in self.round_epsilons],
            "sorted_excess_vector_top8": list(self.sorted_excess_vector_top8),
            "efficiency_residual": self.efficiency_residual,
            "max_blocking_excess": self.max_blocking_excess,
            "in_core": self.in_core,
            "individually_rational": self.individually_rational,
            "kohlberg_certificate": self.kohlberg_certificate.to_dict(),
        }


def _row_in_span(basis_rows: list[np.ndarray], vec: np.ndarray, tol: float = 1e-9) -> bool:
    """Exact rank-based check whether ``vec`` lies in ``span(basis_rows)``."""
    if not basis_rows:
        return float(np.linalg.norm(vec)) <= tol
    mat = np.vstack(basis_rows)
    # Solve least squares mat.T @ alpha ~= vec; residual <= tol iff in row span
    coeffs, _, _, _ = np.linalg.lstsq(mat.T, vec, rcond=None)
    resid = float(np.linalg.norm(mat.T @ coeffs - vec))
    return resid <= tol


def _solve_sequential_nucleolus_core(
    spec: CooperativeGameSpec,
    *,
    enforce_imputation: bool,
) -> tuple[np.ndarray, int, list[float], set[int]]:
    """Run exact Kopelowitz / Maschler–Peleg–Shapley sequential LP to unique determination."""
    n = spec.num_players
    grand_v = spec.value(spec.grand_mask)

    basis_rows: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    basis_rhs: list[float] = [grand_v]
    active_masks: list[int] = list(range(1, spec.grand_mask))
    singleton_lbs = [spec.value(1 << i) for i in range(n)] if enforce_imputation else [None] * n
    binding_singletons: set[int] = set()
    round_epsilons: list[float] = []
    x_sol = np.full(n, grand_v / n, dtype=np.float64)

    for _round in range(n + 2):
        # Prune any coalition whose indicator vector is already determined by current equality basis
        active_masks = [
            m for m in active_masks if not _row_in_span(basis_rows, _indicator_row(m, n), tol=1e-9)
        ]
        if len(basis_rows) >= n or not active_masks:
            break

        m_cnt = len(active_masks)
        # LP_k: min eps s.t. A_eq x = b_eq, -x(S) - eps <= -v(S) for S in active_masks, x_i >= lb_i
        c = np.zeros(n + 1, dtype=np.float64)
        c[n] = 1.0

        a_eq = np.zeros((len(basis_rows), n + 1), dtype=np.float64)
        for r_i, row in enumerate(basis_rows):
            a_eq[r_i, :n] = row
        b_eq = np.array(basis_rhs, dtype=np.float64)

        a_ub = np.zeros((m_cnt, n + 1), dtype=np.float64)
        b_ub = np.zeros(m_cnt, dtype=np.float64)
        for r_i, mask in enumerate(active_masks):
            a_ub[r_i, :n] = -_indicator_row(mask, n)
            a_ub[r_i, n] = -1.0
            b_ub[r_i] = -spec.value(mask)

        bounds = [(lb, None) for lb in singleton_lbs] + [(None, None)]
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=LP_METHOD)
        if not res.success or res.x is None:
            raise RuntimeError(f"Sequential Nucleolus LP round {_round + 1} failed: {res.message}")

        x_sol = np.asarray(res.x[:n], dtype=np.float64)
        eps_k = float(res.x[n])
        round_epsilons.append(eps_k)

        # Dual multipliers prove immediate fixed coalitions (complementary slackness)
        lam = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=np.float64))
        fixed_masks: set[int] = set()
        candidate_tight: list[int] = []
        for r_i, mask in enumerate(active_masks):
            ind = _indicator_row(mask, n)
            slack = float(ind @ x_sol) - (spec.value(mask) - eps_k)
            if lam[r_i] > 1e-9:
                fixed_masks.add(mask)
            elif slack <= 1e-7:
                candidate_tight.append(mask)

        # Degeneracy-proof optimal-face test: maximize sum_{S in candidate_tight} x(S)
        # over the exact optimal face X_k = {x : A_eq x = b_eq, x(S) >= v(S) - eps_k, x_i >= lb_i}.
        if candidate_tight:
            face_a_eq = np.vstack(basis_rows)
            face_b_eq = np.array(basis_rhs, dtype=np.float64)
            face_a_ub = np.zeros((m_cnt, n), dtype=np.float64)
            face_b_ub = np.zeros(m_cnt, dtype=np.float64)
            for r_i, mask in enumerate(active_masks):
                face_a_ub[r_i] = -_indicator_row(mask, n)
                face_b_ub[r_i] = -(spec.value(mask) - eps_k)
            face_bounds = [(lb, None) for lb in singleton_lbs]

            remaining = list(candidate_tight)
            while remaining:
                obj = np.zeros(n, dtype=np.float64)
                rhs_sum = 0.0
                for mask in remaining:
                    obj -= _indicator_row(mask, n)  # minimize -sum x(S)
                    rhs_sum += spec.value(mask) - eps_k
                f_res = linprog(
                    obj,
                    A_ub=face_a_ub,
                    b_ub=face_b_ub,
                    A_eq=face_a_eq,
                    b_eq=face_b_eq,
                    bounds=face_bounds,
                    method=LP_METHOD,
                )
                if not f_res.success or f_res.x is None:
                    break
                x_face = np.asarray(f_res.x, dtype=np.float64)
                total_slack = float(-obj @ x_face) - rhs_sum
                if total_slack <= 1e-7:
                    # Every coalition still in remaining has max slack 0 on X_k => provably fixed!
                    fixed_masks.update(remaining)
                    break
                next_rem = [
                    m for m in remaining
                    if (float(_indicator_row(m, n) @ x_face) - (spec.value(m) - eps_k)) <= 1e-7
                ]
                if len(next_rem) == len(remaining):
                    break
                remaining = next_rem

        # Also check binding imputation lower bounds when enforce_imputation=True
        added_any = False
        for mask in sorted(fixed_masks):
            ind = _indicator_row(mask, n)
            if not _row_in_span(basis_rows, ind, tol=1e-9):
                basis_rows.append(ind)
                basis_rhs.append(spec.value(mask) - eps_k)
                added_any = True

        if enforce_imputation and not added_any:
            # Check which singleton lower bounds x_i == v({i}) are fixed across X_k
            for i in range(n):
                lb = singleton_lbs[i]
                assert lb is not None
                if abs(float(x_sol[i]) - lb) <= 1e-7:
                    ind = _indicator_row(1 << i, n)
                    if not _row_in_span(basis_rows, ind, tol=1e-9):
                        face_a_eq = np.vstack(basis_rows)
                        face_b_eq = np.array(basis_rhs, dtype=np.float64)
                        face_a_ub = np.zeros((m_cnt, n), dtype=np.float64)
                        face_b_ub = np.zeros(m_cnt, dtype=np.float64)
                        for r_i, mask in enumerate(active_masks):
                            face_a_ub[r_i] = -_indicator_row(mask, n)
                            face_b_ub[r_i] = -(spec.value(mask) - eps_k)
                        f_res = linprog(
                            -ind,
                            A_ub=face_a_ub,
                            b_ub=face_b_ub,
                            A_eq=face_a_eq,
                            b_eq=face_b_eq,
                            bounds=[(v_lb, None) for v_lb in singleton_lbs],
                            method=LP_METHOD,
                        )
                        if f_res.success and f_res.x is not None and float(f_res.x[i]) <= lb + 1e-7:
                            basis_rows.append(ind)
                            basis_rhs.append(lb)
                            binding_singletons.add(1 << i)
                            added_any = True

        active_masks = [m for m in active_masks if m not in fixed_masks]
        if not added_any:
            break

    # Final exact linear solve when basis has full rank n
    if len(basis_rows) == n:
        x_exact = np.linalg.solve(np.vstack(basis_rows), np.array(basis_rhs, dtype=np.float64))
        x_sol = x_exact

    return x_sol, len(round_epsilons), round_epsilons, binding_singletons


def solve_exact_nucleolus(
    spec: CooperativeGameSpec,
    *,
    imputation_constrained: bool = True,
) -> NucleolusResult:
    """Compute the exact Nucleolus (and Pre-Nucleolus) and certify via Kohlberg (1971)."""
    n = spec.num_players
    grand_v = spec.value(spec.grand_mask)
    sum_singletons = sum(spec.value(1 << i) for i in range(n))
    imp_nonempty = sum_singletons <= grand_v + 1e-9

    # 1. Exact Pre-Nucleolus (unconstrained affine efficiency subspace)
    x_pre, rounds_pre, eps_pre, _ = _solve_sequential_nucleolus_core(spec, enforce_imputation=False)
    pre_ir = all(float(x_pre[i]) >= spec.value(1 << i) - 1e-8 for i in range(n))

    if imputation_constrained and imp_nonempty and not pre_ir:
        x_nuc, rounds_nuc, eps_nuc, binding_s = _solve_sequential_nucleolus_core(spec, enforce_imputation=True)
        equals_pre = float(np.max(np.abs(x_nuc - x_pre))) <= 1e-7
    else:
        x_nuc, rounds_nuc, eps_nuc, binding_s = x_pre, rounds_pre, eps_pre, set()
        equals_pre = True

    alloc_dict = {spec.players[i]: float(x_nuc[i]) for i in range(n)}
    pre_dict = {spec.players[i]: float(x_pre[i]) for i in range(n)}

    # Independently certify with Kohlberg's (1971) balancedness criterion
    kohlberg = verify_kohlberg_criterion(
        spec,
        x_nuc,
        binding_imputation_singletons=(binding_s if not equals_pre else None),
    )

    # Sorted excess vector (top 8 highest excesses)
    excesses = []
    for mask in range(1, spec.grand_mask):
        xs = sum(float(x_nuc[i]) for i in range(n) if (mask >> i) & 1)
        excesses.append((spec.value(mask) - xs, mask))
    excesses.sort(key=lambda t: (-t[0], t[1]))

    worst_e = excesses[0][0]
    eff_res = abs(float(np.sum(x_nuc)) - grand_v)
    indiv_rat = all(float(x_nuc[i]) >= spec.value(1 << i) - 1e-8 for i in range(n))

    return NucleolusResult(
        allocation=alloc_dict,
        prenucleolus_allocation=pre_dict,
        equals_prenucleolus=equals_pre,
        lp_rounds=rounds_nuc,
        round_epsilons=eps_nuc,
        sorted_excess_vector_top8=[
            {"coalition": spec.mask_to_names(m), "excess": round(e, 10)}
            for e, m in excesses[:8]
        ],
        efficiency_residual=eff_res,
        max_blocking_excess=max(0.0, worst_e),
        in_core=worst_e <= 1e-8,
        individually_rational=indiv_rat,
        kohlberg_certificate=kohlberg,
    )


# ---------------------------------------------------------------------------
# 4. Exact Shapley Value & Unified Cooperative Game Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShapleyResult:
    """Exact Shapley Value (1953) with Core-membership & blocking coalition audit."""

    allocation: dict[str, float]
    efficiency_residual: float
    in_core: bool
    max_blocking_excess: float
    worst_blocking_coalition: list[str]
    individually_rational: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation": {k: round(v, 10) for k, v in self.allocation.items()},
            "efficiency_residual": self.efficiency_residual,
            "in_core": self.in_core,
            "max_blocking_excess": self.max_blocking_excess,
            "worst_blocking_coalition": list(self.worst_blocking_coalition),
            "individually_rational": self.individually_rational,
        }


def compute_exact_shapley_value(spec: CooperativeGameSpec) -> ShapleyResult:
    """Compute exact Shapley Value in O(n * 2^n) and audit Core membership."""
    n = spec.num_players
    fact = [math.factorial(k) for k in range(n + 1)]
    n_fact = float(fact[n])
    weights = [(fact[s] * fact[n - s - 1]) / n_fact for s in range(n)]

    phi = np.zeros(n, dtype=np.float64)
    full = spec.grand_mask
    for i in range(n):
        bit = 1 << i
        rem = full ^ bit
        # Iterate over all subsets S of N \ {i}
        s = rem
        acc = 0.0
        while True:
            k = s.bit_count()
            acc += weights[k] * (spec.value(s | bit) - spec.value(s))
            if s == 0:
                break
            s = (s - 1) & rem
        phi[i] = acc

    grand_v = spec.value(full)
    eff_res = abs(float(np.sum(phi)) - grand_v)
    worst_e, worst_m = _worst_excess(spec, phi)
    ir = all(float(phi[i]) >= spec.value(1 << i) - 1e-8 for i in range(n))

    return ShapleyResult(
        allocation={spec.players[i]: float(phi[i]) for i in range(n)},
        efficiency_residual=eff_res,
        in_core=worst_e <= 1e-8,
        max_blocking_excess=max(0.0, worst_e),
        worst_blocking_coalition=spec.mask_to_names(worst_m),
        individually_rational=ir,
    )


@dataclass(frozen=True)
class CooperativeGameReport:
    """Unified exact analysis of a Cooperative TU Game (Core, Nucleolus, Shapley, Kohlberg)."""

    game_name: str
    num_players: int
    players: list[str]
    grand_coalition_value: float
    is_superadditive: bool
    superadditivity_violation: float
    is_convex: bool
    convexity_violation: float
    core: CoreLPResult
    nucleolus: NucleolusResult
    shapley: ShapleyResult
    shapley_nucleolus_l1_distance: float
    nucleolus_strictly_dominates_shapley_stability: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "num_players": self.num_players,
            "players": list(self.players),
            "grand_coalition_value": round(self.grand_coalition_value, 10),
            "is_superadditive": self.is_superadditive,
            "superadditivity_violation": self.superadditivity_violation,
            "is_convex": self.is_convex,
            "convexity_violation": self.convexity_violation,
            "core": self.core.to_dict(),
            "nucleolus": self.nucleolus.to_dict(),
            "shapley": self.shapley.to_dict(),
            "shapley_nucleolus_l1_distance": round(self.shapley_nucleolus_l1_distance, 10),
            "nucleolus_strictly_dominates_shapley_stability": self.nucleolus_strictly_dominates_shapley_stability,
            "metadata": dict(self.metadata),
        }


def solve_cooperative_game(spec: CooperativeGameSpec) -> CooperativeGameReport:
    """Compute exact Core/Bondareva–Shapley, Nucleolus/Kohlberg, and Shapley Value."""
    is_sup, sup_v, is_conv, conv_v = _check_superadditivity_and_convexity(spec)
    core = solve_cooperative_core_lp(spec)
    nucleolus = solve_exact_nucleolus(spec, imputation_constrained=True)
    shapley = compute_exact_shapley_value(spec)

    l1_dist = sum(abs(shapley.allocation[p] - nucleolus.allocation[p]) for p in spec.players)
    nuc_dom = (not shapley.in_core) and nucleolus.in_core

    return CooperativeGameReport(
        game_name=spec.name,
        num_players=spec.num_players,
        players=list(spec.players),
        grand_coalition_value=spec.value(spec.grand_mask),
        is_superadditive=is_sup,
        superadditivity_violation=sup_v,
        is_convex=is_conv,
        convexity_violation=conv_v,
        core=core,
        nucleolus=nucleolus,
        shapley=shapley,
        shapley_nucleolus_l1_distance=l1_dist,
        nucleolus_strictly_dominates_shapley_stability=nuc_dom,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 5. Exact Two-Sided Many-to-One Matching Market Design (Gale–Shapley DA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TwoSidedMatchingSpec:
    """Many-to-one two-sided matching market with capacities and incomplete preferences."""

    name: str
    proposers: tuple[str, ...]
    receivers: tuple[str, ...]
    proposer_prefs: dict[str, tuple[str, ...]]
    receiver_prefs: dict[str, tuple[str, ...]]
    receiver_capacities: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.proposers) < 1 or len(self.receivers) < 1:
            raise CooperativeMatchingValidationError("Matching market requires at least 1 proposer and 1 receiver.")
        if len(set(self.proposers)) != len(self.proposers) or len(set(self.receivers)) != len(self.receivers):
            raise CooperativeMatchingValidationError("Proposer and receiver names must be unique.")
        if set(self.proposers) & set(self.receivers):
            raise CooperativeMatchingValidationError("Proposer and receiver name sets must be disjoint.")
        p_set = set(self.proposers)
        r_set = set(self.receivers)
        for p in self.proposers:
            if p not in self.proposer_prefs:
                raise CooperativeMatchingValidationError(f"Missing preference list for proposer '{p}'.")
            pref = self.proposer_prefs[p]
            if len(set(pref)) != len(pref) or not set(pref).issubset(r_set):
                raise CooperativeMatchingValidationError(
                    f"Proposer '{p}' preferences must be strict rankings over valid receivers."
                )
        for r in self.receivers:
            if r not in self.receiver_prefs:
                raise CooperativeMatchingValidationError(f"Missing preference list for receiver '{r}'.")
            pref = self.receiver_prefs[r]
            if len(set(pref)) != len(pref) or not set(pref).issubset(p_set):
                raise CooperativeMatchingValidationError(
                    f"Receiver '{r}' preferences must be strict rankings over valid proposers."
                )
            cap = self.receiver_capacities.get(r)
            if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
                raise CooperativeMatchingValidationError(
                    f"Receiver '{r}' capacity must be a positive integer; got {cap!r}."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "proposers": list(self.proposers),
            "receivers": list(self.receivers),
            "proposer_prefs": {k: list(v) for k, v in self.proposer_prefs.items()},
            "receiver_prefs": {k: list(v) for k, v in self.receiver_prefs.items()},
            "receiver_capacities": dict(self.receiver_capacities),
            "metadata": dict(self.metadata),
        }


def _run_da_proposer_proposing(
    proposers: tuple[str, ...],
    receivers: tuple[str, ...],
    proposer_prefs: dict[str, tuple[str, ...]],
    receiver_prefs: dict[str, tuple[str, ...]],
    receiver_capacities: dict[str, int],
) -> tuple[dict[str, str | None], dict[str, list[str]], int]:
    """Exact Many-to-One Proposer-Proposing Deferred Acceptance."""
    r_rank = {r: {p: idx for idx, p in enumerate(receiver_prefs[r])} for r in receivers}
    next_idx = {p: 0 for p in proposers}
    held_by_r: dict[str, list[str]] = {r: [] for r in receivers}
    matched_r: dict[str, str | None] = {p: None for p in proposers}
    free = list(proposers)
    rounds = 0

    while free:
        rounds += 1
        proposals: dict[str, list[str]] = {r: [] for r in receivers}
        for p in free:
            prefs = proposer_prefs[p]
            if next_idx[p] < len(prefs):
                target = prefs[next_idx[p]]
                next_idx[p] += 1
                proposals[target].append(p)
        next_free: list[str] = []
        for r in receivers:
            candidates = held_by_r[r] + proposals[r]
            acceptable = [p for p in candidates if p in r_rank[r]]
            unacceptable = [p for p in candidates if p not in r_rank[r]]
            acceptable.sort(key=lambda p: r_rank[r][p])
            cap = receiver_capacities[r]
            kept = acceptable[:cap]
            rejected = acceptable[cap:] + unacceptable
            held_by_r[r] = kept
            for p in kept:
                matched_r[p] = r
            for p in rejected:
                matched_r[p] = None
                if next_idx[p] < len(proposer_prefs[p]):
                    next_free.append(p)
        free = next_free

    return matched_r, held_by_r, rounds


def _run_da_receiver_proposing(
    proposers: tuple[str, ...],
    receivers: tuple[str, ...],
    proposer_prefs: dict[str, tuple[str, ...]],
    receiver_prefs: dict[str, tuple[str, ...]],
    receiver_capacities: dict[str, int],
) -> tuple[dict[str, str | None], dict[str, list[str]], int]:
    """Exact Many-to-One Receiver-Proposing Deferred Acceptance (Receiver-Optimal Stable)."""
    p_rank = {p: {r: idx for idx, r in enumerate(proposer_prefs[p])} for p in proposers}
    r_rank = {r: {p: idx for idx, p in enumerate(receiver_prefs[r])} for r in receivers}
    next_idx = {r: 0 for r in receivers}
    matched_r: dict[str, str | None] = {p: None for p in proposers}
    held_by_r: dict[str, list[str]] = {r: [] for r in receivers}
    rounds = 0

    while True:
        offers: dict[str, list[str]] = {p: [] for p in proposers}
        any_offer = False
        for r in receivers:
            prefs = receiver_prefs[r]
            open_slots = receiver_capacities[r] - len(held_by_r[r])
            sent = 0
            while sent < open_slots and next_idx[r] < len(prefs):
                p = prefs[next_idx[r]]
                next_idx[r] += 1
                offers[p].append(r)
                sent += 1
                any_offer = True
        if not any_offer:
            break
        rounds += 1
        for p in proposers:
            cands = ([matched_r[p]] if matched_r[p] is not None else []) + offers[p]
            acceptable = [r for r in cands if r in p_rank[p]]
            if not acceptable:
                if matched_r[p] is not None:
                    old = matched_r[p]
                    if p in held_by_r[old]:
                        held_by_r[old].remove(p)
                    matched_r[p] = None
                continue
            best_r = min(acceptable, key=lambda r: p_rank[p][r])
            for r in cands:
                if r != best_r and p in held_by_r[r]:
                    held_by_r[r].remove(p)
            if p not in held_by_r[best_r]:
                held_by_r[best_r].append(p)
            matched_r[p] = best_r
        for r in receivers:
            held_by_r[r].sort(key=lambda p: r_rank[r][p])

    return matched_r, held_by_r, rounds


def _audit_matching_stability(
    spec: TwoSidedMatchingSpec,
    proposer_match: dict[str, str | None],
    receiver_matches: dict[str, list[str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Independently verify 0 blocking pairs and 0 individual-rationality / capacity violations."""
    p_rank = {p: {r: idx for idx, r in enumerate(spec.proposer_prefs[p])} for p in spec.proposers}
    r_rank = {r: {p: idx for idx, p in enumerate(spec.receiver_prefs[r])} for r in spec.receivers}
    ir_violations: list[str] = []

    for r in spec.receivers:
        if len(receiver_matches[r]) > spec.receiver_capacities[r]:
            ir_violations.append(f"capacity_exceeded:{r}")
        for p in receiver_matches[r]:
            if proposer_match.get(p) != r:
                ir_violations.append(f"asymmetric_match:{p}:{r}")
            if p not in r_rank[r] or r not in p_rank[p]:
                ir_violations.append(f"unacceptable_match:{p}:{r}")

    blocking_pairs: list[tuple[str, str]] = []
    for p in spec.proposers:
        cur_r = proposer_match[p]
        cur_p_rank = p_rank[p][cur_r] if cur_r is not None else math.inf
        for r in spec.proposer_prefs[p]:
            if r == cur_r:
                continue
            # Does proposer p strictly prefer r to cur_r?
            if p_rank[p][r] >= cur_p_rank:
                continue
            # Is p acceptable to r?
            if p not in r_rank[r]:
                continue
            # Does r have spare capacity OR strictly prefer p to its worst currently matched proposer?
            cur_list = receiver_matches[r]
            if len(cur_list) < spec.receiver_capacities[r]:
                blocking_pairs.append((p, r))
            else:
                worst_rank = max(r_rank[r][q] for q in cur_list)
                if r_rank[r][p] < worst_rank:
                    blocking_pairs.append((p, r))

    return blocking_pairs, ir_violations


@dataclass(frozen=True)
class GaleShapleyResult:
    """Exact Many-to-One Gale–Shapley DA analysis with Lattice, Rural Hospitals & Strategy-Proofness."""

    market_name: str
    proposer_optimal_matching: dict[str, str | None]
    proposer_optimal_by_receiver: dict[str, list[str]]
    receiver_optimal_matching: dict[str, str | None]
    receiver_optimal_by_receiver: dict[str, list[str]]
    da_proposer_rounds: int
    da_receiver_rounds: int
    proposer_optimal_blocking_pairs: int
    receiver_optimal_blocking_pairs: int
    ir_violations: int
    rural_hospitals_theorem_verified: bool
    lattice_optimality_verified: bool
    lattice_separation_proposers: int
    proposer_mean_rank_da_proposer: float
    proposer_mean_rank_da_receiver: float
    proposer_strategy_proof_audited: bool
    proposer_strategy_proof_verified: bool
    proposer_misreports_tested: int
    receiver_manipulation_exists: bool
    receiver_manipulation_example: dict[str, Any] | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "market_name": self.market_name,
            "proposer_optimal_matching": dict(self.proposer_optimal_matching),
            "proposer_optimal_by_receiver": {k: list(v) for k, v in self.proposer_optimal_by_receiver.items()},
            "receiver_optimal_matching": dict(self.receiver_optimal_matching),
            "receiver_optimal_by_receiver": {k: list(v) for k, v in self.receiver_optimal_by_receiver.items()},
            "da_proposer_rounds": self.da_proposer_rounds,
            "da_receiver_rounds": self.da_receiver_rounds,
            "proposer_optimal_blocking_pairs": self.proposer_optimal_blocking_pairs,
            "receiver_optimal_blocking_pairs": self.receiver_optimal_blocking_pairs,
            "ir_violations": self.ir_violations,
            "rural_hospitals_theorem_verified": self.rural_hospitals_theorem_verified,
            "lattice_optimality_verified": self.lattice_optimality_verified,
            "lattice_separation_proposers": self.lattice_separation_proposers,
            "proposer_mean_rank_da_proposer": round(self.proposer_mean_rank_da_proposer, 6),
            "proposer_mean_rank_da_receiver": round(self.proposer_mean_rank_da_receiver, 6),
            "proposer_strategy_proof_audited": self.proposer_strategy_proof_audited,
            "proposer_strategy_proof_verified": self.proposer_strategy_proof_verified,
            "proposer_misreports_tested": self.proposer_misreports_tested,
            "receiver_manipulation_exists": self.receiver_manipulation_exists,
            "receiver_manipulation_example": self.receiver_manipulation_example,
            "metadata": dict(self.metadata),
        }


def solve_gale_shapley_matching(
    spec: TwoSidedMatchingSpec,
    *,
    audit_strategy_proofness: bool = True,
) -> GaleShapleyResult:
    """Run both DA-Proposer and DA-Receiver and verify all Gale–Shapley / Roth theorems."""
    p_match_p, r_match_p, rounds_p = _run_da_proposer_proposing(
        spec.proposers, spec.receivers, spec.proposer_prefs, spec.receiver_prefs, spec.receiver_capacities
    )
    p_match_r, r_match_r, rounds_r = _run_da_receiver_proposing(
        spec.proposers, spec.receivers, spec.proposer_prefs, spec.receiver_prefs, spec.receiver_capacities
    )

    bp_p, ir_p = _audit_matching_stability(spec, p_match_p, r_match_p)
    bp_r, ir_r = _audit_matching_stability(spec, p_match_r, r_match_r)

    p_rank = {p: {r: idx for idx, r in enumerate(spec.proposer_prefs[p])} for p in spec.proposers}
    r_rank = {r: {p: idx for idx, p in enumerate(spec.receiver_prefs[r])} for r in spec.receivers}

    # Rural Hospitals Theorem (Roth 1986):
    # (1) Exact same set of matched/unmatched proposers
    # (2) Exact same filled-seat count per receiver
    # (3) Any receiver strictly below capacity receives the EXACT same set of proposers
    unmatched_p = {p for p, r in p_match_p.items() if r is None}
    unmatched_r = {p for p, r in p_match_r.items() if r is None}
    rural_ok = unmatched_p == unmatched_r
    for r in spec.receivers:
        if len(r_match_p[r]) != len(r_match_r[r]):
            rural_ok = False
        if len(r_match_p[r]) < spec.receiver_capacities[r]:
            if set(r_match_p[r]) != set(r_match_r[r]):
                rural_ok = False

    # Lattice Optimality (Conway / Knuth / Roth):
    # Every proposer weakly prefers DA-Proposer to DA-Receiver;
    # Every receiver's k-th best match in DA-Receiver is weakly better than its k-th best in DA-Proposer.
    lattice_ok = True
    sep_count = 0
    for p in spec.proposers:
        rp = p_rank[p][p_match_p[p]] if p_match_p[p] is not None else len(spec.receivers) + 1
        rr = p_rank[p][p_match_r[p]] if p_match_r[p] is not None else len(spec.receivers) + 1
        if rp > rr:
            lattice_ok = False
        if p_match_p[p] != p_match_r[p]:
            sep_count += 1
    for r in spec.receivers:
        ranks_p = sorted(r_rank[r][p] for p in r_match_p[r])
        ranks_r = sorted(r_rank[r][p] for p in r_match_r[r])
        if len(ranks_p) != len(ranks_r) or any(a > b for a, b in zip(ranks_r, ranks_p)):
            lattice_ok = False

    matched_proposers_p = [p_rank[p][r] + 1 for p, r in p_match_p.items() if r is not None]
    matched_proposers_r = [p_rank[p][r] + 1 for p, r in p_match_r.items() if r is not None]
    mean_rank_p = float(np.mean(matched_proposers_p)) if matched_proposers_p else 0.0
    mean_rank_r = float(np.mean(matched_proposers_r)) if matched_proposers_r else 0.0

    # Exhaustive Strategy-Proofness Audit for Proposers on DA-Proposer (Dubins–Freedman / Roth 1982)
    sp_audited = False
    sp_verified = True
    misreports_tested = 0
    if audit_strategy_proofness and len(spec.receivers) <= 4:
        sp_audited = True
        all_r = list(spec.receivers)
        # Enumerate ALL strict lists (all subsets of size 0..|R| and all permutations)
        all_reports: list[tuple[str, ...]] = [()]
        for k in range(1, len(all_r) + 1):
            all_reports.extend(itertools.permutations(all_r, k))
        for p in spec.proposers:
            truth_r = p_match_p[p]
            truth_rank = p_rank[p][truth_r] if truth_r is not None else math.inf
            for rep in all_reports:
                misreports_tested += 1
                mod_prefs = dict(spec.proposer_prefs)
                mod_prefs[p] = rep
                alt_p, _, _ = _run_da_proposer_proposing(
                    spec.proposers, spec.receivers, mod_prefs, spec.receiver_prefs, spec.receiver_capacities
                )
                alt_r = alt_p[p]
                alt_rank = p_rank[p][alt_r] if (alt_r is not None and alt_r in p_rank[p]) else math.inf
                if alt_rank < truth_rank:
                    sp_verified = False
                    break
            if not sp_verified:
                break

    # Check whether any receiver can profitably truncate its list under DA-Proposer (Roth Impossibility!)
    recv_manip_example: dict[str, Any] | None = None
    if audit_strategy_proofness:
        for r in spec.receivers:
            base_ranks = sorted(r_rank[r][p] for p in r_match_p[r])
            base_len = len(base_ranks)
            # Test truncations of r's true preference list
            true_list = spec.receiver_prefs[r]
            for cut in range(len(true_list) - 1, 0, -1):
                mod_r_prefs = dict(spec.receiver_prefs)
                mod_r_prefs[r] = true_list[:cut]
                _, alt_r_map, _ = _run_da_proposer_proposing(
                    spec.proposers, spec.receivers, spec.proposer_prefs, mod_r_prefs, spec.receiver_capacities
                )
                alt_ranks = sorted(r_rank[r][p] for p in alt_r_map[r])
                if len(alt_ranks) == base_len and all(a <= b for a, b in zip(alt_ranks, base_ranks)) and alt_ranks != base_ranks:
                    recv_manip_example = {
                        "receiver": r,
                        "truncated_list": list(true_list[:cut]),
                        "truthful_matches": list(r_match_p[r]),
                        "manipulated_matches": list(alt_r_map[r]),
                    }
                    break
            if recv_manip_example is not None:
                break

    return GaleShapleyResult(
        market_name=spec.name,
        proposer_optimal_matching=p_match_p,
        proposer_optimal_by_receiver=r_match_p,
        receiver_optimal_matching=p_match_r,
        receiver_optimal_by_receiver=r_match_r,
        da_proposer_rounds=rounds_p,
        da_receiver_rounds=rounds_r,
        proposer_optimal_blocking_pairs=len(bp_p),
        receiver_optimal_blocking_pairs=len(bp_r),
        ir_violations=len(ir_p) + len(ir_r),
        rural_hospitals_theorem_verified=rural_ok,
        lattice_optimality_verified=lattice_ok,
        lattice_separation_proposers=sep_count,
        proposer_mean_rank_da_proposer=mean_rank_p,
        proposer_mean_rank_da_receiver=mean_rank_r,
        proposer_strategy_proof_audited=sp_audited,
        proposer_strategy_proof_verified=sp_verified,
        proposer_misreports_tested=misreports_tested,
        receiver_manipulation_exists=recv_manip_example is not None,
        receiver_manipulation_example=recv_manip_example,
        metadata=dict(spec.metadata),
    )


# ---------------------------------------------------------------------------
# 6. Exact Shapley–Scarf Top Trading Cycles (TTC) & Strict Core Certifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopTradingCyclesSpec:
    """Shapley–Scarf (1974) indivisible resource exchange economy."""

    name: str
    agents: tuple[str, ...]
    initial_endowments: dict[str, str]
    preferences: dict[str, tuple[str, ...]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.agents)
        if n < 2 or n > MAX_TTC_AGENTS:
            raise CooperativeMatchingValidationError(
                f"TTC exchange requires between 2 and {MAX_TTC_AGENTS} agents; got {n}."
            )
        if len(set(self.agents)) != n:
            raise CooperativeMatchingValidationError("Agent names must be unique.")
        if set(self.initial_endowments.keys()) != set(self.agents):
            raise CooperativeMatchingValidationError("Every agent must have an initial endowment.")
        items = list(self.initial_endowments.values())
        if len(set(items)) != n:
            raise CooperativeMatchingValidationError("Initial endowments must be a bijection (unique items).")
        item_set = set(items)
        for a in self.agents:
            if a not in self.preferences:
                raise CooperativeMatchingValidationError(f"Missing preference ranking for agent '{a}'.")
            pref = self.preferences[a]
            if len(pref) != n or set(pref) != item_set:
                raise CooperativeMatchingValidationError(
                    f"Agent '{a}' preference list must be a strict permutation of all {n} items."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "agents": list(self.agents),
            "initial_endowments": dict(self.initial_endowments),
            "preferences": {k: list(v) for k, v in self.preferences.items()},
            "metadata": dict(self.metadata),
        }


def _run_ttc_raw(
    agents: tuple[str, ...],
    initial_endowments: dict[str, str],
    preferences: dict[str, tuple[str, ...]],
) -> tuple[dict[str, str], list[list[str]]]:
    """Execute exact Gale Top Trading Cycles algorithm."""
    active = set(agents)
    owner_of = {item: agent for agent, item in initial_endowments.items()}
    available_items = set(initial_endowments.values())
    allocation: dict[str, str] = {}
    cycles_executed: list[list[str]] = []

    while active:
        pointer: dict[str, str] = {}
        for a in sorted(active):
            for item in preferences[a]:
                if item in available_items:
                    pointer[a] = owner_of[item]
                    break
        visited: set[str] = set()
        round_cycles: list[list[str]] = []
        for start in sorted(active):
            if start in visited:
                continue
            path: list[str] = []
            pos: dict[str, int] = {}
            cur = start
            while cur not in visited and cur not in pos:
                pos[cur] = len(path)
                path.append(cur)
                cur = pointer[cur]
            if cur in pos:
                round_cycles.append(path[pos[cur]:])
            visited.update(path)
        for cyc in round_cycles:
            cycles_executed.append(cyc)
            for a in cyc:
                target_owner = pointer[a]
                item = initial_endowments[target_owner]
                allocation[a] = item
        for cyc in round_cycles:
            for a in cyc:
                active.remove(a)
                available_items.remove(initial_endowments[a])

    return allocation, cycles_executed


def _check_strict_core_ttc(
    spec: TopTradingCyclesSpec,
    allocation: dict[str, str],
) -> tuple[int, list[str] | None, int]:
    """Exhaustively check ALL 2^n - 1 coalitions for strict-core blocking reallocations."""
    n = len(spec.agents)
    rank = {a: {item: idx for idx, item in enumerate(spec.preferences[a])} for a in spec.agents}
    checked = 0
    blocking_count = 0
    first_blocker: list[str] | None = None
    big_m = 1000.0

    for mask in range(1, 1 << n):
        checked += 1
        coal = [spec.agents[i] for i in range(n) if (mask >> i) & 1]
        k = len(coal)
        items = [spec.initial_endowments[a] for a in coal]
        # Cost matrix: -1.0 if strictly preferred over allocation[a], 0.0 if equal, +big_m if strictly worse
        cost = np.full((k, k), big_m, dtype=np.float64)
        has_strict_edge = False
        for i, a in enumerate(coal):
            cur_r = rank[a][allocation[a]]
            for j, it in enumerate(items):
                r_it = rank[a][it]
                if r_it < cur_r:
                    cost[i, j] = -1.0
                    has_strict_edge = True
                elif r_it == cur_r:
                    cost[i, j] = 0.0
        if not has_strict_edge:
            continue
        row_ind, col_ind = linear_sum_assignment(cost)
        total_cost = float(cost[row_ind, col_ind].sum())
        # Blocking iff all edges are feasible (cost <= 0) AND at least one edge is strictly improving (sum <= -1)
        if total_cost <= -0.5:
            blocking_count += 1
            if first_blocker is None:
                first_blocker = coal

    return blocking_count, first_blocker, checked


@dataclass(frozen=True)
class TopTradingCyclesResult:
    """Exact Shapley–Scarf TTC allocation with Strict Core & Strategy-Proofness proofs."""

    market_name: str
    allocation: dict[str, str]
    cycles: list[list[str]]
    individually_rational: bool
    agents_strictly_improved: int
    total_rank_improvement: int
    coalitions_audited: int
    strict_core_blocking_coalitions: int
    strict_core_certified: bool
    pareto_efficient: bool
    strategy_proof_audited: bool
    strategy_proof_verified: bool
    misreports_tested: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "market_name": self.market_name,
            "allocation": dict(self.allocation),
            "cycles": [list(c) for c in self.cycles],
            "individually_rational": self.individually_rational,
            "agents_strictly_improved": self.agents_strictly_improved,
            "total_rank_improvement": self.total_rank_improvement,
            "coalitions_audited": self.coalitions_audited,
            "strict_core_blocking_coalitions": self.strict_core_blocking_coalitions,
            "strict_core_certified": self.strict_core_certified,
            "pareto_efficient": self.pareto_efficient,
            "strategy_proof_audited": self.strategy_proof_audited,
            "strategy_proof_verified": self.strategy_proof_verified,
            "misreports_tested": self.misreports_tested,
            "metadata": dict(self.metadata),
        }


def solve_top_trading_cycles(
    spec: TopTradingCyclesSpec,
    *,
    audit_strategy_proofness: bool = True,
) -> TopTradingCyclesResult:
    """Run exact TTC and certify IR, Pareto efficiency, Strict Core (all 2^n-1 coalitions), and SP."""
    alloc, cycles = _run_ttc_raw(spec.agents, spec.initial_endowments, spec.preferences)
    rank = {a: {item: idx for idx, item in enumerate(spec.preferences[a])} for a in spec.agents}

    ir_ok = True
    strictly_improved = 0
    total_rank_gain = 0
    for a in spec.agents:
        init_r = rank[a][spec.initial_endowments[a]]
        final_r = rank[a][alloc[a]]
        if final_r > init_r:
            ir_ok = False
        if final_r < init_r:
            strictly_improved += 1
            total_rank_gain += init_r - final_r

    blocking_cnt, _, audited = _check_strict_core_ttc(spec, alloc)
    strict_core_ok = blocking_cnt == 0

    # Exhaustive Strategy-Proofness audit (Roth 1982) for n <= 5 (5! = 120 perms/agent)
    sp_audited = False
    sp_verified = True
    misreports = 0
    if audit_strategy_proofness and len(spec.agents) <= 5:
        sp_audited = True
        items = list(spec.initial_endowments.values())
        all_perms = list(itertools.permutations(items))
        for a in spec.agents:
            truth_r = rank[a][alloc[a]]
            for perm in all_perms:
                misreports += 1
                mod_prefs = dict(spec.preferences)
                mod_prefs[a] = perm
                alt_alloc, _ = _run_ttc_raw(spec.agents, spec.initial_endowments, mod_prefs)
                if rank[a][alt_alloc[a]] < truth_r:
                    sp_verified = False
                    break
            if not sp_verified:
                break

    return TopTradingCyclesResult(
        market_name=spec.name,
        allocation=alloc,
        cycles=cycles,
        individually_rational=ir_ok,
        agents_strictly_improved=strictly_improved,
        total_rank_improvement=total_rank_gain,
        coalitions_audited=audited,
        strict_core_blocking_coalitions=blocking_cnt,
        strict_core_certified=strict_core_ok,
        pareto_efficient=strict_core_ok,  # Grand coalition N is included in 2^n - 1 audit!
        strategy_proof_audited=sp_audited,
        strategy_proof_verified=sp_verified,
        misreports_tested=misreports,
        metadata=dict(spec.metadata),
    )


__all__ = [
    "CooperativeGameReport",
    "CooperativeGameSpec",
    "CooperativeMatchingValidationError",
    "CoreLPResult",
    "GaleShapleyResult",
    "KohlbergCertificate",
    "NucleolusResult",
    "ShapleyResult",
    "TopTradingCyclesResult",
    "TopTradingCyclesSpec",
    "TwoSidedMatchingSpec",
    "compute_exact_shapley_value",
    "solve_cooperative_core_lp",
    "solve_cooperative_game",
    "solve_exact_nucleolus",
    "solve_gale_shapley_matching",
    "solve_top_trading_cycles",
    "verify_kohlberg_criterion",
]
